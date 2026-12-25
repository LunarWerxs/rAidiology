"""The ledger's promises, checked in a throwaway folder: python core/ledger_selftest.py

- a run whose process is killed is written in as failed, with its numbers, settings, curve and the
  time it ran, even when it recorded nothing for a while (the heartbeat, not the last number, says
  it was alive);
- a run that is still running is never swept, and one that has closed leaves nothing behind that a
  later sweep could write in a second time;
- a process that exits with 259, the code that otherwise means "still running", reads as ended;
- a run whose record cannot be written does not fail, and is left for the next sweep;
- time spent waiting for the graphics card is recorded as card_wait_s and kept out of the slow flags;
- runs made with different settings, or an older run whose note says so, are not compared;
- the machine is sampled while a run runs, through readers that can be faked: one card reading per sample,
  peaks kept as numbers, a reader that fails losing only its own series, and 0 turning sampling off;
- an epoch points each metric at its number and times the epoch;
- a run that raised records its exception with secrets taken out; a clean SystemExit(0) is not a failure;
- a long curve is thinned at write, keeping its first and last point, and says so;
- six processes appending at once lose no row, a damaged line is reported and skipped, never rewritten,
  and a held file is waited for only so long, with the run left for the next sweep;
- the invocation keeps only allowlisted variables and redacts argument tokens; the SQLite mirror holds the
  failures and the invocation, and the failures and telemetry commands read them back.

The real ledger is never touched: everything goes into a temporary folder that is removed after.
"""
import contextlib
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core import ledger  # noqa: E402  arkitect-allow: test-floor-loosened - the import must follow the sys.path line above it, which is how every script here reaches core

QUIET = 0x08000000 if os.name == "nt" else 0          # CREATE_NO_WINDOW
CHILD = r"""
import sys, time
sys.path.insert(0, %r)
from core import ledger
ledger.BEAT_S = 0.1
ledger.READERS = {}
ledger.MACHINE_READER = lambda: {"gpu": "selftest gpu"}
with ledger.run("t", "killed on purpose") as r:
    r.setting("lr", 0.001)
    for step in range(1, 4):
        r.point("loss", step, 1.0 / step)
    r.number("scans", 12, "count")
    time.sleep(600)
"""


def killed_run_is_kept():
    child = subprocess.Popen([sys.executable, "-c", CHILD % ROOT], creationflags=QUIET,
                             env=dict(os.environ, RAIDIOLOGY_LEDGER=ledger.DIR))
    try:
        deadline = time.time() + 60
        while time.time() < deadline:
            live = ledger.open_runs()
            if live and live[0].get("numbers", {}).get("scans"):
                break
            time.sleep(0.2)
        live = ledger.open_runs()
        assert len(live) == 1 and live[0]["alive"], live
        # the marker's own pid, not child.pid: a venv's python.exe on Windows is a launcher whose child runs the code
        marker_pid = live[0]["pid"]
        assert live[0].get("invocation", {}).get("pid") == marker_pid, "the open marker carries the invocation"
        assert ledger.sweep() == [], "a live run must not be swept"
        time.sleep(1.5)                       # nothing recorded now: only the heartbeat speaks
    finally:
        child.kill()
        child.wait(10)
    time.sleep(0.5)
    assert len(ledger.sweep()) == 1
    rec = ledger.records("t")[0]
    assert rec["ok"] == 0 and rec["ended"] == ledger.NO_RECORD, rec
    assert rec["seconds"] >= 1.2, "a killed run keeps the time it ran: %s" % rec["seconds"]
    assert rec["numbers"]["scans"]["value"] == 12.0, rec
    assert rec["series"]["loss"] == [[1.0, 1.0], [2.0, 0.5], [3.0, 1.0 / 3]], rec
    assert rec["settings"] == {"lr": "0.001"}, rec
    assert rec["machine"] == {"gpu": "selftest gpu"}, rec
    assert rec["invocation"]["pid"] == marker_pid, "a swept run keeps its invocation: %s" % rec.get("invocation")
    assert ledger.open_runs() == [] and ledger.sweep() == [], "swept once, and only once"


def closed_runs_leave_nothing():
    ledger.BEAT_S = 0.0
    for i in range(30):
        with ledger.run("t", "quick %d" % i) as r:
            r.number("i", i)
            time.sleep(0.01)
    ledger.BEAT_S = 20.0
    assert ledger.open_runs() == [], "a heartbeat landing as a run closes must not leave a marker"


def exit_code_259_is_ended():
    odd = subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(259)"], creationflags=QUIET)
    odd.wait(30)
    assert odd.returncode == 259 and ledger._born(odd.pid) is None


def unwritable_record_waits_for_the_sweep():
    real = ledger.write

    def broken(*_a, **_k):
        raise OSError("disk full")
    ledger.write = broken
    try:
        with ledger.run("t", "record fails") as r:
            r.number("x", 1)
    finally:
        ledger.write = real
    left = ledger.open_runs()
    assert len(left) == 1 and left[0]["alive"], "the marker stays for the next sweep"
    os.remove(left[0]["path"])


def unlike_runs_are_not_compared():
    old = {"note": "jobs=8; first build", "numbers": {}}
    assert not ledger.comparable(old, {"note": "jobs=1", "numbers": {}})
    assert ledger.comparable(old, {"settings": {"jobs": "8"}, "numbers": {}})
    assert not ledger.comparable({"numbers": {"checks": {"value": 0}}},
                                 {"numbers": {"checks": {"value": 310}}})


class FakeCard:
    """Stands in for core.card: waited_seconds() answers from a list, then keeps the last."""
    def __init__(self, *waits):
        self.waits = list(waits)

    def waited_seconds(self):
        return self.waits.pop(0) if len(self.waits) > 1 else self.waits[0]


def card_wait_stays_out_of_the_limits():
    assert "core.card" not in sys.modules and "card" not in sys.modules, "the selftest must not import card"
    with ledger.run("t", "no card module") as r:
        r.number("x", 1)
    assert "card_wait_s" not in ledger.records("t")[-1]["numbers"], "no card, no wait"
    assert "core.card" not in sys.modules, "the ledger must not import card"
    try:
        sys.modules["core.card"] = FakeCard(0, 4000)
        with ledger.run("t", "waited four thousand") as r:
            r.t0 -= 4300                      # the clock: the run took 4300 s
        rec = ledger.records("t")[-1]
    finally:
        sys.modules.pop("core.card", None)
    assert abs(rec["seconds"] - 4300) < 5 and rec["numbers"]["card_wait_s"] == {"value": 4000.0, "unit": "s"}, rec
    flagged = ledger.slow_lines({("t", "waited four thousand"): [rec]}, 5)
    assert flagged == [], "300 s of work is inside the target: %s" % flagged
    said = _printed(lambda: ledger.write("t", "direct, waited", 4300, card_wait=4000))
    assert "OVER THE ONE-HOUR LIMIT" not in said and "TARGET" not in said, said
    assert "4000.0 s of it waiting for the card" in said, said
    assert "OVER THE ONE-HOUR LIMIT" in _printed(lambda: ledger.write("t", "direct, short wait", 4300,
                                                                      card_wait=100))
    # the direct path takes the wait accrued since the last record, never more than the run's seconds
    sys.modules["core.card"] = FakeCard(9000)
    try:
        ledger._MARK = 0.0
        rec = ledger.write("t", "direct, capped", 50)
        assert rec["numbers"]["card_wait_s"]["value"] == 50.0, rec
        assert ledger.write("t", "direct, already counted", 50)["numbers"].get("card_wait_s") is None
    finally:
        sys.modules.pop("core.card", None)
        ledger._MARK = 0.0


TEL = "tel"     # its own kind, so the checks above keep their records where they were


class Reader:
    """Stands in for one telemetry reader: each call gives the next reading, then keeps giving the last."""
    def __init__(self, *readings):
        self.readings, self.calls = list(readings), 0

    def __call__(self):
        self.calls += 1
        return dict(self.readings.pop(0) if len(self.readings) > 1 else self.readings[0])


def broken_reader():
    raise RuntimeError("a reader that fails loses only its own series")


@contextlib.contextmanager
def telemetry_on(period, readers):
    """Runs the body with this sampling period and these readers in place of the real ones, then puts back
    what it found. Nothing here reaches nvidia-smi, psutil or CUDA."""
    saved = ledger.READERS, os.environ.get("RAIDIOLOGY_LEDGER_SAMPLE_S")
    ledger.READERS = readers
    os.environ["RAIDIOLOGY_LEDGER_SAMPLE_S"] = str(period)
    try:
        yield
    finally:
        ledger.READERS = saved[0]
        if saved[1] is None:
            os.environ.pop("RAIDIOLOGY_LEDGER_SAMPLE_S", None)
        else:
            os.environ["RAIDIOLOGY_LEDGER_SAMPLE_S"] = saved[1]


def sampler_reads_telemetry_and_keeps_peaks():
    card = Reader({"sys.card_used_mb": 1000.0, "sys.card_util_pct": 40.0},
                  {"sys.card_used_mb": 9000.0, "sys.card_util_pct": 90.0})
    process, torch = Reader({"sys.rss_mb": 300.0}), Reader({"sys.torch_allocated_mb": 5.0,
                                                            "sys.torch_peak_memory_mb": 7.0})
    with telemetry_on(0.05, {"card": card, "process": process, "broken": broken_reader, "torch": torch}):
        with ledger.run(TEL, "sampled"):
            time.sleep(0.25)
    rec = ledger.records(TEL)[-1]
    samples = rec["numbers"]["sys.samples"]["value"]
    assert samples >= 3 and card.calls == samples, "one nvidia-smi reading per sample: %s" % rec["numbers"]
    assert rec["numbers"]["sys.card_used_peak_mb"]["value"] == 9000.0, rec["numbers"]
    assert rec["numbers"]["sys.rss_peak_mb"]["value"] == 300.0, rec["numbers"]
    assert rec["numbers"]["sys.torch_peak_memory_mb"]["value"] == 7.0, rec["numbers"]
    assert rec["series"]["sys.card_used_mb"][0][1] == 1000.0 and len(rec["series"]["sys.card_used_mb"]) == samples
    assert "sys.torch_peak_memory_mb" not in rec["series"], "a peak is a number, not a curve"
    assert len(rec["series"]["sys.cpu_pct"]) == samples - 1 and "sys.cpu_s" in rec["numbers"], rec


def sampler_off_takes_no_readings():
    reader = Reader({"sys.rss_mb": 1.0})
    with telemetry_on(0, {"process": reader}):
        with ledger.run(TEL, "without readings") as r:
            assert r._sampler is None
            time.sleep(0.02)
    rec = ledger.records(TEL)[-1]
    assert reader.calls == 0 and not any(k.startswith("sys.") for k in rec.get("series", {})), rec
    assert "sys.samples" not in rec["numbers"], rec["numbers"]


def epoch_points_each_metric_and_times_the_epoch():
    with telemetry_on(0, {}):
        with ledger.run(TEL, "epochs") as r:
            r.epoch(1, **{"val.auroc": 0.8, "train.loss": 0.5})
            time.sleep(0.05)
            r.epoch(2, **{"val.auroc": 0.9, "train.loss": "n/a"})
    rec = ledger.records(TEL)[-1]
    assert rec["series"]["val.auroc"] == [[1.0, 0.8], [2.0, 0.9]], rec["series"]
    assert rec["series"]["train.loss"] == [[1.0, 0.5]], "a value that is not a number is no point"
    epoch_s = rec["series"]["epoch_s"]
    assert [p[0] for p in epoch_s] == [1.0, 2.0] and epoch_s[1][1] >= 0.04, epoch_s


def training_items_are_counted_and_timed_per_item():
    with telemetry_on(0, {}):
        with ledger.run(TEL, "counted") as r:
            r.items(30, "pictures").items(30, "pictures")
        with ledger.run(TEL, "not counted"):
            pass
    counted, plain = ledger.records(TEL)[-2:]
    items = counted["numbers"]["train.items"]
    assert items["value"] == 60 and items["unit"] == "pictures", items
    per_s = counted["numbers"]["train.items_per_s"]
    assert per_s["unit"] == "pictures/s" and per_s["value"] > 0, per_s
    assert "train.items" not in plain["numbers"] and "train.items_per_s" not in plain["numbers"], plain


def failure_is_recorded_redacted_and_clean_exits_are_not():
    with telemetry_on(0, {}):
        try:
            with ledger.run(TEL, "raised"):
                raise ValueError("bad input, token=abc123 and 0123456789abcdef0123456789abcdef")
        except ValueError:
            pass
        try:
            with ledger.run(TEL, "clean exit"):
                raise SystemExit(0)
        except SystemExit:
            pass
        try:
            with ledger.run(TEL, "interrupted"):
                raise KeyboardInterrupt()
        except KeyboardInterrupt:
            pass
    raised, clean, interrupted = ledger.records(TEL)[-3:]
    assert raised["ok"] == 0 and raised["failure"]["type"] == "ValueError", raised
    text = repr(raised)
    assert "abc123" not in text and "0123456789abcdef0123456789abcdef" not in text, "a secret was kept"
    assert "<redacted>" in raised["failure"]["message"], raised["failure"]
    assert len(raised["failure"]["traceback"].splitlines()) <= 40 and len(raised["failure"]["traceback"]) <= 6000
    assert clean["ok"] == 1 and "failure" not in clean, clean
    assert interrupted["failure"]["type"] == "KeyboardInterrupt", interrupted


def invocation_keeps_allowlisted_settings_and_redacts():
    added = {"RAIDIOLOGY_SELFTEST_SIZE": "24", "PYTORCH_SELFTEST": "1", "LEDGER_SELFTEST_OTHER": "x",
             "RAIDIOLOGY_SELFTEST_TOKEN": "hunter2"}
    saved_argv = sys.argv
    os.environ.update(added)
    sys.argv = ["train.py", "--token=abc123", "--scans", "12"]
    try:
        inv = ledger.invocation_info()
    finally:
        sys.argv = saved_argv
        for name in added:
            os.environ.pop(name, None)
    assert inv["argv"] == ["train.py", "--token=<redacted>", "--scans", "12"], inv["argv"]
    assert inv["vars"]["RAIDIOLOGY_SELFTEST_SIZE"] == "24" and "PYTORCH_SELFTEST" in inv["vars"], inv["vars"]
    assert "LEDGER_SELFTEST_OTHER" not in inv["vars"], "an unlisted variable is not recorded"
    assert inv["vars"]["RAIDIOLOGY_SELFTEST_TOKEN"] == "<redacted>", inv["vars"]
    assert inv["pid"] == os.getpid() and inv["cwd"] == os.getcwd(), inv
    assert ledger.redact("x" * 40) == "<redacted>" and ledger.redact("keep this") == "keep this"


def long_curves_are_thinned_and_say_so():
    line = [[float(i), float(i) * 2] for i in range(5000)]
    rec = ledger.write(TEL, "thinned", 1.0, series={"train.loss": line, "val.auroc": [[1.0, 0.5]]})
    kept = rec["series"]["train.loss"]
    assert len(kept) == ledger.MAX_POINTS and kept[0] == line[0] and kept[-1] == line[-1], len(kept)
    assert rec["thinned"] == {"train.loss": 5000}, rec.get("thinned")
    assert rec["series"]["val.auroc"] == [[1.0, 0.5]], "a short curve is kept whole"


def failures_and_telemetry_are_read_back():
    said = _printed(lambda: ledger.failures(kind=TEL))
    assert "ValueError" in said and "KeyboardInterrupt" in said and "<redacted>" in said, said
    assert "clean exit" not in said, said
    shown = _printed(lambda: ledger.telemetry(TEL, "sampled"))
    assert "sys.rss_peak_mb" in shown and "sys.card_used_peak_mb" in shown and "9000" in shown, shown
    assert "sys.card_used_mb" in shown and "|" in shown, shown
    assert "no telemetry" in _printed(lambda: ledger.telemetry(TEL, "no such run"))
    assert len(ledger.spark(list(range(100)))) == 40 and ledger.spark([3, 3])[0] == "="


def mirror_holds_failures_and_invocation():
    con = ledger.database()
    try:
        fails = con.execute("SELECT type, message FROM failures").fetchall()
        pids = con.execute("SELECT value FROM invocation WHERE key = 'pid'").fetchall()
    finally:
        con.close()
    assert any(t == "ValueError" and "<redacted>" in m for t, m in fails), fails
    assert pids, "every run with an invocation has a pid row"


def mirror_survives_a_rebuild_cut_short():
    """2026-10-14: a rebuild killed partway left work/ledger.db empty. The rebuild now swaps a finished file in, and a
    ledger pointed elsewhere keeps its mirror beside it, never over this machine's."""
    import sqlite3
    con = ledger.database()
    before = con.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
    con.close()
    assert before, "the checks above recorded runs"
    saved = ledger.records

    def cut_short(kind=None):
        raise RuntimeError("killed partway")
    ledger.records = cut_short
    try:
        ledger.database()
        raise AssertionError("the cut-short rebuild should have raised")
    except RuntimeError:
        pass
    finally:
        ledger.records = saved
    con = sqlite3.connect(ledger.DB)
    after = con.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
    con.close()
    assert after == before, (before, after)
    where = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, %r); from core import ledger; "
                            "print(ledger.DB)" % ROOT], capture_output=True, text=True, creationflags=QUIET,
                           env=dict(os.environ, RAIDIOLOGY_LEDGER=ledger.DIR)).stdout.strip()
    assert os.path.dirname(where) == ledger.DIR, where


WRITER = r"""
import os, sys, time
sys.path.insert(0, %r)
from core import ledger
while not os.path.exists(sys.argv[2]):
    time.sleep(0.01)
for i in range(150):
    ledger.write("many", sys.argv[1], 1.0, {"rows": (i, "count")}, "x" * 400, commit="x", dirty=0)
"""


def many_writers_lose_nothing():
    folder = os.path.join(ledger.DIR, "many-writers")
    go = os.path.join(ledger.DIR, "go")
    env = dict(os.environ, RAIDIOLOGY_LEDGER=folder)
    writers = [subprocess.Popen([sys.executable, "-c", WRITER % ROOT, str(n), go], env=env,
                                stdout=subprocess.DEVNULL, creationflags=QUIET) for n in range(6)]
    try:
        time.sleep(1.0)                     # all six are up before any of them writes
        open(go, "w").close()
        assert [w.wait(60) for w in writers] == [0] * 6
    finally:
        for w in writers:
            w.kill()
    with open(os.path.join(folder, "many.jsonl"), encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]
    kept = {(r["name"], r["numbers"]["rows"]["value"]) for r in map(json.loads, lines)}
    assert len(lines) == len(kept) == 900, (len(lines), len(kept))


def damaged_lines_are_reported_and_skipped():
    path = os.path.join(ledger.DIR, "torn.jsonl")
    ledger.write("torn", "before", 1.0, commit="x", dirty=0)
    with open(path, "ab") as f:
        f.write(b'[1]\n{"at": "2026-01-01T00:00:00", "ki')           # a writer killed halfway: no line end
    ledger.write("torn", "after", 1.0, commit="x", dirty=0)
    with open(path, "rb") as f:
        held = f.read()
    said = io.StringIO()
    with contextlib.redirect_stderr(said):
        names = [r["name"] for r in ledger.records("torn")]
    assert sorted(names) == ["after", "before"], names
    assert "torn.jsonl line 2" in said.getvalue() and "torn.jsonl line 3" in said.getvalue(), said.getvalue()
    with open(path, "rb") as f:
        assert f.read() == held, "a reader never rewrites the ledger"
    os.remove(path)


def a_held_lock_is_waited_for_only_so_long():
    path = os.path.join(ledger.DIR, "held.jsonl")
    saved = ledger.LOCK_WAIT_S
    ledger.LOCK_WAIT_S = 0.3
    try:
        with ledger._locked(path):
            try:
                ledger.write("held", "second", 1.0, commit="x", dirty=0)
                raise AssertionError("a write went past a held lock")
            except TimeoutError as e:
                assert "held.jsonl" in str(e), e
    finally:
        ledger.LOCK_WAIT_S = saved
    ledger.write("held", "third", 1.0, commit="x", dirty=0)
    assert [r["name"] for r in ledger.records("held")] == ["third"]
    os.remove(path)


def a_sweep_that_cannot_write_keeps_the_run():
    os.makedirs(ledger.OPEN, exist_ok=True)
    marker = os.path.join(ledger.OPEN, "0-1.json")
    with open(marker, "w", encoding="utf-8") as f:
        json.dump({"kind": "swept", "name": "n", "host": socket.gethostname(), "pid": 2 ** 30, "born": 1,
                   "t0": 1.0, "beat": 2.0, "commit": "x", "dirty": 0}, f)
    saved = ledger.write

    def cannot(*args, **kwargs):
        raise TimeoutError("locked")
    ledger.write = cannot
    try:
        assert ledger.sweep() == []
    finally:
        ledger.write = saved
    assert os.path.exists(marker), "the run is left for the next sweep"
    assert len(ledger.sweep()) == 1
    os.remove(os.path.join(ledger.DIR, "swept.jsonl"))


def _printed(call):
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        call()
    return buf.getvalue()


def main():
    tmp = tempfile.mkdtemp(prefix="ledger-selftest-")
    ledger.DIR, ledger.OPEN, ledger.DB = tmp, os.path.join(tmp, ".open"), os.path.join(tmp, "ledger.db")
    ledger.READERS, ledger.MACHINE_READER = {}, (lambda: {})          # no nvidia-smi, psutil or CUDA here
    os.environ["RAIDIOLOGY_LEDGER_SAMPLE_S"] = "0"                    # the checks that want sampling set it
    try:
        for check in (killed_run_is_kept, closed_runs_leave_nothing, exit_code_259_is_ended,
                      unwritable_record_waits_for_the_sweep, unlike_runs_are_not_compared,
                      card_wait_stays_out_of_the_limits, sampler_reads_telemetry_and_keeps_peaks,
                      sampler_off_takes_no_readings, epoch_points_each_metric_and_times_the_epoch,
                      training_items_are_counted_and_timed_per_item,
                      failure_is_recorded_redacted_and_clean_exits_are_not,
                      invocation_keeps_allowlisted_settings_and_redacts, long_curves_are_thinned_and_say_so,
                      failures_and_telemetry_are_read_back, mirror_holds_failures_and_invocation,
                      mirror_survives_a_rebuild_cut_short, many_writers_lose_nothing,
                      damaged_lines_are_reported_and_skipped, a_held_lock_is_waited_for_only_so_long,
                      a_sweep_that_cannot_write_keeps_the_run):
            check()
            print("ok  %s" % check.__name__.replace("_", " "), flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("ledger selftest: all passed")


if __name__ == "__main__":
    main()
