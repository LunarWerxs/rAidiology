"""Collect the failures that the work/ logs and the ledger recorded, one row per failure signature.

Reads every log under work/ (``*.log``, ``*.out``, ``*.err``) and every ledger row with ``ok`` 0. Each
failure is normalised to a signature (the exception class and message, with numbers, paths, URLs and
hex replaced), given one cause by plain rules, and given an estimate of the minutes it cost. The rows
go to ``records/incidents/incidents.jsonl``, one per signature, sorted by signature. Every stored line
passes the redaction rule first, so no key or token reaches the record.

Cause rules run in order and the first match wins (see RULES). Minutes lost: a failed ledger row's
seconds; else, for a log, the time from the latest ``== ...`` step header to the failure line when the
log has clock times; else null. Paths with a deny word from the contract (test, look, lungx, final,
holdout) are never opened.

Usage:
    python tools/incidents.py                      # write records/incidents/incidents.jsonl
    python tools/incidents.py --since 2026-10-01   # only failures on or after that date
    python tools/incidents.py --out other.jsonl    # write somewhere else
    python tools/incidents.py --selftest           # made-up logs in a temp folder
"""
import argparse
import datetime as dt
import glob
import json
import os
import re
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_EXTENSIONS = (".log", ".out", ".err")
# The contract's deny rule: a path with a segment or name containing one of these is never opened.
DENY_WORDS = ("test", "look", "lungx", "final", "holdout")
SKIP_DIRS = ("records-10x",)    # the records tooling's own logs: see iter_logs
TRACEBACK_LINES = 40   # the most lines of one traceback we keep
ATTACH_LINES = 60      # a FAILED footer this close after a failure is the same failure, not a new one

TRACEBACK = re.compile(r"Traceback \(most recent call last\)")
# A column-0 exception line such as "RuntimeError: ..." or a bare "KeyboardInterrupt".
EXCEPTION = re.compile(r"^([A-Za-z_][\w.]*(?:Error|Exception|Exit|Interrupt|Warning))(?::\s*(.*))?$")
MARKER = re.compile(r"CUDA out of memory|illegal memory access|\bFAILED\b|\bKilled\b|No such file|\bnan\b", re.I)
FAILED = re.compile(r"\bFAILED\b")
CLOCK = re.compile(r"(?:(\d{4})-(\d{2})-(\d{2})[ T])?\b(\d{2}):(\d{2})(?::(\d{2}))?\b")
SECRET = re.compile(r"((?:key|token|secret|password|passwd|auth)\s*[=:]\s*)\S+", re.I)
LONG_RUN = re.compile(r"[A-Za-z0-9+/]{32,}={0,2}")
URL = re.compile(r"https?://\S+")
PATH = re.compile(r"(?:[A-Za-z]:[\\/]|(?<=\s)/)[^\s'\"]*")
HEX = re.compile(r"\b0x[0-9a-fA-F]+\b|\b[0-9a-fA-F]{16,}\b")
NUMBER = re.compile(r"\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")

# Cause rules, in order; the first whose pattern appears in the lower-cased signature wins.
RULES = (
    ("oom", r"out of memory|outofmemoryerror|memoryerror|cannot allocate memory"),
    ("cuda_error", r"cuda error|illegal memory access|cudnn|cublas|device-side assert"),
    ("missing_file", r"no such file|filenotfounderror|cannot find the (?:file|path)|does not exist"),
    ("parse", r"unidentifiedimageerror|cannot identify image|jsondecodeerror|parsererror|unicodedecodeerror|could not parse"),
    ("nan", r"\bnan\b|non-finite|floatingpointerror"),
    ("card_wait", r"card lease|waited|waiting for|budget"),
    ("deadline_or_killed", r"killed|deadline|timed out|timeout|terminated"),
    ("import_or_env", r"importerror|modulenotfounderror|no module named|installation|environment variable|dll load failed"),
    ("assertion", r"assertionerror|\bassert\b"),
    ("interrupted", r"keyboardinterrupt|systemexit|interrupted"),
)


def redact(text):
    """Blank the value of any key, token, secret, password or auth setting, and any run of 32+ base64 or hex characters."""
    return LONG_RUN.sub("<redacted>", SECRET.sub(r"\1<redacted>", text))


def signature(text):
    """Normalise a failure line so one failure groups with its repeats: numbers, paths, URLs and hex become placeholders."""
    s = redact(text)
    s = URL.sub("<url>", s)
    s = PATH.sub("<path>", s)
    s = HEX.sub("<hex>", s)
    s = NUMBER.sub("<n>", s)
    return " ".join(s.split())[:160]


def cause_of(sig):
    """Give a signature its cause by the first matching rule, else 'other'."""
    lowered = sig.lower()
    for name, pattern in RULES:
        if re.search(pattern, lowered):
            return name
    return "other"


def clock(line):
    """Return (minute of the day, full datetime or None) for the first clock time on a line, else None."""
    m = CLOCK.search(line)
    if not m:
        return None
    year, month, day, hour, minute, second = m.groups()
    hour, minute = int(hour), int(minute)
    if hour > 23 or minute > 59:
        return None
    seconds = int(second) if second else 0
    full = None
    if year:
        try:
            full = dt.datetime(int(year), int(month), int(day), hour, minute, seconds)
        except ValueError:
            full = None
    return hour * 60 + minute + seconds / 60, full


def parse_iso(text):
    """Parse an ISO date or time into a naive datetime, else None."""
    try:
        return dt.datetime.fromisoformat(str(text)).replace(tzinfo=None)
    except ValueError:
        return None


def new_event(sig, block, t_fail, step, at, source, seconds=None):
    """One failure before grouping: its raw text, the lines around it, and the times that give its minutes."""
    return {"sig": sig, "block": block[-TRACEBACK_LINES:], "t_fail": t_fail, "step": step,
            "at": at, "source": source, "seconds": seconds}


def minutes_of(ev):
    """Minutes the failure cost: a ledger row's seconds, else the log's step start to the failure line."""
    if ev["seconds"] is not None:
        return ev["seconds"] / 60
    if ev["step"] is None or ev["t_fail"] is None:
        return None
    gap = ev["t_fail"] - ev["step"]
    if gap < 0:
        gap += 1440   # the clock passed midnight between the step start and the failure
    return gap if gap <= 1440 else None


def scan_log(path, source):
    """Return the failure events of one log, in file order."""
    try:
        mtime = dt.datetime.fromtimestamp(os.path.getmtime(path))
        handle = open(path, encoding="utf-8", errors="replace")
    except OSError:
        return []
    events = []
    step = None        # clock minute of the latest "== ..." header, where the failed step started
    last_min = None    # clock minute of the latest line that has a time
    last_full = None   # the latest full date and time the log gives
    in_tb = False
    tb = []
    last_event = -10 ** 9
    with handle:
        for n, raw in enumerate(handle, 1):
            line = raw.rstrip("\r\n")
            clk = clock(line)
            if clk:
                last_min = clk[0]
                last_full = clk[1] or last_full
                if line.startswith("=="):
                    step = last_min
            if in_tb:
                if EXCEPTION.match(line):
                    in_tb = False
                    events.append(new_event(line, tb + [line], last_min, step, last_full or mtime, source))
                    last_event = n
                    continue
                if len(tb) < TRACEBACK_LINES:
                    tb.append(line)
                if not FAILED.search(line):
                    continue
                # a FAILED footer ends a traceback that never named its exception
                in_tb = False
                events.append(new_event("traceback with no exception line", tb, last_min, step,
                                        last_full or mtime, source))
                last_event = n
            if TRACEBACK.search(line):
                in_tb, tb = True, [line]
                continue
            if not MARKER.search(line):
                continue
            if FAILED.search(line) and events and n - last_event <= ATTACH_LINES:
                # the footer closes the failure above it: keep its time and count the failure once
                if clk:
                    events[-1]["t_fail"] = last_min
                continue
            events.append(new_event(line, [line], last_min, step, last_full or mtime, source))
            last_event = n
        if in_tb:
            events.append(new_event("traceback with no exception line", tb, last_min, step,
                                    last_full or mtime, source))
    return events


def scan_ledger(path, source):
    """Return the failed rows of one ledger file, with their error text or, if none, the note the runner wrote."""
    try:
        handle = open(path, encoding="utf-8", errors="replace")
    except OSError:
        return []
    events = []
    with handle:
        for raw in handle:
            try:
                row = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(row, dict) or row.get("ok") not in (0, False):
                continue
            failure = row.get("failure") if isinstance(row.get("failure"), dict) else {}
            if failure:
                sig = str(failure.get("message") or "")
                if failure.get("type"):
                    sig = f"{failure['type']}: {sig}"
                block = str(failure.get("traceback") or "").splitlines()
            else:
                sig = str(row.get("note") or row.get("ended") or "")
                block = [sig]
            if not sig.strip():
                sig = "failed run with no error text recorded"
                block = [sig]
            seconds = row.get("seconds")
            if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
                seconds = None
            events.append(new_event(sig, block, None, None, parse_iso(row.get("at")), source, seconds))
    return events


def denied(name):
    """True when a folder or file name holds one of the contract's deny words."""
    lowered = name.lower()
    return any(word in lowered for word in DENY_WORDS)


def iter_logs(root):
    """Yield every log path under work/, pruning folders and files whose names hit the deny words, and the records
    tooling's own folders (SKIP_DIRS): their logs echo incident signatures back (the patterns report prints them) and
    hold selftest output, so reading them would count the records' own checks as incidents (27 such rows on the second
    build, 2026-10-13)."""
    for dirpath, dirnames, filenames in os.walk(os.path.join(root, "work")):
        dirnames[:] = [d for d in dirnames if not denied(d) and d not in SKIP_DIRS]
        for name in filenames:
            if name.lower().endswith(LOG_EXTENSIONS) and not denied(name):
                yield os.path.join(dirpath, name)


def rel(path, root):
    """A repo-relative, forward-slash path, redacted like every stored line."""
    return redact(os.path.relpath(path, root).replace(os.sep, "/"))


def build(root, since=None):
    """Return the incident rows for the logs and the ledger under root."""
    events = []
    for path in sorted(iter_logs(root)):
        events += scan_log(path, rel(path, root))
    for path in sorted(glob.glob(os.path.join(root, "ledger", "*.jsonl"))):
        events += scan_ledger(path, rel(path, root))
    groups = {}
    for ev in events:
        if since and ev["at"] and ev["at"] < since:
            continue
        sig = signature(ev["sig"])
        if not sig:
            continue
        g = groups.get(sig)
        if g is None:
            g = groups[sig] = {"cause": cause_of(sig), "count": 0, "ats": [], "minutes": [],
                               "sources": [], "example": []}
        g["count"] += 1
        if ev["at"]:
            g["ats"].append(ev["at"])
        minutes = minutes_of(ev)
        if minutes is not None:
            g["minutes"].append(minutes)
        if ev["source"] not in g["sources"] and len(g["sources"]) < 10:
            g["sources"].append(ev["source"])
        if not g["example"]:
            g["example"] = [redact(line)[:300] for line in ev["block"][-5:]]
    rows = []
    for sig in sorted(groups):
        g = groups[sig]
        rows.append({
            "signature": sig,
            "cause": g["cause"],
            "count": g["count"],
            "first_at": min(g["ats"]).isoformat(timespec="seconds") if g["ats"] else None,
            "last_at": max(g["ats"]).isoformat(timespec="seconds") if g["ats"] else None,
            "minutes_lost": round(sum(g["minutes"]), 2) if g["minutes"] else None,
            "sources": g["sources"],
            "example": g["example"],
        })
    return rows


def write(rows, out):
    """Write one JSON row per line."""
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


LOG_RUN = (
    "== v9 start 10:00:00\n"
    "epoch 1 loss 0.5\n"
    "Traceback (most recent call last):\n"
    '  File "x.py", line 3, in <module>\n'
    "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 3.92 GiB. token=abcdefabcdefabcdefabcdefabcdefab\n"
    "== v9 FAILED 10:12:30\n"
)
LEDGER_ROWS = [
    {"at": "2026-10-12T10:00:00", "ok": 0, "seconds": 600,
     "failure": {"type": "RuntimeError", "message": "Cannot find a working triton installation.",
                 "traceback": "RuntimeError: Cannot find a working triton installation."}},
    {"at": "2026-10-12T11:00:00", "ok": 1, "seconds": 5},
    {"at": "2026-10-12T12:00:00", "ok": 0, "seconds": 30,
     "ended": "no record: the process was killed or crashed"},
]


def selftest():
    """Build made-up logs and ledger rows in a temp folder and check the grouping, the minutes, the deny rule and the redaction."""
    root = tempfile.mkdtemp(prefix="incidents_")
    for folder in ("work/a", "work/test", "work/records-10x/build", "ledger"):
        os.makedirs(os.path.join(root, *folder.split("/")))
    with open(os.path.join(root, "work", "records-10x", "build", "patterns.log"), "w", encoding="utf-8") as handle:
        handle.write("CUDA out of memory\nKilled\n")      # the tooling's own log: never an incident
    with open(os.path.join(root, "work", "a", "run.log"), "w", encoding="utf-8") as handle:
        handle.write(LOG_RUN)
    with open(os.path.join(root, "work", "a", "two.out"), "w", encoding="utf-8") as handle:
        handle.write("two: loss nan at step 5\n")
    with open(os.path.join(root, "work", "test", "skip.log"), "w", encoding="utf-8") as handle:
        handle.write("Killed\n")
    with open(os.path.join(root, "ledger", "fake.jsonl"), "w", encoding="utf-8") as handle:
        for row in LEDGER_ROWS:
            handle.write(json.dumps(row) + "\n")
    rows = build(root)
    out = os.path.join(root, "records", "incidents", "incidents.jsonl")
    write(rows, out)
    by_cause = {r["cause"]: r for r in rows}
    text = json.dumps(rows)
    assert len(rows) == 4, rows
    assert by_cause["oom"]["minutes_lost"] == 12.5 and by_cause["oom"]["count"] == 1, by_cause["oom"]
    assert by_cause["import_or_env"]["minutes_lost"] == 10.0, by_cause["import_or_env"]
    assert by_cause["deadline_or_killed"]["minutes_lost"] == 0.5, by_cause["deadline_or_killed"]
    assert by_cause["nan"]["minutes_lost"] is None, by_cause["nan"]
    assert "abcdefabcdef" not in text and "work/test" not in text and "records-10x" not in text, text
    with open(out, encoding="utf-8") as handle:
        assert len(handle.readlines()) == 4
    print("selftest ok: %d incidents from the made-up logs and ledger rows" % len(rows))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Group the failures in work/ logs and failed ledger rows into "
                                             "records/incidents/incidents.jsonl.")
    ap.add_argument("--since", help="only failures on or after this ISO date or time, e.g. 2026-10-01")
    ap.add_argument("--out", help="output file (default: records/incidents/incidents.jsonl under --root)")
    ap.add_argument("--root", default=ROOT, help="repository root to read (the selftest points it at a temp folder)")
    ap.add_argument("--selftest", action="store_true", help="run on made-up logs in a temp folder")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    since = None
    if args.since:
        since = parse_iso(args.since)
        if since is None:
            ap.error("--since needs an ISO date or time, e.g. 2026-10-01")
    out = args.out or os.path.join(args.root, "records", "incidents", "incidents.jsonl")
    rows = build(args.root, since)
    write(rows, out)
    print(f"wrote {len(rows)} incidents to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
