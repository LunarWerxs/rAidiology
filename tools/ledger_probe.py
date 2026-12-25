"""Runs a trainer's selftest with a recording stand-in for the ledger run, so its led.point and led.number lines run
on made-up data. A selftest passes led=None, so without this a typo in a curve line shows up only in a real run on the
card (records 10x, 2026-10-13: four trainers' lines chain led.point(...).point(...), which only works because
Run.point returns the run).

Every function with a `led` parameter, in every loaded module of modalities/, is wrapped: called with led None, it
gets the stand-in instead. Each point is checked (a string series, numbers that are finite) and counted. A trainer
whose selftest never calls a training function records no series: that is reported, not failed.

Usage:
    python tools/ledger_probe.py <trainer.py> [selftest args]    one trainer, in this process; prints a PROBE line
    python tools/ledger_probe.py --all                           every trainer with a `led=None` parameter and a
                                                                 selftest, four at a time, on the processor
Exit 1 when a selftest fails or a point is not a finite number."""
import functools
import glob
import importlib.util
import inspect
import json
import math
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QUIET = 0x08000000 if os.name == "nt" else 0
SERIES, BAD, OTHER = {}, [], {}


class FakeRun:
    """Stands in for core.ledger.Run inside the trainer: point() is checked and counted, any other call is counted.
    Each returns the stand-in, as Run's methods return the run, so chained calls work."""

    def point(self, series, x, y):
        SERIES[series] = SERIES.get(series, 0) + 1
        try:
            ok = isinstance(series, str) and math.isfinite(float(x)) and math.isfinite(float(y))
        except (TypeError, ValueError):
            ok = False
        if not ok and len(BAD) < 20:
            BAD.append([str(series), repr(x), repr(y)])
        return self

    def __getattr__(self, name):
        def call(*a, **k):
            OTHER[name] = OTHER.get(name, 0) + 1
            return self
        return call


FAKE = FakeRun()


def wrap(fn):
    sig = inspect.signature(fn)

    @functools.wraps(fn)
    def inner(*a, **k):
        try:
            b = sig.bind(*a, **k)
        except TypeError:
            return fn(*a, **k)
        if b.arguments.get("led") is None:
            b.arguments["led"] = FAKE
        return fn(*b.args, **b.kwargs)
    return inner


def patch_all():
    """Wraps every function with a `led` parameter in every loaded module of the repo's modalities folder."""
    root = os.path.join(REPO, "modalities").replace("\\", "/").lower()
    n = 0
    for mod in list(sys.modules.values()):
        f = (getattr(mod, "__file__", None) or "").replace("\\", "/").lower()
        if not f.startswith(root):
            continue
        for name, obj in list(vars(mod).items()):
            if inspect.isfunction(obj) and obj.__module__ == mod.__name__ and \
                    "led" in inspect.signature(obj).parameters:
                setattr(mod, name, wrap(obj))
                n += 1
    return n


def probe_one(path, args):
    path = os.path.abspath(path)
    sys.argv = [path] + list(args)
    sys.path[:0] = [os.path.dirname(path), REPO]
    name = os.path.splitext(os.path.basename(path))[0]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    wrapped = patch_all()
    try:
        out = mod.main() if hasattr(mod, "main") else mod.selftest()     # grader.py keeps its argv code in __main__
        rc = out if isinstance(out, int) else 0
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    print("PROBE " + json.dumps({"file": os.path.basename(path), "rc": rc, "wrapped": wrapped, "series": SERIES,
                                 "bad": BAD, "other": OTHER}, sort_keys=True), flush=True)
    return 1 if rc or BAD else 0


def trainers():
    """Trainers with a led=None parameter and a selftest mode (nodule.py has no selftest: its smoke mode needs scans)."""
    out = []
    for path in sorted(glob.glob(os.path.join(REPO, "modalities", "*", "eval", "*.py"))):
        text = open(path, encoding="utf-8", errors="replace").read()
        if re.search(r"\bled=None\b", text) and re.search(r"[\"']selftest[\"']", text):
            out.append(path)
    return out


def run_all():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8", RAIDIOLOGY_LEDGER_SAMPLE_S="0")

    def one(path):
        done = subprocess.run([sys.executable, os.path.abspath(__file__), path, "selftest"], cwd=REPO, env=env,
                              capture_output=True, text=True, encoding="utf-8", errors="replace",
                              creationflags=QUIET, timeout=1800)
        line = next((ln[6:] for ln in reversed(done.stdout.splitlines()) if ln.startswith("PROBE ")), None)
        tail = (done.stdout + done.stderr).strip().splitlines()[-1:] or [""]
        return os.path.relpath(path, REPO), done.returncode, json.loads(line) if line else None, tail[0][:200]

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(one, trainers()))
    failed = 0
    for rel, rc, probe, tail in results:
        series = probe["series"] if probe else {}
        failed += bool(rc)
        print("%-46s exit %d  %3d series, %5d points  %s" % (rel, rc, len(series), sum(series.values()),
                                                            "" if not rc else tail))
    print("ledger probe %s: %d trainers, %d failed" % ("FAILED" if failed else "ok", len(results), failed))
    return 1 if failed else 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--all":
        sys.exit(run_all())
    if len(sys.argv) < 2 or not os.path.isfile(sys.argv[1]):      # a word such as selftest is not a trainer
        print(__doc__)
        sys.exit(2)
    sys.exit(probe_one(sys.argv[1], sys.argv[2:]))
