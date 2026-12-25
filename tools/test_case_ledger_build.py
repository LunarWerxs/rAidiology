"""case_ledger build with its inputs missing or cut short (tools/case_ledger.py). Made-up files in a temp folder.

Why. work/ is not in git, so a fresh copy or a worktree has no work/eval, and a full disk leaves files cut short. A
build then used to remove the records it could not rebuild and report success.

    python tools/test_case_ledger_build.py
"""
import contextlib
import io
import os
import shutil
import sys
import tempfile

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import case_ledger as cl  # noqa: E402


def setup(w):
    for v in (1, 2):
        cl.put(w, "eval/mammo-v%d/oof.csv" % v, frame=pd.DataFrame(
            {"path": ["a", "b"], "patient": ["1", "2"], "label": [1, 0], "logit": [0.1, 0.9]}))
        cl.put(w, "eval/malignancy-v%d/oof.csv" % v, frame=pd.DataFrame(
            {"seriesuid": ["s", "s"], "coordX": [1., 2.], "coordY": [1., 2.], "coordZ": [1., 2.], "label": [1, 0],
             "logit": [0.1, 0.9]}))


def build(w, root="eval"):
    args = ["build", "--root", os.path.join(w, root), "--out", os.path.join(w, "out"), "--db",
            os.path.join(w, "c.sqlite"), "--matrices", os.path.join(w, "m")]
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        try:
            return cl.main(args) or 0
        except SystemExit as e:
            return e.code


def held(w):
    out = {}
    for d in ("out", "m"):
        for n in sorted(os.listdir(os.path.join(w, d))):
            with open(os.path.join(w, d, n), "rb") as f:
                out[d + "/" + n] = f.read()
    return out


def check(w, what, root="eval"):
    before = held(w)
    code = build(w, root)
    assert code, "%s: the build reported success" % what
    assert held(w) == before, "%s: the records changed: %s -> %s" % (what, sorted(before), sorted(held(w)))


def main():
    w = tempfile.mkdtemp(prefix="case-ledger-")
    try:
        setup(w)
        assert build(w) == 0 and "out/lung.jsonl" in held(w)
        check(w, "no work/eval", "nowhere")
        for v in (1, 2):
            open(os.path.join(w, "eval", "malignancy-v%d" % v, "oof.csv"), "w").close()
        check(w, "a set's files cut short")
        for v in (1, 2):
            shutil.rmtree(os.path.join(w, "eval", "malignancy-v%d" % v))
        check(w, "a set's files absent")
        setup(w)
        open(os.path.join(w, "out", "gone.jsonl"), "w").close()      # a set no build makes any more still goes
        assert build(w) == 0 and "out/gone.jsonl" not in held(w)
    finally:
        shutil.rmtree(w, ignore_errors=True)
    print("case ledger build tests: PASS")


if __name__ == "__main__":
    main()
