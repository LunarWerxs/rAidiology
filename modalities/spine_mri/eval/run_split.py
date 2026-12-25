"""One command per split: SPIDER -> NIfTI (prepare.py) -> TotalSpineSeg -> Dice matching (match.py)
-> baseline (a) rules (rules.py) -> work/eval/predictions.csv (every pred_*.csv present).
It needs a GPU and takes hours: python modalities/spine_mri/eval/run_split.py dev.
The test split is run once, by final_eval.py, never by hand.
Usage: python run_split.py <dev|test> [--skip-prepare] [--skip-tss] | --collect-only"""
import glob
import os
import sys
import time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))  # the repository root
from core import paths  # noqa: E402
paths.use("spine_mri")
import match  # noqa: E402
import prepare  # noqa: E402
from spider import guard_test  # noqa: E402
import rules  # noqa: E402

TSS_DATA = os.path.join(paths.WORK, "tss_data")
EVAL = os.path.dirname(prepare.WORK)


def collect():
    parts = sorted(glob.glob(os.path.join(EVAL, "pred_*_*.csv")))
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    out = os.path.join(EVAL, "predictions.csv")
    df.to_csv(out, index=False)
    print("predictions.csv:", len(df), "rows from", [os.path.basename(p) for p in parts])


def main(split, skip_tss=False, skip_prepare=False, localisation="tss"):
    guard_test(split)
    t0 = time.time()
    if not skip_prepare:
        prepare.main(split)
    print(f"[{time.time() - t0:.0f}s] prepared", flush=True)
    base = os.path.join(prepare.WORK, split)
    if not skip_tss and localisation == "tss":
        from tss import segment_chunked  # noqa: PLC0415  lazy import so RAIDIOLOGY_NO_TSS=1 works
        t2 = os.path.join(base, "t2")
        segment_chunked(t2, os.path.join(base, "tss"), TSS_DATA)
        print(f"[{time.time() - t0:.0f}s] TotalSpineSeg done on {len(os.listdir(t2))} volumes", flush=True)
    elif localisation in ("finder", "outliner"):
        print(f"[{time.time() - t0:.0f}s] localisation={localisation} (TSS skipped)", flush=True)
    if os.path.isdir(os.path.join(base, "tss")):
        match.main(split)
        rules.main(split)
    collect()
    print(f"[{time.time() - t0:.0f}s] {split} finished", flush=True)


if __name__ == "__main__":
    if "--collect-only" in sys.argv:
        collect()
    else:
        loc = "tss"
        if "--localisation" in sys.argv:
            loc = sys.argv[sys.argv.index("--localisation") + 1]
        skip_tss = ("--skip-tss" in sys.argv) or (os.environ.get("RAIDIOLOGY_NO_TSS") == "1")
        main(sys.argv[1], skip_tss, "--skip-prepare" in sys.argv, localisation=loc)
