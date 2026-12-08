"""X-ray: one run against another on GRAZPEDWRI-DX development out-of-fold, paired by patient.

Both runs' out-of-fold scores are read on the same pictures, and the same patient resamples are
drawn for both, so the interval on B minus A is for the difference itself (not two overlapping
intervals). Rows: all pictures and first visits (`initial_exam`); the numbers are the ones the
fracture row of docs/VS_DOCTORS.md uses: healthy cleared when catching 93 of 100 breaks (BoneView's
catching), breaks caught when clearing 98 of 100 healthy (BoneView's clearing), and AUROC.
The cut-offs are read off the same development scores (a curve's points, not a test result);
nothing here opens the test split.

With --dataset fracatlas the adults' FracAtlas pictures of the same runs' oof_dev.csv are read instead (each
picture its own patient, one subset "all"), and the false alarms are added: healthy pictures flagged at each run's
own fitted FracAtlas threshold (meta.json), and at catching 93 of 100 breaks (100 minus cleared_at_caught_93).

Usage: python paired.py A B [--boot 1000] [--dataset grazpedwri|fracatlas]
       (A, B: run folders under work/eval/xray, e.g. detector-v140 detector-v164)
Writes work/eval/xray/<B>/paired_vs_<A>.json (paired_vs_<A>.fracatlas.json for FracAtlas) and prints it."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(os.path.dirname(os.path.dirname(HERE)))]
import visits  # noqa: E402  arkitect-allow: test-floor-loosened - after the sys.path line, as in every eval script here


def auroc(t, s):
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    ss = s[order]
    # average ranks over ties
    _, first, counts = np.unique(ss, return_index=True, return_counts=True)
    avg = first + (counts + 1) / 2.0
    ranks[order] = np.repeat(avg, counts)
    n1 = int((t == 1).sum())
    n0 = len(t) - n1
    return float((ranks[t == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def metrics(t, s, thr=None):
    m = {"cleared_at_caught_93": 100 * visits.cleared_at_caught(t, s, 0.93),
         "caught_at_cleared_98": 100 * visits.caught_at_cleared(t, s, 0.98), "auroc": auroc(t, s)}
    if thr is not None:                 # FracAtlas: false alarms per 100 healthy, and breaks caught, at the run's cut-off
        m["false_alarms_at_thr"] = 100 * float((s[t == 0] >= thr).mean())
        m["caught_at_thr"] = 100 * float((s[t == 1] >= thr).mean())
    return m


def oof(run, dataset):
    """The run's out-of-fold rows of one dataset and its fitted threshold there; each picture its own patient."""
    import pandas as pd
    model = os.path.join(visits.OUT, run, "model")
    d = pd.read_csv(os.path.join(model, "oof_dev.csv"))
    d = d[d.dataset == dataset].copy()
    with open(os.path.join(model, "meta.json"), encoding="utf-8") as fh:
        thr = json.load(fh)["thresholds"][dataset]
    d["first"] = True
    return d, thr


def main(a, b, boot, dataset="grazpedwri"):
    ta = tb = None
    if dataset == "grazpedwri":
        fa, fb = visits.frame(a), visits.frame(b)
        subsets = ("all", "first")
    else:
        (fa, ta), (fb, tb) = oof(a, dataset), oof(b, dataset)
        subsets = ("all",)
    df = fa[["image", "patient", "truth", "score", "first"]].merge(
        fb[["image", "score"]], on="image", suffixes=("_a", "_b"), validate="one_to_one")
    out = {"A": a, "B": b, "boot": boot, "dataset": dataset, "subsets": {}}
    if ta is not None:
        out["thresholds"] = {"A": ta, "B": tb}
    rng = np.random.default_rng(0)
    for subset in subsets:
        d = df if subset == "all" else df[df["first"]]
        t = d.truth.to_numpy().astype(int)
        sa, sb = d.score_a.to_numpy(), d.score_b.to_numpy()
        pats = d.patient.astype(str).to_numpy()
        up, inv = np.unique(pats, return_inverse=True)
        rows = [np.flatnonzero(inv == i) for i in range(len(up))]
        ma, mb = metrics(t, sa, ta), metrics(t, sb, tb)
        diffs = {k: [] for k in ma}
        for _ in range(boot):
            idx = np.concatenate([rows[i] for i in rng.integers(0, len(up), len(up))])
            if t[idx].min() == t[idx].max():
                continue
            ra, rb = metrics(t[idx], sa[idx], ta), metrics(t[idx], sb[idx], tb)
            for k in ma:
                diffs[k].append(rb[k] - ra[k])
        out["subsets"][subset] = {"n": len(t), "patients": len(up), "A": ma, "B": mb, "B_minus_A": {
            k: {"diff": mb[k] - ma[k], "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5))}
            for k, v in diffs.items()}}
    path = os.path.join(visits.OUT, b, "paired_vs_%s%s.json" % (a, "" if dataset == "grazpedwri" else "." + dataset))
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    argv = sys.argv[1:]
    opt = {k: argv[argv.index(k) + 1] for k in ("--boot", "--dataset") if k in argv}
    args = [x for i, x in enumerate(argv) if not x.startswith("--") and (i == 0 or argv[i - 1] not in opt)]
    main(args[0], args[1], int(opt.get("--boot", 1000)), opt.get("--dataset", "grazpedwri"))
