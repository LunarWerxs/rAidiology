"""Ideas 82 and 83: a softer mark per spot (docs/efficiency, bars written 2026-10-07 00:50 before this code).
In each scan a place's distance d to the nearest place with a higher score (the top place: infinite) lowers its score
to p x (1 - exp(-d^2 / s^2)). s is chosen for each fold from GRID by the CPM of the other four folds' scans (the
largest; a tie goes to the smaller s) and applied to that fold, so the result is out of fold. s 0 leaves p unchanged.
    python work/list_soft.py run --candidates A.csv --out B.csv [--column p2]
    python work/list_soft.py selftest
Processor only; reads the candidates and LUNA16's key, writes B (A's columns, the score column replaced)."""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path[:0] = [os.path.join(ROOT, "modalities", "ct", "eval"), ROOT, HERE]
import froc  # noqa: E402
import list_nms as N  # noqa: E402

XYZ = N.XYZ
GRID = (0.0, 2.0, 3.0, 5.0, 8.0, 12.0, 16.0)


def nearest_higher(xyz, score):
    """Per place, the distance to the nearest place in the same scan with a strictly higher rank (score order, ties by
    row order); the top place gets inf."""
    n = len(score)
    out = np.full(n, np.inf)
    if n < 2:
        return out
    order = np.argsort(-score, kind="stable")
    x = xyz[order]
    near = np.full(n, np.inf)
    for i in range(1, n):
        d = np.sqrt(((x[:i] - x[i]) ** 2).sum(-1))
        near[i] = d.min()
    out[order] = near
    return out


def all_nearest(c, column):
    xyz, p = c[XYZ].to_numpy(float), c[column].to_numpy(float)
    d = np.full(len(c), np.inf)
    for _, idx in c.groupby("seriesuid", sort=False).indices.items():
        d[idx] = nearest_higher(xyz[idx], p[idx])
    return d


def soft(p, d, s):
    if s <= 0:
        return p.copy()
    with np.errstate(over="ignore"):
        return p * (1.0 - np.exp(-(d ** 2) / s ** 2))


def fold_cpms(c, scores, ann, exc, uids, scan_fold, folds):
    """cpm[k][j]: the CPM over the scans of every fold but k for score array j (k = None: every scan)."""
    out = {}
    for sc in scores:
        f = c[["seriesuid"] + XYZ].assign(probability=sc)
        m = froc._match(f, ann, exc, uids)
        prob, gt, scan, last = froc._curve_inputs(m)
        sf = np.array([scan_fold.get(u, -99) for u in m["uids"]])
        for k in list(folds) + [None]:
            w_scan = (sf != k).astype(float) if k is not None else np.ones(len(sf))
            fps, sens = froc._curve(gt, w_scan[scan], last, float(w_scan @ m["lesions"]), float(w_scan.sum()))
            out.setdefault(k, []).append(float(froc._sens_at(fps, sens).mean()))
    return out


def run(a):
    t0 = time.time()
    c = pd.read_csv(a.candidates)
    ann, exc, uids = froc.load_reference()
    if "fold" not in c:
        sys.exit("the candidates carry no fold column")
    per = c.groupby("seriesuid").fold.nunique()
    if (per != 1).any():
        sys.exit("%d scans carry more than one fold" % int((per != 1).sum()))
    scan_fold = c.groupby("seriesuid").fold.first().to_dict()
    folds = sorted(c.fold.unique())
    p = c[a.column].to_numpy(float)
    d = all_nearest(c, a.column)
    print("%d places in %d scans, folds %s; grid s %s mm; nearest stronger place: median %.1f mm, %d within 5 mm "
          "(%.0f s)" % (len(c), c.seriesuid.nunique(), folds, list(GRID), float(np.median(d[np.isfinite(d)])),
                        int((d < 5).sum()), time.time() - t0))
    scores = [soft(p, d, s) for s in GRID]
    cp = fold_cpms(c, scores, ann, exc, uids, scan_fold, folds)
    print("CPM on all scans at each s (reported, never used to choose): "
          + ", ".join("%g %.4f" % (s, v) for s, v in zip(GRID, cp[None])))
    newp = np.empty(len(c))
    for k in folds:
        best = max(range(len(GRID)), key=lambda j: (round(cp[k][j], 12), -j))
        rows = (c.fold == k).to_numpy()
        newp[rows] = scores[best][rows]
        print("fold %s: s %g mm chosen on the other folds (their CPM %s)"
              % (k, GRID[best], " ".join("%.4f" % v for v in cp[k])))
    base = froc._match(c[["seriesuid"] + XYZ].assign(probability=p), ann, exc, uids)
    halved = c.assign(ratio=np.where(p > 0, newp / np.maximum(p, 1e-300), 1.0))
    low = froc._match(halved.loc[halved.ratio >= 0.5, ["seriesuid"] + XYZ].assign(
        probability=p[(halved.ratio >= 0.5).to_numpy()]), ann, exc, uids)
    print("key nodules with a mark: %d; with a mark kept at half its score or more: %d (%d only had marks lowered "
          "below half)" % (len(base["tp_prob"]), len(low["tp_prob"]), len(base["tp_prob"]) - len(low["tp_prob"])))
    out = c.copy()
    out[a.column] = newp
    out.to_csv(a.out, index=False)
    print("wrote %s (%d places, %.0f s)" % (a.out, len(out), time.time() - t0))


def selftest():
    xyz = np.array([[0, 0, 0], [2, 0, 0], [10, 0, 0], [11, 0, 0]], float)
    p = np.array([0.9, 0.8, 0.7, 0.6])
    d = nearest_higher(xyz, p)
    assert np.isinf(d[0]) and np.allclose(d[1:], [2.0, 8.0, 1.0]), d
    d2 = nearest_higher(xyz[::-1], p[::-1])
    assert np.isinf(d2[-1]) and np.allclose(d2[::-1][1:], [2.0, 8.0, 1.0]), "row order does not matter"
    assert np.array_equal(soft(p, d, 0.0), p), "s 0 is no change"
    q = soft(p, d, 3.0)
    assert q[0] == p[0] and q[3] < q[2] and q[1] < p[1], q
    assert abs(q[2] - 0.7 * (1 - np.exp(-64 / 9))) < 1e-12
    ann, exc, uids = froc.load_reference()
    path = os.path.join(ROOT, "work/eval/lung/fpr-stack58/candidates_oof_sys5_tta8top32_inlung.csv")
    c = pd.read_csv(path)
    keep = sorted(c.seriesuid.unique())[:80]
    c = c[c.seriesuid.isin(keep)].reset_index(drop=True)
    sub = [u for u in uids if u in set(keep)]
    sf = c.groupby("seriesuid").fold.first().to_dict()
    dd = all_nearest(c, "p2")
    scores = [soft(c.p2.to_numpy(float), dd, s) for s in (0.0, 5.0)]
    cp = fold_cpms(c, scores, ann, exc, sub, sf, sorted(c.fold.unique()))
    for j, sc in enumerate(scores):
        f = c[["seriesuid"] + XYZ].assign(probability=sc)
        assert abs(froc.score(f, ann, exc, sub)["cpm"] - cp[None][j]) < 1e-12, "all-scan CPM differs from froc.score"
        k = sorted(c.fold.unique())[0]
        rest = [u for u in sub if sf[u] != k]
        assert abs(froc.score(f, ann, exc, rest)["cpm"] - cp[k][j]) < 1e-12, "fold CPM differs from froc.score"
    print("selftest ok (%d places in %d scans)" % (len(c), len(keep)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--candidates", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--column", default="p2")
    sp.add_parser("selftest")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else selftest()
