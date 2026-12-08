"""Ideas 75 and 76: one mark per spot (docs/efficiency, bars written 2026-10-06 23:36 before this code).

In each scan, in the order of the score, a place is kept unless a place already kept lies within R mm of it (greedy
suppression). Every place keeps a score: kept (1 + p) / 2, suppressed p / 2, so each group keeps its order and every
kept place ranks above every suppressed one. R is chosen for each fold from GRID by the CPM of the other four folds'
scans (the largest; a tie goes to the smaller R) and applied to that fold, so the result is out of fold.

    python work/list_nms.py run --candidates A.csv --out B.csv [--column p2]
    python work/list_nms.py selftest
Processor only; reads the candidates and LUNA16's key, writes B (A's columns, the score column replaced)."""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path[:0] = [os.path.join(ROOT, "modalities", "ct", "eval"), ROOT]
import froc  # noqa: E402

XYZ = ["coordX", "coordY", "coordZ"]
GRID = (0.0, 3.0, 5.0, 7.0, 10.0, 12.0, 15.0, 20.0, 25.0)


def keep_masks(xyz, score, radii):
    """Greedy suppression in one scan: a bool array (len(score), len(radii)), True where the place is kept at that R."""
    n = len(score)
    out = np.ones((n, len(radii)), dtype=bool)
    if n < 2:
        return out
    order = np.argsort(-score, kind="stable")
    x = xyz[order]
    d = np.sqrt(((x[:, None, :] - x[None, :, :]) ** 2).sum(-1))
    for j, r in enumerate(radii):
        if r <= 0:
            continue
        near = np.full(n, np.inf)
        kept = np.zeros(n, dtype=bool)
        for i in range(n):
            if near[i] >= r:
                kept[i] = True
                np.minimum(near, d[i], out=near)
        out[order, j] = kept
    return out


def all_masks(c, column, radii):
    masks = np.ones((len(c), len(radii)), dtype=bool)
    xyz, p = c[XYZ].to_numpy(float), c[column].to_numpy(float)
    for _, idx in c.groupby("seriesuid", sort=False).indices.items():
        masks[idx] = keep_masks(xyz[idx], p[idx], radii)
    return masks


def transform(p, kept):
    return np.where(kept, (1.0 + p) / 2.0, p / 2.0)


def fold_cpms(c, column, masks, ann, exc, uids, scan_fold, folds):
    """cpm[k][j]: the CPM over the scans of every fold but k, at radius j (k = None: every scan)."""
    out = {}
    for j in range(masks.shape[1]):
        f = c[["seriesuid"] + XYZ].assign(probability=transform(c[column].to_numpy(float), masks[:, j]))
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
    print("%d places in %d scans, folds %s; grid %s mm" % (len(c), c.seriesuid.nunique(), folds, list(GRID)))
    masks = all_masks(c, a.column, GRID)
    print("suppressed at each R (all scans): " + ", ".join("%g mm %d" % (r, int((~masks[:, j]).sum()))
                                                         for j, r in enumerate(GRID)) + " (%.0f s)" % (time.time() - t0))
    cp = fold_cpms(c, a.column, masks, ann, exc, uids, scan_fold, folds)
    print("CPM on all scans at each R (reported, never used to choose): "
          + ", ".join("%g %.4f" % (r, v) for r, v in zip(GRID, cp[None])))
    p = c[a.column].to_numpy(float)
    newp = np.empty(len(c))
    chosen = {}
    for k in folds:
        best = max(range(len(GRID)), key=lambda j: (round(cp[k][j], 12), -j))
        chosen[k] = best
        rows = (c.fold == k).to_numpy()
        newp[rows] = transform(p[rows], masks[rows, best])
        print("fold %s: R %g mm chosen on the other folds (their CPM %s); %d of its %d places suppressed"
              % (k, GRID[best], " ".join("%.4f" % v for v in cp[k]), int((~masks[rows, best]).sum()), int(rows.sum())))
    kept_rows = np.zeros(len(c), dtype=bool)
    for k, j in chosen.items():
        rows = (c.fold == k).to_numpy()
        kept_rows[rows] = masks[rows, j]
    base = froc._match(c[["seriesuid"] + XYZ].assign(probability=p), ann, exc, uids)
    only = froc._match(c.loc[kept_rows, ["seriesuid"] + XYZ].assign(probability=p[kept_rows]), ann, exc, uids)
    print("key nodules with a mark: %d before, %d among the kept places (%d lost their only marks)"
          % (len(base["tp_prob"]), len(only["tp_prob"]), len(base["tp_prob"]) - len(only["tp_prob"])))
    out = c.copy()
    out[a.column] = newp
    out.to_csv(a.out, index=False)
    print("wrote %s (%d places, %.0f s)" % (a.out, len(out), time.time() - t0))


def selftest():
    xyz = np.array([[0, 0, 0], [2, 0, 0], [10, 0, 0], [11, 0, 0]], float)
    p = np.array([0.9, 0.8, 0.7, 0.6])
    m = keep_masks(xyz, p, (0.0, 3.0, 20.0))
    assert m[:, 0].all(), "R 0 keeps all"
    assert list(m[:, 1]) == [True, False, True, False], m[:, 1]
    assert list(m[:, 2]) == [True, False, False, False], m[:, 2]
    chain = keep_masks(np.array([[0, 0, 0], [2.5, 0, 0], [5, 0, 0]], float), np.array([0.9, 0.8, 0.7]), (3.0,))
    assert list(chain[:, 0]) == [True, False, True], "greedy: a suppressed place suppresses nothing"
    shuffled = keep_masks(xyz[::-1], p[::-1], (3.0,))
    assert list(shuffled[::-1, 0]) == [True, False, True, False], "row order does not matter"
    edge = keep_masks(np.array([[0, 0, 0], [3, 0, 0]], float), np.array([0.9, 0.8]), (3.0,))
    assert edge[:, 0].all(), "exactly R apart is kept (within means closer than R)"
    t = transform(np.array([0.9, 0.0001, 0.95, 0.3]), np.array([True, True, False, False]))
    assert t[1] > t[2] and t[0] > t[1] and t[2] > t[3], t
    # the weighted per-fold CPM equals froc.score on that subset of scans
    ann, exc, uids = froc.load_reference()
    path = os.path.join(ROOT, "work/eval/lung/fpr-stack58/candidates_oof_sys5_tta8top32_inlung.csv")
    c = pd.read_csv(path)
    keep = sorted(c.seriesuid.unique())[:80]
    c = c[c.seriesuid.isin(keep)].reset_index(drop=True)
    sub = [u for u in uids if u in set(keep)]
    sf = c.groupby("seriesuid").fold.first().to_dict()
    masks = all_masks(c, "p2", (0.0, 10.0))
    cp = fold_cpms(c, "p2", masks, ann, exc, sub, sf, sorted(c.fold.unique()))
    for j in range(2):
        f = c[["seriesuid"] + XYZ].assign(probability=transform(c.p2.to_numpy(float), masks[:, j]))
        assert abs(froc.score(f, ann, exc, sub)["cpm"] - cp[None][j]) < 1e-12, "all-scan CPM differs from froc.score"
        k = sorted(c.fold.unique())[0]
        rest = [u for u in sub if sf[u] != k]
        assert abs(froc.score(f, ann, exc, rest)["cpm"] - cp[k][j]) < 1e-12, "fold CPM differs from froc.score"
    assert abs(cp[None][0] - froc.score(c[["seriesuid"] + XYZ].assign(probability=c.p2), ann, exc, sub)["cpm"]) < 1e-12, \
        "R 0 changes the CPM"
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
