"""Idea 190: a learned blend of the base list score and the det-v1 and det-v2 heat, fitted leave-one-fold-out.

Per place, the features are the base logit (standardised on the other four folds, as in list_fold0) and each heat source
cross-fitted within the fold by patient halves (list_crossfit.crossfit_heat: deployable). The label is a proxy for the
official match: the place lies within an annotation's radius (froc._radius_sq, the official test) in its own scan. For
each fold k a ridge logistic regression is fitted on the other four folds' places and applied to fold k; the soft rule
(s mm) is then applied within the fold's scans as in list_fold0. Scoring stays the official CPM (froc_compare); the
proxy label only trains. Nothing is chosen on the fold being scored.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import list_blend as B  # noqa: E402
import list_crossfit as X  # noqa: E402
import list_soft as S  # noqa: E402

XYZ = B.XYZ


def hit_labels(c, ann):
    """1 where a place lies inside an annotation's radius in its own scan (the official test), else 0."""
    import froc
    r2 = froc._radius_sq(ann)
    axyz = ann[XYZ].to_numpy(float)
    aid = ann.seriesuid.astype(str).to_numpy()
    cxyz = c[XYZ].to_numpy(float)
    cid = c.seriesuid.astype(str).to_numpy()
    y = np.zeros(len(c), dtype=float)
    by = {}
    for i, u in enumerate(aid):
        by.setdefault(u, []).append(i)
    for u, rows in by.items():
        idx = np.flatnonzero(cid == u)
        if len(idx) == 0:
            continue
        rows = np.array(rows)
        d2 = ((cxyz[idx][:, None, :] - axyz[rows][None, :, :]) ** 2).sum(axis=2)
        y[idx] = (d2 < r2[rows][None, :]).any(axis=1)
    return y


def fit_logistic(F, y, l2=1.0, iters=50):
    """Ridge logistic regression by Newton steps; the intercept is not penalised. Returns (bias, weights)."""
    n, d = F.shape
    A = np.hstack([np.ones((n, 1)), F])
    beta = np.zeros(d + 1)
    pen = np.eye(d + 1) * l2
    pen[0, 0] = 0.0
    for _ in range(iters):
        p = B.sigmoid(A @ beta)
        g = A.T @ (p - y) + pen @ beta
        H = (A * (p * (1 - p))[:, None]).T @ A + pen + 1e-9 * np.eye(d + 1)
        step = np.linalg.solve(H, g)
        beta -= step
        if np.abs(step).max() < 1e-8:
            break
    return beta[0], beta[1:]


def read_learned(base, heats, y, s, column="p2", feature="heat_max3", l2=1.0):
    """base: places with fold; heats: list of heat frames; y: proxy label per base row. Returns the scored places and
    {fold: (bias, weights)}."""
    fold = base.fold.to_numpy()
    uid = base.seriesuid.astype(str).to_numpy()
    L = B.logit(base[column].to_numpy(float))
    cols = []
    for h in heats:
        _, feat = B.join(base, h, feature)
        cols.append(X.crossfit_heat(feat, fold, uid))
    parts, coefs = [], {}
    for k in np.unique(fold):
        other = fold != k
        F = np.column_stack([B.standardise(L, other)] + cols)
        b, w = fit_logistic(F[other], y[other], l2)
        coefs[int(k)] = (b, w)
        c = base[fold == k].reset_index(drop=True)
        c[column] = B.sigmoid(b + F[fold == k] @ w)
        d = S.all_nearest(c, column)
        c[column] = S.soft(c[column].to_numpy(float), d, s)
        parts.append(c)
    return pd.concat(parts, ignore_index=True), coefs


def run(a):
    import froc
    base = pd.read_csv(a.base, dtype={"seriesuid": str})
    heats = [pd.read_csv(p, dtype={"seriesuid": str}) for p in a.heat]
    ann, _, _ = froc.load_reference()
    y = hit_labels(base, ann)
    print("proxy hits %d of %d places" % (int(y.sum()), len(y)))
    out, coefs = read_learned(base, heats, y, a.s, a.column, a.feature, a.l2)
    for k, (b, w) in sorted(coefs.items()):
        print("fold %d: bias %.3f weights (base, heats...) %s" % (k, b, " ".join("%.3f" % v for v in w)))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out.to_csv(a.out, index=False)
    print("wrote %s: %d places in %d scans" % (a.out, len(out), out.seriesuid.nunique()))


def selftest():
    rng = np.random.default_rng(3)
    F = rng.normal(size=(4000, 2))
    y = (rng.uniform(size=4000) < B.sigmoid(-1.0 + 2.0 * F[:, 0] - 1.0 * F[:, 1])).astype(float)
    b, w = fit_logistic(F, y, 0.1)
    assert abs(b + 1.0) < 0.3 and abs(w[0] - 2.0) < 0.4 and abs(w[1] + 1.0) < 0.4, (b, w)
    n = 120
    uids = np.repeat(["S%d" % i for i in range(12)], n // 12)
    fold = np.repeat(np.arange(4), n // 4)
    base = pd.DataFrame({"seriesuid": uids, "coordX": rng.uniform(0, 300, n), "coordY": rng.uniform(0, 300, n),
                         "coordZ": rng.uniform(0, 300, n), "p2": rng.uniform(0.01, 0.99, n), "fold": fold})
    h = base[XYZ + ["seriesuid", "fold"]].copy()
    h["heat_at"] = rng.normal(size=n)
    h["heat_max3"] = rng.normal(size=n)
    lab = (rng.uniform(size=n) < 0.3).astype(float)
    out, coefs = read_learned(base, [h, h.assign(heat_max3=rng.normal(size=n))], lab, 3.0)
    assert len(out) == n and len(coefs) == 4 and ((out.p2 >= 0) & (out.p2 <= 1)).all()
    print("selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--base", required=True)
    r.add_argument("--heat", required=True, nargs="+")
    r.add_argument("--out", required=True)
    r.add_argument("--s", type=float, default=3.0)
    r.add_argument("--l2", type=float, default=1.0)
    r.add_argument("--column", default="p2")
    r.add_argument("--feature", default="heat_max3")
    sp.add_parser("selftest")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else selftest()
