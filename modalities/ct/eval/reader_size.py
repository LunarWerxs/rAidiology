"""Idea 195: does a size re-score lift the detector's marks on the doctors' line (the one-vs-three row)?

The detector arm's candidates (fpr-soft-det/candidates_oof_det_inlung.csv, column p2) get a second score p3: leave-one-fold-out
logistic on [logit p2, log diameter, has-diameter], the label being a hit on a LUNA16 nodule (within its radius, 3 mm at least).
Only the places det-v1 sized (fold<k>_diameters.csv, about a quarter of the list: the rest are blob places) carry a diameter; the
others get the median log diameter and has-diameter 0, and the coverage is printed. Both columns are then read by reader_line's
gate on the same pairs, keys and patient resamples, so the paired difference (p3 minus p2, points of reference lesions caught at
the doctors' false-alarm count) has a 95% interval from the same resamples.

    python modalities/ct/eval/reader_size.py --candidates <csv> --diameters <det-v1 folder> --cache <folder> [--boot 1000]
    python modalities/ct/eval/reader_size.py --selftest
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import paths  # noqa: E402
import lidc_readers as lr  # noqa: E402
import reader_line as rl  # noqa: E402
from list_learned import fit_logistic  # noqa: E402

ANN = os.path.join(paths.DATASETS, "public", "luna16", "annotations.csv")
XYZ = ["coordX", "coordY", "coordZ"]


def attach_diameters(cand, folder):
    """cand with diameter_mm (NaN where det-v1 did not size the place): nearest sized place of the scan within 1 mm."""
    d = pd.concat([pd.read_csv(f, dtype={"seriesuid": str}) for f in sorted(glob.glob(os.path.join(folder, "fold*_diameters.csv")))])
    by = {u: g for u, g in d.groupby("seriesuid")}
    diam = np.full(len(cand), np.nan)
    for u, g in cand.groupby("seriesuid"):
        if u in by:
            dist, j = cKDTree(by[u][XYZ].to_numpy()).query(g[XYZ].to_numpy())
            v = by[u].diameter_mm.to_numpy()[j]
            diam[g.index.to_numpy()] = np.where(dist <= 1.0, v, np.nan)
    return cand.assign(diameter_mm=diam)


def hit_labels(cand, ann):
    """1 where the place lies within a LUNA16 nodule's radius (3 mm at least) in its scan."""
    y = np.zeros(len(cand))
    by = {u: g for u, g in ann.groupby("seriesuid")}
    for u, g in cand.groupby("seriesuid"):
        if u in by:
            a = by[u]
            dist = np.linalg.norm(g[XYZ].to_numpy()[:, None, :] - a[XYZ].to_numpy()[None, :, :], axis=2)
            rad = np.maximum(a.diameter_mm.to_numpy() / 2, 3.0)
            y[g.index.to_numpy()] = (dist <= rad[None, :]).any(axis=1)
    return y


def rescore(cand, y):
    """p3 per place: leave-one-fold-out logistic on [logit p2, log diameter, has-diameter]."""
    p = cand.p2.clip(1e-9, 1 - 1e-9).to_numpy()
    has = cand.diameter_mm.notna().to_numpy().astype(float)
    ld = np.log(np.maximum(cand.diameter_mm.to_numpy(float), 1.0))
    ld = np.where(has > 0, ld, np.nanmedian(ld[has > 0]))
    F = np.column_stack([np.log(p) - np.log1p(-p), ld, has])
    out = np.full(len(cand), np.nan)
    fold = cand.fold.to_numpy()
    for k in np.unique(fold):
        tr = fold != k
        mu, sd = F[tr].mean(axis=0), F[tr].std(axis=0)
        sd[sd == 0] = 1.0
        b, w = fit_logistic((F[tr] - mu) / sd, y[tr], 1.0)
        out[~tr] = b + ((F[~tr] - mu) / sd) @ w
    return out


def compare(cand, boot, cache, seed=0):
    keys, scores = rl.keys_scores(cache)
    luna = set(pd.read_csv(lr.LUNA_SUBSETS).seriesuid)
    pairs, pat_code = rl.scope(scores, luna)
    n_pat = len(set(pat_code.values()))
    cand = cand[cand.seriesuid.isin({u for u, _ in pairs})]
    res = {}
    cs = {col: rl.collect(cand, col, pairs, keys, pat_code) for col in ("p2", "p3")}
    for key in lr.KEYS:
        ds, per = rl.doctor_pairs(scores, key, pairs, pat_code)
        n_ref, k = int(ds.ref.sum()), int(ds.fa.sum())
        g = {col: rl.make_gate(cs[col][key]) for col in cs}
        ones = np.ones(n_pat, dtype=int)
        caught = {col: g[col].caught(ones, k)[0] for col in g}
        d = {col: rl.bootstrap(g[col], per, n_pat, boot, seed) for col in g}
        diff = d["p3"] - d["p2"]               # the same resamples (same seed, patients, boot), so they pair
        lo, hi = np.percentile(diff, [2.5, 97.5])
        res[key] = dict(ref=n_ref, k=k, p2=caught["p2"], p3=caught["p3"], sens2=100 * caught["p2"] / n_ref,
                        sens3=100 * caught["p3"] / n_ref, diff=100 * (caught["p3"] - caught["p2"]) / n_ref,
                        lo=float(lo), hi=float(hi))
        print("%s: reference lesions %d, doctors' false alarms %d; caught p2 %d (%.2f), p3 %d (%.2f); difference %+.2f (%.2f to %.2f) points -> %s" % (
            key, n_ref, k, caught["p2"], res[key]["sens2"], caught["p3"], res[key]["sens3"], res[key]["diff"], lo, hi,
            "BETTER" if lo > 0 else "WORSE" if hi < 0 else "LEVEL"))
    return res


def selftest():
    rng = np.random.default_rng(3)
    n = 4000
    cand = pd.DataFrame({"seriesuid": ["S%d" % (i % 40) for i in range(n)], "fold": np.arange(n) % 5,
                         "p2": 1 / (1 + np.exp(-rng.normal(-4, 1.5, n))),
                         "diameter_mm": np.where(rng.uniform(size=n) < 0.5, np.exp(rng.normal(2, 0.5, n)), np.nan)})
    y = (rng.uniform(size=n) < 0.02 + 0.2 * np.nan_to_num(cand.diameter_mm.to_numpy() > 10)).astype(float)
    s = rescore(cand, y)
    assert np.isfinite(s).all() and s.shape == (n,)
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates")
    ap.add_argument("--diameters")
    ap.add_argument("--cache")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    cand = pd.read_csv(a.candidates, dtype={"seriesuid": str})
    cand = attach_diameters(cand, a.diameters)
    print("places %d on %d scans; sized by det-v1: %.1f%%" % (len(cand), cand.seriesuid.nunique(), 100 * cand.diameter_mm.notna().mean()))
    y = hit_labels(cand, pd.read_csv(ANN, dtype={"seriesuid": str}))
    print("hit labels: %d of %d places" % (int(y.sum()), len(y)))
    cand["p3"] = rescore(cand, y)
    compare(cand, a.boot, a.cache)


if __name__ == "__main__":
    main()
