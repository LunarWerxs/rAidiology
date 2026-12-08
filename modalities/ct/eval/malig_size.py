"""Idea 191: does nodule size help cancer-or-not? Reads a malignancy net's out-of-fold nodule scores (oof.csv from
nodule_malignancy.py train: seriesuid, diameter_mm, label, logit, fold) and compares, leave-one-fold-out, the net's logit
alone with a logistic regression on [logit, log diameter]. Each is scored by AUROC per nodule and per patient (a scan's
highest nodule score, label 1 when any of its nodules is malignant), with 95% intervals and the paired difference from
1000 bootstrap resamples of patients (seriesuid; one scan per patient here). Pure numpy/pandas: no net, no data fetch.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from list_learned import fit_logistic  # noqa: E402

BOOT = 1000


def auroc(y, s):
    y, s = np.asarray(y), np.asarray(s, float)
    n1 = int((y == 1).sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = pd.Series(s).rank().to_numpy()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def loo_scores(df):
    """Per row: the logit alone, and the leave-one-fold-out logistic on [logit, log diameter]."""
    lg = df.logit.to_numpy(float)
    ld = np.log(np.maximum(df.diameter_mm.to_numpy(float), 1.0))
    fold = df.fold.to_numpy()
    y = df.label.to_numpy(float)
    F = np.column_stack([lg, ld])
    out = np.full(len(df), np.nan)
    for k in np.unique(fold):
        tr = fold != k
        mu, sd = F[tr].mean(axis=0), F[tr].std(axis=0)
        sd[sd == 0] = 1.0
        b, w = fit_logistic((F[tr] - mu) / sd, y[tr], 1.0)
        out[~tr] = b + ((F[~tr] - mu) / sd) @ w
    return lg, out


def paired(y, a, b, groups, n=BOOT, seed=0):
    idx = pd.Series(np.arange(len(y))).groupby(np.asarray(groups)).apply(lambda x: x.to_numpy()).tolist()
    rng = np.random.default_rng(seed)
    va, vb = [], []
    for _ in range(n):
        pick = np.concatenate([idx[i] for i in rng.integers(len(idx), size=len(idx))])
        x, z = auroc(y[pick], a[pick]), auroc(y[pick], b[pick])
        if x == x and z == z:
            va.append(x)
            vb.append(z)
    va, vb = np.array(va), np.array(vb)
    d = vb - va
    return (auroc(y, a), np.percentile(va, 2.5), np.percentile(va, 97.5),
            auroc(y, b), np.percentile(vb, 2.5), np.percentile(vb, 97.5),
            auroc(y, b) - auroc(y, a), np.percentile(d, 2.5), np.percentile(d, 97.5))


def report(df, tag, n=BOOT):
    df = df[(df.fold >= 0) & df.logit.notna() & df.diameter_mm.notna()].reset_index(drop=True)
    base, sized = loo_scores(df)
    y = df.label.to_numpy(int)
    print("%s: %d nodules, %d scans, %d malignant" % (tag, len(df), df.seriesuid.nunique(), int(y.sum())))
    r = paired(y, base, sized, df.seriesuid.to_numpy(), n)
    print("  per nodule: net %.4f (%.4f to %.4f), net+size %.4f (%.4f to %.4f), difference %+.4f (%+.4f to %+.4f)" % r)
    g = df.assign(base=base, sized=sized).groupby("seriesuid")
    pp = g.agg(base=("base", "max"), sized=("sized", "max"), label=("label", "max")).reset_index()
    r = paired(pp.label.to_numpy(int), pp.base.to_numpy(), pp.sized.to_numpy(), pp.seriesuid.to_numpy(), n)
    print("  per patient (max nodule score): net %.4f (%.4f to %.4f), net+size %.4f (%.4f to %.4f), "
          "difference %+.4f (%+.4f to %+.4f)" % r)
    return r


def selftest():
    rng = np.random.default_rng(5)
    n = 600
    d = np.exp(rng.normal(2.3, 0.5, n))
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-(3 * (np.log(d) - 2.3) + 0.0)))).astype(int)
    df = pd.DataFrame({"seriesuid": ["S%d" % i for i in range(n)], "diameter_mm": d, "label": y,
                       "logit": rng.normal(size=n) + 0.3 * y, "fold": np.arange(n) % 5})
    r = report(df, "synthetic", 100)
    assert r[6] > 0 and r[7] > 0, r      # size carries signal in this synthetic set, so the paired gain is positive
    print("selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof")
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    else:
        df = pd.read_csv(a.oof, dtype={"seriesuid": str})
        if "logit" not in df:
            from math import log
            p = df.p.clip(1e-6, 1 - 1e-6)
            df["logit"] = np.log(p) - np.log1p(-p)
        report(df, os.path.basename(os.path.dirname(a.oof)))
