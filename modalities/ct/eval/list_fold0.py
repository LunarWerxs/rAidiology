"""Idea 172, the one-fold read: a detector's heat as the second reader of LUNA16's own list, on fold 0 alone.

Idea 136's recipe (list_blend.py, then list_soft.py) needs the detector's heat on all five folds, because it fits each
fold's blend weight and soft radius on the other four. det-v2 has a net for fold 0 only, so this reads fold 0 with the
settings idea 136 chose on every fold of det-v1's heat (w 0.5; s 3 mm was fold 0's own choice) and no choosing at all:

  z = (1 - w) x standardised logit(base p) + w x standardised heat feature, score = sigmoid(z), then the soft rule
  p x (1 - exp(-d^2 / s^2)) with d the distance to the nearest higher-scored place of the scan (list_soft.soft).

The base logit is standardised on folds 1 to 4's places (as idea 136 does); the heat feature, which has no other fold
here, on fold 0's own places (no label is read). Only fold 0's places are written; froc_compare then scores them.

    python modalities/ct/eval/list_fold0.py run --base A.csv --heat H.csv --out B.csv [--w 0.5] [--s 3] [--column p2]
        [--feature heat_max3] [--fold 0]
    python modalities/ct/eval/list_fold0.py selftest
Processor only: reads the base list (all folds) and the heat file, writes B (fold 0's rows of A, the score replaced)."""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(os.path.dirname(os.path.dirname(HERE)))]
import list_blend as B  # noqa: E402
import list_soft as S  # noqa: E402

XYZ = B.XYZ


def read_fold(base, heat, w, s, column="p2", feature="heat_max3", fold=0):
    """The fold's places of `base` with the score replaced by the blend of base and heat, then the soft rule."""
    other = (base.fold != fold).to_numpy()
    c = base[base.fold == fold].reset_index(drop=True)
    h = heat[heat.fold == fold].reset_index(drop=True)
    _, feat = B.join(c, h, feature)
    base_z = B.standardise(B.logit(base[column].to_numpy(float)), other)[~other]
    feat_z = B.standardise(feat, np.ones(len(feat), bool))
    blend = B.sigmoid((1.0 - w) * base_z + w * feat_z)
    out = c.copy()
    out[column] = blend
    d = S.all_nearest(out, column)
    out[column] = S.soft(blend, d, s)
    return out


def run(a):
    base = pd.read_csv(a.base, dtype={"seriesuid": str})
    heat = pd.read_csv(a.heat, dtype={"seriesuid": str})
    out = read_fold(base, heat, a.w, a.s, a.column, a.feature, a.fold)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out.to_csv(a.out, index=False)
    print("wrote %s: fold %d, %d places in %d scans, w %.2f, s %.1f mm" % (
        a.out, a.fold, len(out), out.seriesuid.nunique(), a.w, a.s))


def selftest():
    rng = np.random.default_rng(1)
    n = 60
    base = pd.DataFrame({"seriesuid": np.repeat(["S0", "S1", "S2"], n // 3), "coordX": rng.uniform(0, 300, n),
                         "coordY": rng.uniform(0, 300, n), "coordZ": rng.uniform(0, 300, n),
                         "p2": rng.uniform(0.01, 0.99, n), "fold": np.repeat([0, 1, 1], n // 3)})
    heat = base[XYZ + ["seriesuid", "fold"]].copy()
    heat["heat_at"] = rng.normal(size=n)
    heat["heat_max3"] = rng.normal(size=n)
    out = read_fold(base, heat, 0.5, 3.0)
    assert len(out) == n // 3 and (out.fold == 0).all() and set(out.seriesuid) == {"S0"}
    assert ((out.p2 >= 0) & (out.p2 <= 1)).all()
    out0 = read_fold(base, heat, 0.0, 0.0)          # w 0 and s 0: the base's own ranking on fold 0
    assert np.array_equal(np.argsort(out0.p2.to_numpy(), kind="stable"),
                          np.argsort(base[base.fold == 0].p2.to_numpy(), kind="stable"))
    print("selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--base", required=True)
    r.add_argument("--heat", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--w", type=float, default=0.5)
    r.add_argument("--s", type=float, default=3.0)
    r.add_argument("--column", default="p2")
    r.add_argument("--feature", default="heat_max3")
    r.add_argument("--fold", type=int, default=0)
    sp.add_parser("selftest")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else selftest()
