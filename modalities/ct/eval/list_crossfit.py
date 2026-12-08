"""Idea 186: the row's heat blend with a deployable standardisation.

The row's fixed recipe (list_fold0.read_fold) standardises the heat over the fold's own places, so a single scan at
deployment could not be standardised the same way. Here each fold's scans are split into two halves by patient
(seriesuid: one scan per LUNA16 patient, the CSVs carry no patient id). Half A's heat is standardised with half B's
mean and standard deviation, and half B's with half A's, so no scan's heat sets its own scale. The base logit is
standardised on the other four folds, as before. Then the same blend (w) and soft rule (s) as list_fold0.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import list_blend as B  # noqa: E402
import list_soft as S  # noqa: E402

XYZ = B.XYZ


def crossfit_heat(feat, fold, seriesuid):
    """Per place, the heat standardised within its fold by the other half's mean and sd. Scans are sorted by seriesuid
    inside each fold and alternated between the halves (A: even, B: odd)."""
    z = np.empty(len(feat))
    for k in np.unique(fold):
        idx = np.flatnonzero(fold == k)
        uids = np.unique(seriesuid[idx])
        half = {u: i % 2 for i, u in enumerate(uids)}
        side = np.array([half[u] for u in seriesuid[idx]])
        for s in (0, 1):
            mine, other = idx[side == s], idx[side != s]
            sd = feat[other].std()
            z[mine] = (feat[mine] - feat[other].mean()) / (sd if sd > 0 else 1.0)
    return z


def read_crossfit(base, heat, w, s, column="p2", feature="heat_max3"):
    """The 888 places (all folds) with the score replaced by the blend of base and cross-fitted heat, then the soft rule
    applied within each fold's scans."""
    _, feat = B.join(base, heat, feature)
    fold = base.fold.to_numpy()
    uid = base.seriesuid.astype(str).to_numpy()
    hz = crossfit_heat(feat, fold, uid)
    L = B.logit(base[column].to_numpy(float))
    parts = []
    for k in np.unique(fold):
        other = fold != k
        Ls = B.standardise(L, other)
        blend = B.sigmoid((1.0 - w) * Ls + w * hz)
        c = base[fold == k].reset_index(drop=True)
        c[column] = blend[fold == k]
        d = S.all_nearest(c, column)
        c[column] = S.soft(c[column].to_numpy(float), d, s)
        parts.append(c)
    return pd.concat(parts, ignore_index=True)


def run(a):
    base = pd.read_csv(a.base, dtype={"seriesuid": str})
    heat = pd.read_csv(a.heat, dtype={"seriesuid": str})
    out = read_crossfit(base, heat, a.w, a.s, a.column, a.feature)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out.to_csv(a.out, index=False)
    print("wrote %s: %d places in %d scans, folds %s, w %.2f, s %.1f mm" % (
        a.out, len(out), out.seriesuid.nunique(), sorted(out.fold.unique()), a.w, a.s))


def selftest():
    rng = np.random.default_rng(2)
    n = 60
    uids = np.repeat(["S%d" % i for i in range(6)], n // 6)
    fold = np.where(np.isin(uids, ["S0", "S1", "S2"]), 0, 1)
    base = pd.DataFrame({"seriesuid": uids, "coordX": rng.uniform(0, 300, n), "coordY": rng.uniform(0, 300, n),
                         "coordZ": rng.uniform(0, 300, n), "p2": rng.uniform(0.01, 0.99, n), "fold": fold})
    heat = base[XYZ + ["seriesuid", "fold"]].copy()
    heat["heat_at"] = rng.normal(size=n)
    heat["heat_max3"] = rng.normal(size=n) * 3.0 + 5.0
    # idea 189 property: each half is standardised with the OTHER half's mean and sd, not its own fold's.
    feat = heat["heat_max3"].to_numpy(float)
    z = crossfit_heat(feat, fold, uids)
    m0 = (fold == 0) & np.isin(uids, ["S0", "S2"])      # S0, S2 (halves by sorted order: S0 even, S1 odd, S2 even)
    other0 = (fold == 0) & ~np.isin(uids, ["S0", "S2"])  # S1
    expect = (feat[m0] - feat[other0].mean()) / feat[other0].std()
    assert np.allclose(z[m0], expect)
    assert not np.allclose(z[m0], (feat[m0] - feat[fold == 0].mean()) / feat[fold == 0].std())
    out = read_crossfit(base, heat, 0.5, 3.0)
    assert len(out) == n and set(out.fold) == {0, 1}
    assert ((out.p2 >= 0) & (out.p2 <= 1)).all()
    # a global affine change of the heat (shift and positive scale) leaves the output unchanged
    out2 = read_crossfit(base, heat.assign(heat_max3=heat.heat_max3 * 7.0 - 3.0), 0.5, 3.0)
    assert np.allclose(out.p2.to_numpy(), out2.p2.to_numpy())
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
    sp.add_parser("selftest")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else selftest()
