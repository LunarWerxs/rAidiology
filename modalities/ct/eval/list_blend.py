"""Idea 136: det-v1's heat as a second reader of LUNA16's own list (docs/efficiency, bar written 2026-10-09 16:57 at
5dd813b, before any code). Each place of the base list (stage 2's score, out of fold) is blended with the detector's
heat at the same place: z = (1 - w) x logit(p) + w x feature, each term standardised by its mean and spread over the
other four folds' places. w is chosen for each fold from GRID_W by the CPM of the other four folds' scans (the largest;
a tie goes to the smaller w) and applied to that fold, so the result is out of fold. Score = sigmoid(z), float64.
    python modalities/ct/eval/list_blend.py run --base A.csv --heat H.csv --out B.csv [--column p2] [--feature heat_max3]
    python modalities/ct/eval/list_blend.py selftest
Processor only; reads the base list and the heat file, writes B (A's columns, the score column replaced)."""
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
import list_soft as S  # noqa: E402

XYZ = N.XYZ
GRID_W = tuple(round(0.1 * i, 1) for i in range(11))


def logit(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p) - np.log1p(-p)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -700.0, 700.0)))


def standardise(x, other):
    """x by its mean and standard deviation over the places where `other` is true."""
    sd = x[other].std()
    return (x - x[other].mean()) / (sd if sd > 0 else 1.0)


def _keyed(df):
    """seriesuid and the three coordinates in units of 0.01 mm, so a place matches by its rounded position."""
    k = pd.DataFrame({"seriesuid": df.seriesuid.astype(str).to_numpy()})
    for col in XYZ:
        k[col] = np.round(df[col].to_numpy(float) * 100).astype(np.int64)
    return k


def join(a, h, feature):
    """A's rows with the heat at each place, in A's order. H's exact duplicate keys are dropped first. Stops (exit 1)
    if an A row finds no heat or a scan's fold differs between A and H."""
    keys = ["seriesuid"] + XYZ
    cols = list(dict.fromkeys(["heat_at", feature]))
    kh = _keyed(h)
    for col in cols:
        kh[col] = h[col].to_numpy(float)
    n_dup = int(kh.duplicated(subset=keys).sum())
    kh = kh.drop_duplicates(subset=keys, keep="first")
    print("H rows %d, exact duplicate keys dropped %d" % (len(h), n_dup))
    m = _keyed(a).assign(_row=np.arange(len(a))).merge(kh, how="left", on=keys).sort_values("_row")
    miss = m[cols].isna().any(axis=1).to_numpy()
    if miss.any():
        print("%d of %d base rows have no heat, e.g.:" % (int(miss.sum()), len(a)))
        print(a[miss][keys].head(5).to_string())
        sys.exit(1)
    fa = a.groupby("seriesuid").fold.first()
    fh = h.groupby("seriesuid").fold.first()
    common = fa.index.intersection(fh.index)
    bad = common[fa[common].to_numpy() != fh[common].to_numpy()]
    if len(bad):
        print("%d scans carry a different fold in base and heat, e.g.:" % len(bad))
        print(pd.DataFrame({"base": fa[bad], "heat": fh[bad]}).head(5).to_string())
        sys.exit(1)
    print("rows in base %d, all joined to a heat" % len(a))
    return m["heat_at"].to_numpy(float), m[feature].to_numpy(float)


def blend_folds(c, base, feat, ann, exc, uids, folds, heat_std="other"):
    """For each fold k: w chosen by the CPM of the other four folds' scans, the blend for k's places standardised on
    the other four folds. heat_std="fold" (idea 185) standardises the heat within each fold by that fold's own places
    instead, so each fold net's heat scale is removed before the blend; the base logit is still standardised on the
    other four folds. Returns the score per place and {k: (w, CPM at w, CPM at each w)}."""
    scan_fold = c.groupby("seriesuid").fold.first().to_dict()
    L = logit(base)
    fold = c.fold.to_numpy()
    score = np.empty(len(c))
    chosen = {}
    if heat_std == "fold":
        Fwithin = np.empty(len(c))
        for j in folds:
            Fwithin[fold == j] = standardise(feat, fold == j)[fold == j]
    for k in folds:
        other = fold != k
        Ls = standardise(L, other)
        Fs = Fwithin if heat_std == "fold" else standardise(feat, other)
        scores = [sigmoid((1.0 - w) * Ls + w * Fs) for w in GRID_W]
        cp = S.fold_cpms(c, scores, ann, exc, uids, scan_fold, folds)[k]
        best = max(range(len(GRID_W)), key=lambda j: (round(cp[j], 12), -j))
        rows = ~other
        score[rows] = scores[best][rows]
        chosen[k] = (GRID_W[best], cp[best], cp)
    return score, chosen


def run(a):
    t0 = time.time()
    c = pd.read_csv(a.base, dtype={"seriesuid": str})
    h = pd.read_csv(a.heat, dtype={"seriesuid": str})
    if "fold" not in c or "fold" not in h:
        sys.exit("the base and the heat must both carry a fold column")
    ann, exc, uids = froc.load_reference()
    per = c.groupby("seriesuid").fold.nunique()
    if (per != 1).any():
        sys.exit("%d base scans carry more than one fold" % int((per != 1).sum()))
    scan_fold = c.groupby("seriesuid").fold.first().to_dict()
    folds = sorted(c.fold.unique())
    heat_at, feat = join(c, h, a.feature)
    p = c[a.column].to_numpy(float)
    print("%d places in %d scans, folds %s; grid w %s (%.0f s)"
          % (len(c), c.seriesuid.nunique(), folds, list(GRID_W), time.time() - t0))
    score, chosen = blend_folds(c, p, feat, ann, exc, uids, folds, heat_std=a.heat_std)
    print("heat standardised %s" % ("within each fold (idea 185)" if a.heat_std == "fold" else "on the other four folds"))
    for k in folds:
        w, cpb, cp = chosen[k]
        print("fold %s: w %.1f chosen on the other folds (their CPM %.4f; CPM at each w %s)"
              % (k, w, cpb, " ".join("%.4f" % v for v in cp)))
    rep = S.fold_cpms(c, [p, sigmoid(feat), sigmoid(heat_at), score], ann, exc, uids, scan_fold, folds)[None]
    print("CPM on all scans (reported, never used to choose): base %.4f, sigmoid(%s) %.4f, sigmoid(heat_at) %.4f, "
          "blend %.4f" % (rep[0], a.feature, rep[1], rep[2], rep[3]))
    out = c.copy()
    out[a.column] = score
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out.to_csv(a.out, index=False)
    print("wrote %s (%d places, %.0f s)" % (a.out, len(out), time.time() - t0))


def selftest():
    rng = np.random.default_rng(0)
    ann = pd.DataFrame([dict(seriesuid="S%d" % i, coordX=10.0 * i, coordY=0.0, coordZ=0.0, diameter_mm=10.0)
                        for i in range(10)])
    exc = pd.DataFrame([dict(seriesuid="S0", coordX=1000.0, coordY=1000.0, coordZ=1000.0, diameter_mm=5.0)])
    uids = ["S%d" % i for i in range(10)]
    folds = [0, 1, 2, 3, 4]
    offs = np.array([[0, 0, 0], [30, 0, 0], [0, 40, 0], [0, 0, 50], [60, 60, 0]], float)
    pts = np.concatenate([np.array([10.0 * i, 0.0, 0.0]) + offs for i in range(10)])
    c = pd.DataFrame(pts, columns=XYZ)
    c.insert(0, "seriesuid", np.repeat(["S%d" % i for i in range(10)], 5))
    c["fold"] = np.repeat(np.arange(10) // 2, 5)
    scan_fold = c.groupby("seriesuid").fold.first().to_dict()
    perfect = np.tile([0.99, 0.2, 0.15, 0.1, 0.05], 10)
    fold = c.fold.to_numpy()

    # (a) the base is perfect and the heat is pure noise: w 0 on every fold, and the ranking within each fold is kept
    score, chosen = blend_folds(c, perfect, rng.normal(size=len(c)), ann, exc, uids, folds)
    assert all(chosen[k][0] == 0.0 for k in folds), {k: chosen[k][0] for k in folds}
    for k in folds:
        rows = fold == k
        assert np.array_equal(np.argsort(score[rows], kind="stable"), np.argsort(perfect[rows], kind="stable")), k
    print("selftest (a) ok: pure-noise heat, w 0 on all five folds, ranking within each fold kept")

    # (b) the heat is a perfect score and the base is random: w above 0 on every fold, CPM at least the base's
    base = rng.uniform(0.01, 0.99, len(c))
    feat = logit(perfect)
    score_b, chosen_b = blend_folds(c, base, feat, ann, exc, uids, folds)
    for k in folds:
        w, cpb, cp = chosen_b[k]
        assert w > 0.0 and cpb >= cp[0] - 1e-12, (k, w, cpb, cp[0])
    rep = S.fold_cpms(c, [base, score_b], ann, exc, uids, scan_fold, folds)[None]
    assert rep[1] >= rep[0] - 1e-12, rep
    print("selftest (b) ok: perfect heat, w %s on the five folds, all-scan CPM %.4f against the base's %.4f"
          % ([chosen_b[k][0] for k in folds], rep[1], rep[0]))

    # (c) the join: duplicates dropped and 0.01 mm rounding; a missing heat and a fold mismatch stop the run
    a_df = c.assign(p2=base)[["seriesuid"] + XYZ + ["p2", "fold"]]
    h_df = c[["seriesuid"] + XYZ + ["fold"]].copy()
    h_df.insert(0, "row", np.arange(len(c)))
    h_df["heat_at"] = rng.normal(size=len(c))
    h_df["heat_max3"] = feat
    h_dup = pd.concat([h_df, h_df.iloc[:3]], ignore_index=True)
    h_dup[XYZ] = h_dup[XYZ] + 0.001
    _, got = join(a_df, h_dup, "heat_max3")
    assert np.allclose(got, feat), "the joined heat differs"
    for name, h_bad in [("missing heat", h_df.drop(index=[3])),
                        ("fold mismatch", h_df.assign(fold=np.where(h_df.seriesuid == "S4", 0, h_df.fold)))]:
        try:
            join(a_df, h_bad, "heat_max3")
        except SystemExit as e:
            assert e.code == 1, e.code
        else:
            raise AssertionError("%s did not stop the run" % name)
    print("selftest (c) ok: duplicate keys dropped and 0.001 mm offsets joined; missing heat and fold mismatch exit 1")

    # (d) idea 185: within-fold standardisation makes the blend blind to a fold's own heat offset and scale (a net
    # whose heat runs high or low), which the other-folds standardisation is not
    base_d = rng.uniform(0.01, 0.99, len(c))
    feat_d = rng.normal(size=len(c))
    shifted = np.where(fold == 0, 3.0 * feat_d + 100.0, feat_d)
    s_fold, _ = blend_folds(c, base_d, feat_d, ann, exc, uids, folds, heat_std="fold")
    s_fold2, _ = blend_folds(c, base_d, shifted, ann, exc, uids, folds, heat_std="fold")
    assert np.allclose(s_fold, s_fold2, atol=1e-9), np.abs(s_fold - s_fold2).max()
    s_oth, _ = blend_folds(c, base_d, feat_d, ann, exc, uids, folds)
    s_oth2, _ = blend_folds(c, base_d, shifted, ann, exc, uids, folds)
    assert not np.allclose(s_oth, s_oth2), "the other-folds standardisation should move with the shift"
    print("selftest (d) ok: within-fold heat standardisation unchanged by a fold's offset and scale")
    print("selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--base", required=True)
    r.add_argument("--heat", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--column", default="p2")
    r.add_argument("--feature", default="heat_max3")
    r.add_argument("--heat-std", dest="heat_std", choices=["other", "fold"], default="other",
                   help="other: idea 136's standardisation on the other four folds; fold: within each fold (idea 185)")
    sp.add_parser("selftest")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else selftest()
