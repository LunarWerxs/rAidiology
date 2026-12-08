"""Worst-site numbers for the X-ray fracture detector, from out-of-fold development rows only.

The reader is the detector's standing pair, v140 and v141 read together: each picture's score is
the mean of the two versions' out-of-fold development scores, exactly as the X-ray lines in
docs/VS_DOCTORS.md in the CrAInium read the pair (work/eval/xray/look2/second_look.md: "each image's score is the
mean of the versions' five-net means").

Source files this module reads, and nothing else:
  * work/eval/xray/detector-v140/model/oof_dev.csv and detector-v141/model/oof_dev.csv - the two
    versions' out-of-fold development scores (columns dataset, image, patient, fold, truth, score;
    fold k is scored by nets trained on the other four development folds, as
    modalities/xray/eval/compare.py documents). Test rows are never read: these files hold
    development pictures only, and modalities/xray/eval/split.json is read only to check that no
    test unit appears in them (the check fails loudly if one does).
  * modalities/xray/eval/datasets.py (imported, not copied) - the standing way the two collections'
    own index files are read and the subgroups derived from them: FracAtlas' own dataset.csv
    (D:/NEWProjects/active/rAidiology/Datasets/public/fracatlas/FracAtlas/dataset.csv) gives each
    picture a body part (the first of its hip/shoulder/leg/hand flags) and a view (the first of its
    frontal/lateral/oblique flags); GRAZPEDWRI-DX' own dataset.csv
    (D:/NEWProjects/active/rAidiology/Datasets/public/grazpedwri-dx/dataset.csv) gives each
    picture an age band (0-5, 6-10, 11-14, 15-19, the bands datasets.py uses), a sex (its gender
    column) and a view (its projection column, coded 1 frontal, 2 lateral, 3 oblique in the
    dataset's own data definition).
  * modalities/xray/eval/split.json - only for the no-test guard above.

How a site is defined: a site is a subgroup of one line's out-of-fold development pictures (or, on
the per-child line, of children), cut by the collection's own metadata as datasets.py derives it.
The lines, each read the way its docs/VS_DOCTORS.md in the CrAInium line reads it:
  * "Adults, mixed bones: overall skill (AUROC)" - AUROC over every in-scope FracAtlas development
    picture; the unit is the picture (FracAtlas publishes no patient id, so the scorecard says the
    picture is the unit). Sites: the whole collection, then each body part and each view.
  * "Adults, mixed bones: breaks caught when raising as few false alarms as an ER doctor" - the
    share of fractured pictures scored above the cut that clears 87.5 of 100 healthy pictures
    (Lindsey's ER clinicians' false-alarm rate, the same operating point
    work/audit/xray-fracture-spine/oof_ops.py re-derives; the cut is re-found inside each site).
    Sites: the whole collection, then each body part and each view.
  * "Kids' wrists: overall skill (AUROC)" - AUROC over GRAZPEDWRI-DX development pictures with a
    certain diagnosis (diagnosis_uncertain is not 1), resampling patients (the scorecard's unit).
    Sites: the whole collection, then each view, age band and sex.
  * "Kids' wrists, per child: breaks caught when clearing as many healthy children as a CNN (89 of
    100)" - children with no cast, no metal and a certain diagnosis; a child's score is the highest
    of their pictures' scores, and the number is the share of fractured children above the cut that
    clears 89 of 100 healthy children (work/audit/xray-fracture-spine/perchild_and_fa_boxes.py is
    this read). Sites: all children together, then each age band and sex (a child judged on all
    their pictures), and each view (a child judged on that view's pictures alone; children with no
    picture of that view are not in it).

Every interval is a 95% percentile bootstrap over the units the line is scored on (pictures for the
FracAtlas lines, patients for the kids' wrist lines), 1000 resamples, seed 0, with the operating
point's cut re-chosen inside every resample. A subgroup with fewer than 30 units is reported with
"small": true and its site name suffixed " (small)". Training rows, the GPU and every test row are
never touched.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(ROOT, "modalities", "xray", "eval"), ROOT]
import datasets as xr_datasets  # noqa: E402  the standing index/subgroup derivation

WORK = os.path.join(ROOT, "work", "eval", "xray")
PAIR = ("detector-v140", "detector-v141")
READER = ("X-ray fracture detector v140+v141 read together (each picture's score the mean of "
          "the two versions' out-of-fold development scores)")
BOOT, SEED, SMALL = 1000, 0, 30
PROJECTION = {"1": "frontal", "2": "lateral", "3": "oblique"}   # GRAZPEDWRI-DX' own coding

L_AUROC = "Adults, mixed bones: overall skill (AUROC)"
L_ER = "Adults, mixed bones: breaks caught when raising as few false alarms as an ER doctor"
L_KIDS = "Kids' wrists: overall skill (AUROC)"
L_CHILD = ("Kids' wrists, per child: breaks caught when clearing as many healthy children as "
           "a CNN (89 of 100)")


def source():
    return ("; ".join(os.path.join(WORK, r, "model", "oof_dev.csv") for r in PAIR)
            + " (out-of-fold development folds, pair score = mean); subgroups from the collections' "
            "own index files via modalities/xray/eval/datasets.py")


def pair_scores():
    """The pair's out-of-fold development scores, one row per in-scope picture."""
    dfs = [pd.read_csv(os.path.join(WORK, r, "model", "oof_dev.csv"),
                       dtype={"image": str, "patient": str}) for r in PAIR]
    df = dfs[0].merge(dfs[1], on=["dataset", "image"], suffixes=("_v140", "_v141"))
    if len(df) != len(dfs[0]) or len(df) != len(dfs[1]):
        raise SystemExit("the two versions' oof_dev.csv do not cover the same pictures")
    for c in ("patient", "fold", "truth"):
        if not (df[c + "_v140"].astype(str) == df[c + "_v141"].astype(str)).all():
            raise SystemExit("the two versions' oof_dev.csv disagree on %s" % c)
        df[c] = df[c + "_v140"]
    df["score"] = (df.score_v140 + df.score_v141) / 2.0
    # the no-test guard: every unit in these files must be a development unit of split.json
    split = json.load(open(os.path.join(ROOT, "modalities", "xray", "eval", "split.json"),
                           encoding="utf-8"))["datasets"]
    for d, g in df.groupby("dataset"):
        a = split[d]["assignment"]
        units = g.patient.astype(str)
        if units.map(lambda u: a.get(u) == "test").sum() or units.map(lambda u: u not in a).sum():
            raise SystemExit("%s: oof_dev.csv holds test or unknown units" % d)
    return df[["dataset", "image", "patient", "fold", "truth", "score"]]


def _auroc_fn(t, s):
    def fn(w):
        if w[t == 1].sum() <= 0 or w[t == 0].sum() <= 0:
            return np.nan
        return roc_auc_score(t, s, sample_weight=w)
    return fn


def _catch_fn(t, s, clear):
    """Share of fractured units scored above the cut that clears `clear` of the healthy ones.

    np.quantile's linear interpolation on the healthy scores, strict `>` above the cut: the same
    operating point work/audit/xray-fracture-spine/oof_ops.py and perchild_and_fa_boxes.py use."""
    neg_idx = np.where(t == 0)[0]
    order = np.argsort(s[neg_idx], kind="mergesort")
    neg_sorted, neg_w = s[neg_idx][order], neg_idx[order]
    pos_idx = np.where(t == 1)[0]
    pos_sorted, pos_w = np.sort(s[pos_idx]), pos_idx[np.argsort(s[pos_idx], kind="mergesort")]

    def fn(w):
        wn = w[neg_w]
        n = wn.sum()
        wp = w[pos_w].sum()
        if n <= 0 or wp <= 0:
            return np.nan
        p = clear * (n - 1)
        lo = int(np.floor(p))
        frac = p - lo
        cw = np.cumsum(wn)
        cut = neg_sorted[np.searchsorted(cw, lo + 1, side="left")]
        if frac > 0 and lo + 2 <= n:
            v_hi = neg_sorted[np.searchsorted(cw, lo + 2, side="left")]
            cut = cut + frac * (v_hi - cut)
        return float(w[pos_w][pos_sorted > cut].sum() / wp)
    return fn


def boot(fn, t, s, units):
    """Value and its 95% percentile interval: 1000 resamples of the unit list, seed 0."""
    uids, ucode = np.unique(units, return_inverse=True)
    value = fn(np.ones(len(t)))
    rng = np.random.default_rng(SEED)
    vals = np.empty(BOOT)
    for i in range(BOOT):
        m = np.bincount(rng.integers(0, len(uids), len(uids)), minlength=len(uids))
        vals[i] = fn(m[ucode].astype(np.float64))
    vals = vals[np.isfinite(vals)]
    if not len(vals):
        return value, np.nan, np.nan
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(value), float(lo), float(hi)


def _metric_fn(line, metric, t, s):
    if metric == "auroc":
        return _auroc_fn(t, s)
    return _catch_fn(t, s, 0.875 if line == L_ER else 0.89)


def _row(line, metric, site, site_key, arrays, overall, overall_n, src):
    t, s, u = arrays
    value, lo, hi = boot(_metric_fn(line, metric, t, s), t, s, u)
    n = int(len(np.unique(u)))
    small = n < SMALL
    return {"reader": READER, "line": line, "metric": metric, "higher_is_better": True,
            "overall": overall, "overall_n": overall_n,
            "site": site + (" (small)" if small else ""), "site_key": site_key,
            "n": n, "rows": int(len(t)),
            "value": round(value, 4), "lo": round(lo, 4), "hi": round(hi, 4),
            "small": bool(small), "source": src}


def _line_rows(line, metric, base, sites, src):
    """base: (t, s, units) over the whole line; sites: [(site, key, (t, s, units))]."""
    t, s, u = base
    all_row = _row(line, metric, "all", "all", base, None, None, src)
    overall, overall_n = all_row["value"], all_row["n"]
    all_row["overall"], all_row["overall_n"] = overall, overall_n
    out = [all_row]
    ds = "fracatlas" if line in (L_AUROC, L_ER) else "grazpedwri"
    out.append(_row(line, metric, "dataset %s" % ds, "dataset:%s" % ds, base,
                    overall, overall_n, src))
    for site, key, arrays in sites:
        if len(np.unique(arrays[0])) < 2:
            continue                                   # a subgroup with one truth only
        out.append(_row(line, metric, site, key, arrays, overall, overall_n, src))
    return out


def _sites_from_masks(masks, base, prefix):
    t, s, u = base
    return [(site, "%s:%s" % (prefix, key), (t[m], s[m], u[m])) for site, key, m in masks]


def rows():
    oof = pair_scores()
    fa = xr_datasets.index("fracatlas")
    gz = xr_datasets.index("grazpedwri")
    src = source()

    f = oof[oof.dataset == "fracatlas"].merge(fa[["image", "body_part", "view"]],
                                              on="image", how="left", validate="one_to_one")
    if f.body_part.isna().any():
        raise SystemExit("FracAtlas pictures missing from its own index")
    g = (oof[oof.dataset == "grazpedwri"]
         .merge(gz[["image", "age_band", "sex", "cast", "metal", "diagnosis_uncertain", "projection"]],
                on="image", how="left", validate="one_to_one"))
    if g.age_band.isna().any():
        raise SystemExit("GRAZPEDWRI-DX pictures missing from its own index")
    g["view"] = g.projection.astype(str).map(PROJECTION)

    out = []
    fa_base = (f.truth.to_numpy(), f.score.to_numpy(), f.image.to_numpy())
    fa_masks = ([("body part %s" % p, "body_part:%s" % p, (f.body_part == p).to_numpy())
                 for p in ("hand", "leg", "hip", "shoulder")]
                + [("view %s" % v, "view:%s" % v, (f.view == v).to_numpy())
                   for v in ("frontal", "lateral", "oblique")])
    for line, metric in ((L_AUROC, "auroc"), (L_ER, "caught at clearing 87.5 of 100 healthy")):
        out += _line_rows(line, metric, fa_base, _sites_from_masks(fa_masks, fa_base,
                                                                   "fracatlas"), src)

    certain = g[g.diagnosis_uncertain != "1"]
    gz_base = (certain.truth.to_numpy(), certain.score.to_numpy(),
               certain.patient.astype(str).to_numpy())
    gz_masks = ([("view %s" % v, "view:%s" % v, (certain.view == v).to_numpy())
                 for v in ("frontal", "lateral", "oblique")]
                + [("age band %s" % b, "age_band:%s" % b, (certain.age_band == b).to_numpy())
                   for b in ("0-5", "6-10", "11-14", "15-19")]
                + [("sex %s" % sx, "sex:%s" % sx, (certain.sex == sx).to_numpy())
                   for sx in sorted(certain.sex.unique())])
    out += _line_rows(L_KIDS, "auroc", gz_base, _sites_from_masks(gz_masks, gz_base,
                                                                  "grazpedwri"), src)

    clean = g[(g.cast != "1") & (g.metal != "1") & (g.diagnosis_uncertain != "1")]
    ch = (clean.groupby("patient")
          .agg(t=("truth", "max"), s=("score", "max"), band=("age_band", "first"),
               sex=("sex", "first")).reset_index())
    child_base = (ch.t.to_numpy(), ch.s.to_numpy(), ch.patient.astype(str).to_numpy())
    child_sites = [("age band %s" % b, "age_band:%s" % b,
                    (ch.t[ch.band == b].to_numpy(), ch.s[ch.band == b].to_numpy(),
                     ch.patient[ch.band == b].astype(str).to_numpy()))
                   for b in ("0-5", "6-10", "11-14", "15-19")]
    child_sites += [("sex %s" % sx, "sex:%s" % sx,
                     (ch.t[ch.sex == sx].to_numpy(), ch.s[ch.sex == sx].to_numpy(),
                      ch.patient[ch.sex == sx].astype(str).to_numpy()))
                    for sx in sorted(ch.sex.unique())]
    for v in ("frontal", "lateral", "oblique"):
        cv = clean[clean.view == v]
        if not len(cv):
            continue
        one = cv.groupby("patient").agg(t=("truth", "max"), s=("score", "max")).reset_index()
        child_sites.append(("view %s (judged on that view's pictures alone)" % v, "view:%s" % v,
                            (one.t.to_numpy(), one.s.to_numpy(),
                             one.patient.astype(str).to_numpy())))
    out += _line_rows(L_CHILD, "caught at clearing 89 of 100 healthy children",
                      child_base, child_sites, src)
    return out


def _main():
    rs = rows()
    last = None
    for r in rs:
        if r["line"] != last:
            print("\n%s  [%s]" % (r["line"], r["metric"]))
            last = r["line"]
        print("  %-58s n=%5d rows=%5d  %.4f  (95%% CI %.4f to %.4f)  overall %.4f"
              % (r["site"], r["n"], r["rows"], r["value"], r["lo"], r["hi"], r["overall"]))
    print("\n%d rows; reader: %s" % (len(rs), READER))


if __name__ == "__main__":
    _main()