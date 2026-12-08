"""Worst-site table for the two mammography readers, from out-of-fold development rows on disk.

Every number comes from out-of-fold DEVELOPMENT rows that already exist; nothing is trained, no
GPU is touched, and every test row is left alone: CBIS-DDSM's official test rows sit in
work/eval/mammo/cbis/index.csv with split 'test', and this module refuses if any of them reaches
a scored row (CBIS's oof.csv files hold training-fold rows only, folds 0-4; the training patients
that also appear in a test CSV are fold 'excluded' in the index and are never scored - 83 rows). CMMD has no test split: the
line is scored out of fold, five folds by patient, over the whole collection.

Source files read (each is named in every row's `source` too):

- work/eval/mammo/mammo-v{29,30,34,35,38}/oof.csv: the CMMD reader's five versions'
  out-of-fold development logits. The standing read of the VS_DOCTORS CMMD line (idea 128,
  2026-10-10 08:40) is the five read together, v38 in v33's place, so v33's logits are not part
  of it: each picture's score is the mean of the five versions' sigmoid(logit)
  (modalities/mammo/eval/mammo.py's read()/read_scores rule). The read is checked against the
  saved standing record work/eval/mammo/read-29-30-38-34-35.json (per picture 0.7925, per breast
  0.8147 - what the line quotes as 0.793) and every version's own AUROC against the same record.
- work/eval/mammo/cmmd_index.csv: the picture list (path, patient, side, view, label, fold)
  modalities/mammo/eval/mammo.py's gate wrote; view (CC, MLO) and fold come from here, and every
  oof row must be one of these pictures.
- ../Datasets/public/cmmd/files/CMMD_clinicaldata_revision.xlsx: CMMD's own clinical table, one
  row per breast (read with modalities/mammo/eval/mammo.py's read_xlsx, the standing way): its
  Age gives each breast an age band, its abnormality column gives the breast's abnormality type
  (mass, calcification, both), and the patient id's prefix gives CMMD's own two cohorts (D1, D2).
- work/eval/mammo/cbis/v{5,15}/oof.csv: the CBIS-DDSM mass reader's two seeds' out-of-fold
  development probabilities (v5 and v15, the chest-trunk recipe of idea 42, kept 2026-10-06
  07:18), read together the way the VS_DOCTORS line reads them: each lesion-view row's score is
  the mean of the two versions' probabilities, out of fold 0.828 against each seed's 0.808 and
  0.817 (checked against each version's dev.json). The official test (split 'test', 378 masses)
  is never read.
- work/eval/mammo/cbis/index.csv: CBIS's own index (row, split, type, patient, side, view, fold,
  usable) as modalities/mammo/eval/cbis.py wrote it: the view (CC, MLO) comes from here, and it
  carries the no-test guard (every scored row is split 'train', fold 0-4, usable).
- ../Datasets/public/cbis-ddsm/files/mass_case_description_train_set.csv: TCIA's own case table,
  one row per lesion and view in the same order as the index's training rows (checked patient by
  patient): its 'mass shape' column gives each lesion's type, read as the shape's first word
  (IRREGULAR, OVAL, LOBULATED, ROUND, ARCHITECTURAL_DISTORTION, LYMPH_NODE,
  ASYMMETRIC_BREAST_TISSUE, FOCAL_ASYMMETRIC_DENSITY; a value like
  IRREGULAR-ARCHITECTURAL_DISTORTION counts as IRREGULAR).

CBIS-DDSM records no scanner: the case tables carry no scanner column and the full mammogram
DICOMs on disk are unmaterialised placeholders (0 bytes), so there is no scanner site to cut -
nothing else in the collection's own metadata names one.

How a site is defined: a site is a subgroup of one line's out-of-fold development units, cut by
the collection's own metadata. The lines, each read the way its docs/VS_DOCTORS.md in the CrAInium line reads it:

- "CMMD: cancer or benign, per picture, biopsy-proven (overall skill, AUROC)": AUROC over every
  CMMD development picture (3,744). Sites: all pictures together, then each cohort (D1, D2), each
  view (CC, MLO), each abnormality type of the pictured breast (mass, calcification, both) and
  each age band of the pictured breast (under 40, 40-49, 50-59, 60-69, 70+).
- "CMMD: cancer or benign, per breast, biopsy-proven (overall skill, AUROC)": a breast's score is
  the mean of its pictures' read scores (mammo.py's read() rule; 1,872 breasts). Sites: all
  breasts, then each cohort, each abnormality type, each age band (breast attributes), and each
  view - a view site holds breasts scored on that view's picture alone.
- "CBIS-DDSM: mass benign or malignant, per lesion and view, biopsy-proven (overall skill,
  AUROC)": AUROC over every training lesion-view row the reader scored out of fold (1,291).
  Sites: all rows, then each view (CC, MLO) and each lesion type.

Intervals: 95%, 1,000 bootstrap resamples at seed 0 over the unit each line is scored on - the
patient (the lines' folds are by patient and their published intervals resample patients; a
resampled patient contributes all its pictures, or all its breasts). `n` is the number of scored
units of the subgroup (pictures, breasts or lesion-view rows) and `overall_n` the line's. A
subgroup with fewer than 30 patients behind its rows is reported but marked small: its site name
is suffixed " (small)". `overall` is the line's standing development read (0.793 per picture and
0.815 per breast on CMMD, 0.828 out of fold on CBIS-DDSM masses).
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))               # the repository
BESIDE = os.path.dirname(ROOT)
sys.path[:0] = [ROOT]
import importlib.util  # noqa: E402  load the standing eval module under another name (this file is mammo too)

_spec = importlib.util.spec_from_file_location(
    "mammo_eval", os.path.join(ROOT, "modalities", "mammo", "eval", "mammo.py"))
_mammo_eval = importlib.util.module_from_spec(_spec)
sys.modules["mammo_eval"] = _mammo_eval
_spec.loader.exec_module(_mammo_eval)   # the standing label/view/fold/xlsx derivation

B, SEED, SMALL = 1000, 0, 30

CMMD_VERSIONS = (29, 30, 34, 35, 38)          # v38 in v33's place, the VS_DOCTORS line's read
STANDING = os.path.join(ROOT, "work", "eval", "mammo", "read-29-30-38-34-35.json")
CMMD_INDEX = os.path.join(ROOT, "work", "eval", "mammo", "cmmd_index.csv")
CBIS_VERSIONS = (5, 15)                       # the two seeds of the kept chest-trunk recipe
CBIS_INDEX = os.path.join(ROOT, "work", "eval", "mammo", "cbis", "index.csv")
CBIS_MASS_CSV = os.path.join(BESIDE, "Datasets", "public", "cbis-ddsm", "files",
                             "mass_case_description_train_set.csv")
AGE_BANDS = ((0, 39, "under 40"), (40, 49, "40-49"), (50, 59, "50-59"),
             (60, 69, "60-69"), (70, 200, "70+"))

R_CMMD = "CMMD reader (v29, v30, v34, v35 with v38 in v33's place, read together)"
R_CBIS = "CBIS-DDSM mass reader (v5 and v15 read together)"
L_PIC = "CMMD: cancer or benign, per picture, biopsy-proven (overall skill, AUROC)"
L_BREAST = "CMMD: cancer or benign, per breast, biopsy-proven (overall skill, AUROC)"
L_CBIS = "CBIS-DDSM: mass benign or malignant, per lesion and view, biopsy-proven (overall skill, AUROC)"

SRC_CMMD = ("work/eval/mammo/mammo-v{29,30,34,35,38}/oof.csv (out-of-fold development logits, "
            "mean-probability read, checked against work/eval/mammo/read-29-30-38-34-35.json) "
            "+ work/eval/mammo/cmmd_index.csv + "
            "../Datasets/public/cmmd/files/CMMD_clinicaldata_revision.xlsx (cohort, age band, abnormality)")
SRC_CBIS = ("work/eval/mammo/cbis/v{5,15}/oof.csv (out-of-fold development probabilities, mean read; "
            "the official test is never read) + work/eval/mammo/cbis/index.csv (view, no-test guard) "
            "+ ../Datasets/public/cbis-ddsm/files/mass_case_description_train_set.csv (lesion type)")


def _auroc(t, s):
    t = np.asarray(t)
    if (t == 1).sum() == 0 or (t == 0).sum() == 0:
        return np.nan
    return float(roc_auc_score(t, s))


def _boot(t, s, units, b=B, seed=SEED):
    """(lo, hi): 95% percentile interval of the AUROC over b resamples of the patients."""
    t, s, units = np.asarray(t), np.asarray(s), np.asarray(units)
    order = np.argsort(units, kind="stable")
    su = units[order]
    uniq = np.unique(su)
    starts = np.searchsorted(su, uniq, "left")
    counts = np.searchsorted(su, uniq, "right") - starts
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(b):
        d = rng.integers(0, len(starts), len(starts))
        lens = counts[d]
        cs = np.cumsum(lens)
        st = np.repeat(starts[d], lens)
        off = np.repeat(cs - lens, lens)
        r = order[st + np.arange(int(lens.sum())) - off]
        v = _auroc(t[r], s[r])
        if v == v:
            vals.append(v)
    if not vals:
        return np.nan, np.nan
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def _row(reader, line, site, key, n, value, lo, hi, overall, overall_n, source):
    return {"reader": reader, "line": line, "metric": "auroc", "higher_is_better": True,
            "overall": overall, "overall_n": overall_n, "site": site, "site_key": key,
            "n": n, "value": value, "lo": lo, "hi": hi, "source": source}


def _line_rows(reader, line, frame, sites, source, skipped):
    """One row per site; `sites` are (site, key, mask) over `frame` with columns truth, score, unit."""
    t, s, u = frame.truth.to_numpy(), frame.score.to_numpy(), frame.unit.to_numpy()
    value = _auroc(t, s)
    overall, overall_n = value, len(frame)
    out = [_row(reader, line, "all", "all", len(frame), value, *_boot(t, s, u),
                value, len(frame), source)]
    for site, key, m in sites:
        sub = frame[m]
        v = _auroc(sub.truth, sub.score)
        if v != v:
            skipped.append((line, site))
            continue
        small = sub.unit.nunique() < SMALL
        name = site + (" (small)" if small else "")
        out.append(_row(reader, line, name, key, len(sub), v, *_boot(sub.truth, sub.score, sub.unit),
                        overall, overall_n, source))
    return out


def _cmmd_sites(df, per_breast):
    """(site, key, mask) for the cohorts, views, abnormality types and age bands of one line."""
    out = []
    for c in ("D1", "D2"):
        m = df.patient.str.startswith(c + "-").to_numpy()
        out.append(("%s (cohort)" % c, "cohort:%s" % c, m))
    if not per_breast:          # a picture has one view; a breast is judged per view further down
        for v in ("CC", "MLO"):
            m = (df.view == v).to_numpy()
            out.append(("%s (view)" % v, "view:%s" % v, m))
    for a in ("mass", "calcification", "both"):
        m = (df.abnormality == a).to_numpy()
        if m.any():
            out.append(("%s (abnormality)" % a, "abnormality:%s" % a, m))
    for lo, hi, name in AGE_BANDS:
        m = df.age.between(lo, hi).to_numpy()
        if m.any():
            out.append(("%s (age band)" % name, "age:%s" % name, m))
    return out


def cmmd_data():
    """The CMMD standing read: one row per picture, with cohort, view, abnormality, age."""
    ix = pd.read_csv(CMMD_INDEX, keep_default_na=False)
    df = ix[["path", "patient", "side", "view", "label"]].copy()
    for v in CMMD_VERSIONS:
        o = pd.read_csv(os.path.join(ROOT, "work", "eval", "mammo", "mammo-v%d" % v, "oof.csv"),
                        keep_default_na=False).drop_duplicates("path").set_index("path")
        if set(df.path) != set(o.index):
            raise SystemExit("v%d does not cover the CMMD index" % v)
        df["v%d" % v] = o.loc[df.path, "logit"].to_numpy(float)
    df["score"] = np.mean([1.0 / (1.0 + np.exp(-df["v%d" % v].to_numpy(float)))
                           for v in CMMD_VERSIONS], axis=0)
    # the standing read's own record: the line's numbers must be reproduced from the disk's rows
    rec = json.load(open(STANDING, encoding="utf-8"))
    for v in CMMD_VERSIONS:
        if abs(_auroc(df.label, df["v%d" % v]) - rec["auroc"][str(v)]) > 1e-6:
            raise SystemExit("v%d's out-of-fold read has changed since the standing record" % v)
    if abs(_auroc(df.label, df.score) - rec["picture"]["auroc"]) > 1e-4:
        raise SystemExit("the standing per-picture read has changed")
    if df.patient.str[:2].isin(["D1", "D2"]).sum() != len(df):
        raise SystemExit("a CMMD patient sits outside the collection's two cohorts")
    # the clinical table, read the standing way: age and abnormality type per breast
    clin = pd.DataFrame(_mammo_eval.read_xlsx(_mammo_eval.XLSX))
    clin = clin.rename(columns={"ID1": "patient", "LeftRight": "side", "Age": "age",
                               "abnormality": "abnormality"})
    clin["age"] = clin.age.astype(float)
    df = df.merge(clin[["patient", "side", "age", "abnormality"]], on=["patient", "side"],
                  how="left", validate="many_to_one")
    if df.age.isna().any() or df.abnormality.isna().any():
        raise SystemExit("a labelled CMMD breast is missing from its own clinical table")
    return df


def cmmd_rows(df, skipped):
    """The per-picture and per-breast lines, on every site the rows carry."""
    out = []
    pic = pd.DataFrame({"truth": df.label, "score": df.score, "unit": df.patient,
                        "patient": df.patient, "view": df.view,
                        "abnormality": df.abnormality, "age": df.age})
    out += _line_rows(R_CMMD, L_PIC, pic, _cmmd_sites(pic, False), SRC_CMMD, skipped)
    # per breast: the mean of the breast's pictures' read scores (mammo.py read()'s rule)
    br = (df.groupby(["patient", "side"], as_index=False)
          .agg(truth=("label", "first"), score=("score", "mean"), view=("view", "first"),
               abnormality=("abnormality", "first"), age=("age", "first")))
    br["unit"] = br.patient
    out += _line_rows(R_CMMD, L_BREAST, br, _cmmd_sites(br, True), SRC_CMMD, skipped)
    # the per-breast view sites: a breast judged on that view's picture alone
    for v in ("CC", "MLO"):
        sub = df[df.view == v].groupby(["patient", "side"], as_index=False).agg(
            truth=("label", "first"), score=("score", "mean"), abnormality=("abnormality", "first"),
            age=("age", "first"))
        sub["unit"] = sub.patient
        sv = _auroc(sub.truth, sub.score)
        if sv != sv:
            skipped.append((L_BREAST, "%s (view)" % v))
            continue
        site = "%s (view, %s picture alone)" % (v, v)
        out.append(_row(R_CMMD, L_BREAST, site, "view:%s|breast-from-view" % v, len(sub), sv,
                        *_boot(sub.truth, sub.score, sub.unit),
                        _auroc(br.truth, br.score), len(br), SRC_CMMD))
    return out


def cbis_data():
    """The CBIS-DDSM mass reader's standing read: one row per scored lesion and view."""
    ix = pd.read_csv(CBIS_INDEX, keep_default_na=False).set_index("row")
    base = None
    for v in CBIS_VERSIONS:
        d = os.path.join(ROOT, "work", "eval", "mammo", "cbis", "v%d" % v)
        f = pd.read_csv(os.path.join(d, "oof.csv"), keep_default_na=False)
        f = f.drop_duplicates("row").sort_values("row").reset_index(drop=True)
        dev = json.load(open(os.path.join(d, "dev.json"), encoding="utf-8"))
        if not dev.get("complete"):
            raise SystemExit("cbis v%d's development folds are not complete" % v)
        if abs(_auroc(f.y, f.p) - dev["auroc"]) > 1e-6:
            raise SystemExit("cbis v%d's out-of-fold read has changed since dev.json" % v)
        if base is None:
            base = f
        elif len(f) != len(base) or not (f.row.to_numpy() == base.row.to_numpy()).all() \
                or not (f.y.to_numpy() == base.y.to_numpy()).all():
            raise SystemExit("cbis v5 and v15 do not cover the same rows")
        f.index = f.row
        ix["p%d" % v] = np.nan
        ix.loc[f.row, "p%d" % v] = f.p.to_numpy(float)
    sub = ix[ix["p%d" % CBIS_VERSIONS[0]].notna()]
    # the no-test guard: every scored row is a training row of a numbered fold, never the test
    if not (sub.split == "train").all() or not sub.fold.astype(str).isin(
            [str(k) for k in range(5)]).all() or not (sub.usable == 1).all():
        raise SystemExit("a scored CBIS row is not a development training-fold row")
    df = pd.DataFrame({"row": sub.index.to_numpy(), "patient": sub.patient.to_numpy(),
                      "view": sub.view.to_numpy(), "truth": sub.y.to_numpy(int)})
    df["score"] = np.mean([sub["p%d" % v].to_numpy(float) for v in CBIS_VERSIONS], axis=0)
    # the lesion type: TCIA's own mass shape, read as its first word
    mass = pd.read_csv(CBIS_MASS_CSV, keep_default_na=False)
    mass_train_ix = ix[(ix.split == "train") & (ix.type == "mass")]
    if len(mass) != len(mass_train_ix) or (
            mass_train_ix.patient.to_numpy() != mass.patient_id.str.strip().to_numpy()).any():
        raise SystemExit("the mass case table does not line up with the index's training rows")
    mass.index = mass_train_ix.index.to_numpy()
    shape = mass["mass shape"].str.strip()
    df["shape"] = shape.loc[df.row].str.split("-").str[0].to_numpy()
    return df


def cbis_rows(df, skipped):
    """The mass line, on every site the rows carry (the collection records no scanner)."""
    fr = pd.DataFrame({"truth": df.truth, "score": df.score, "unit": df.patient,
                       "view": df.view, "shape": df["shape"]})
    sites = []
    for v in ("CC", "MLO"):
        m = (fr.view == v).to_numpy()
        sites.append(("%s (view)" % v, "view:%s" % v, m))
    for s in sorted(fr["shape"].unique()):
        m = (fr["shape"] == s).to_numpy()
        sites.append(("%s (lesion type)" % s, "lesion_type:%s" % s, m))
    return _line_rows(R_CBIS, L_CBIS, fr, sites, SRC_CBIS, skipped)


def rows():
    """One dict per site or subgroup of the two mammography readers' lines, as the docstring says."""
    skipped = []
    out = cmmd_rows(cmmd_data(), skipped) + cbis_rows(cbis_data(), skipped)
    for line, site in skipped:
        print("skipped (one truth only): %s on %s" % (line, site))
    return out


def main():
    rs = rows()
    print("%d rows; lo/hi are 95%% over %d resamples of patients at seed %d" % (len(rs), B, SEED))
    print("%-46s %-14s %26s %6s %8s %23s %8s" % ("line", "site", "", "n", "value", "95% CI", "overall"))
    for r in rs:
        print("%-46s %-14s %26s %6d %8.4f %9.4f to %.4f %8.4f"
              % (r["line"], r["site"], "", r["n"], r["value"], r["lo"], r["hi"], r["overall"]))
    print("\nworst site of each line:")
    for line in dict.fromkeys(r["line"] for r in rs):
        sub = [r for r in rs if r["line"] == line and r["site"] != "all"]
        w = min(sub, key=lambda r: r["value"])
        print("  %-70s %-40s %.4f (overall %.4f, n=%d)" % (line, w["site"], w["value"], w["overall"], w["n"]))


if __name__ == "__main__":
    main()