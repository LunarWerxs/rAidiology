"""Worst-site numbers for the two chest X-ray readers, from development rows only: no test row, no
training row, no card.

Readers and lines, each read exactly the way its docs/VS_DOCTORS.md in the CrAInium line reads it:

* The NIH fourteen-finding reader, the standing read v216: v118's five CNN folds read with the
  masked-autoencoder ViT-S's five folds (v215, which `tools/chest_soup.py merge` made of v119 and
  v211 to v214; v216 is `tools/chest_soup.py logits --versions 118 215`, the mean of the two
  versions' saved out-of-fold logits). Line: the mean AUROC of the fourteen findings on NIH
  ChestX-ray14's development pictures, each picture scored out of fold by the nets that never saw
  its patient. NIH's own test list is never opened here.
* The TAIX-Ray reader: six nets (v1, v2, v3, v4, v6 and v7) read together, each picture's score the
  mean of the six versions' present probabilities on TAIX-Ray's own validation split, exactly the
  way modalities/chest_xray/eval/taix.py's `read` reads a version list. Line: the mean AUROC of the
  eight findings on that validation split. TAIX-Ray's test split is never opened: no test parquet is
  read and no test logits file exists for this read.

Source files this module reads, and nothing else:
  * work/eval/chest/reader-v216/oof_logits.npz - the standing NIH read's saved out-of-fold
    development logits (image, patient, fold, y of 15 labels, logit of 15). Before it is used it is
    checked against work/eval/chest/reader-v118/oof_logits.npz and
    work/eval/chest/reader-v215/oof_logits.npz: the three must hold the same rows, folds and
    labels, and v216's logit must be the mean of the other two's.
  * work/eval/chest/taix-v1, -v2, -v3, -v4, -v6, -v7/val_logits.npz - the six nets' saved
    validation logits (UID, PatientID, truth, logits), read together by taix.py's read_val (which
    itself stops unless the six hold the same pictures in the same order).
  * modalities/chest_xray/eval/datasets.py (imported, not copied) - the standing way NIH's own
    Data_Entry_2017_v2020.csv is read: every development picture gets a view position (PA or AP),
    a sex (M or F), an age in years and a follow-up number (0 is the patient's first picture).
  * modalities/chest_xray/eval/split.json (through split.py's load) - only for the no-test guard:
    every scored picture must be a development patient's picture sitting in that patient's
    split.json fold; the module stops loudly if not. NIH's test_list.txt is never read.
  * Datasets/public/taix-ray/data/val-*.parquet - TAIX-Ray's own validation-split metadata, the
    columns UID, Age, Sex and the eight grade columns only (never an Image column; the train and
    test parquet are never opened). The set stores age in days; this module reads it in years
    (days / 365.25). The saved truth is checked against the grades (any grade above none).

Both lines are one hospital each: NIH ChestX-ray14 is the NIH Clinical Center's pictures and
TAIX-Ray is University Hospital Aachen's. A "site" here is therefore a subgroup of one line's
pictures cut by the set's own metadata, the closest thing to a worst site:
  * NIH: view position (PA, AP), sex, age band (under 20, 20-39, 40-59, 60 and over) and follow-up
    number (the patient's first picture, or a later one).
  * TAIX-Ray: sex and age band (the same four bands). The set's parquet carries no view column -
    every picture in it is a bedside AP film - so there is no view subgroup to cut.

Each line is scored over pictures and resampled over PATIENTS, the unit the repo's own chest reads
use (compare.py's paired patient bootstrap, taix.py's bootstrap_auroc: a patient drawn k times
counts each of their pictures k times). Every interval is a 95% percentile bootstrap over the
patients of the site, 1000 resamples, seed 0. A subgroup with fewer than 30 patients is reported
with "small": true and its site name suffixed " (small)". CPU only; the card is never touched.
"""
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(ROOT, "modalities", "chest_xray", "eval"), ROOT]
import datasets  # noqa: E402  the chest scan type's own index reader (NIH's own metadata)
import split as chest_split  # noqa: E402  the locked split, for the no-test guard only
import taix  # noqa: E402  the standing way the six nets' val logits are read together

WORK = os.path.join(ROOT, "work", "eval", "chest")
V216 = os.path.join(WORK, "reader-v216", "oof_logits.npz")
V216_OF = (118, 215)                      # v216 is the mean of these two versions' logits
TAIX_V = (1, 2, 3, 4, 6, 7)               # the six nets the TAIX-Ray line reads together
BOOT, SEED, SMALL = 1000, 0, 30
N_NIH = 14                                # the NIH line's findings; Abnormal (column 14) is not in it

READER_NIH = ("NIH fourteen-finding reader (the standing read v216: v118's five CNN folds read with "
              "the masked-autoencoder ViT-S's five folds, the mean of the two versions' out-of-fold "
              "development logits)")
READER_TAIX = ("TAIX-Ray reader (six nets read together: v1, v2, v3, v4, v6 and v7, each picture's "
               "score the mean of the six versions' validation probabilities)")
L_NIH = "Fourteen findings: mean AUROC on NIH development, out of fold"
L_TAIX = "TAIX-Ray bedside chest: mean AUROC of the eight findings on its validation split"
AGE_BANDS = ((0, 20, "under 20"), (20, 40, "20-39"), (40, 60, "40-59"), (60, 200, "60 and over"))


def nih_source():
    return (V216 + " (the standing read's out-of-fold development logits, checked to be the mean of "
            "reader-v118's and reader-v215's); subgroups from NIH's own Data_Entry_2017_v2020.csv "
            "via modalities/chest_xray/eval/datasets.py")


def taix_source():
    return ("; ".join(os.path.join(WORK, "taix-v%d" % v, "val_logits.npz") for v in TAIX_V)
            + " (validation logits, six-net score the mean of their probabilities, taix.py's read_val); "
              "subgroups from TAIX-Ray's own val-*.parquet metadata (UID, Age, Sex)")


# ---------------------------------------------------------------- the read and its guards

def nih_rows():
    """(y [n,14], logit [n,14], patient, view, sex, age, first-picture) of the standing read's
    development rows, after the checks that it is the standing read and holds no test picture."""
    z = np.load(V216, allow_pickle=False)
    parts = []
    for v in V216_OF:
        z2 = np.load(os.path.join(WORK, "reader-v%d" % v, "oof_logits.npz"), allow_pickle=False)
        for k in ("image", "patient", "fold", "y"):
            if not np.array_equal(z[k], z2[k]):
                raise SystemExit("reader-v216 and reader-v%d differ in saved %r: not the same rows" % (v, k))
        parts.append(z2["logit"].astype(np.float64))
    mean = (parts[0] + parts[1]) / 2.0
    if not np.allclose(z["logit"], mean, atol=1e-5):
        raise SystemExit("reader-v216's logits are not the mean of v118's and v215's")
    image = z["image"].astype(str)
    # the no-test guard: development patients only, each in the fold split.json dealt them
    s = chest_split.load()
    pat = z["patient"].astype(int)
    if np.isin(pat, np.array(sorted(s["test_patients"]), dtype=int)).any():
        raise SystemExit("reader-v216's oof logits hold NIH test patients")
    folds = {int(k): v for k, v in s["folds"].items()}
    if not all(folds.get(int(p), -1) == int(f) for p, f in zip(pat, z["fold"])):
        raise SystemExit("a picture's fold is not the fold split.json dealt its patient")
    df = datasets.index().set_index("image")
    if not np.array_equal(z["y"], df.loc[image, datasets.LABELS].to_numpy()):
        raise SystemExit("the saved labels disagree with NIH's own Data_Entry labels")
    meta = df.loc[image, ["view", "sex", "age", "follow_up"]]
    return (z["y"][:, :N_NIH], z["logit"][:, :N_NIH].astype(np.float64), pat,
            meta.view.to_numpy(), meta.sex.to_numpy(), meta.age.to_numpy(int),
            meta.follow_up.to_numpy() == 0)


def taix_rows():
    """(truth [n,8], logits [n,8], patient, sex, age-years) of the six-net validation read, with the
    subgroups from the set's own val-split metadata."""
    uid, pat, truth, logits = taix.read_val(list(TAIX_V))
    meta, grades = {}, {}
    for path in sorted(glob.glob(os.path.join(taix.DATA, "val-*.parquet"))):
        import pyarrow.parquet as pq
        d = pq.ParquetFile(path).read(columns=["UID", "Age", "Sex"] + taix.COLUMNS).to_pydict()
        for i, u in enumerate(d["UID"]):
            meta[u] = (d["Sex"][i], d["Age"][i] / 365.25)      # the set stores age in days
            grades[u] = [d[c][i] for c in taix.COLUMNS]
    try:
        sex = np.array([meta[u][0] for u in uid])
        age = np.array([meta[u][1] for u in uid], float)
    except KeyError as e:
        raise SystemExit("a validation picture is missing from TAIX-Ray's own val parquet: %s" % e)
    if not np.array_equal(truth, taix.present([grades[u] for u in uid])):
        raise SystemExit("the saved validation truth disagrees with TAIX-Ray's own grades")
    return truth, logits, pat, sex, age


# ---------------------------------------------------------------- the measure (tie-aware AUROC, compare.py's)

def _prep(y, score):
    """(order, tie-group ids, y 0/1 in sorted order): the AUROC prep compare.py's Auroc makes."""
    order = np.argsort(score, kind="mergesort")
    s = score[order]
    gid = np.concatenate([[0], np.cumsum(s[1:] != s[:-1])]).astype(np.int64)
    return order, gid, (np.asarray(y)[order] > 0).astype(np.float64)


def _auroc(prep, w):
    order, gid, y = prep
    w = np.asarray(w, np.float64)[order]
    ng = int(gid[-1]) + 1
    P = np.bincount(gid, w * y, ng)
    N = np.bincount(gid, w * (1 - y), ng)
    tp, tn = P.sum(), N.sum()
    if tp == 0 or tn == 0:
        return np.nan
    below = np.cumsum(N) - N
    return float((P * (below + 0.5 * N)).sum() / (tp * tn))


def boot(preps, patients):
    """Mean-of-findings AUROC and its 95% interval: 1000 resamples of the PATIENTS, seed 0."""
    uids, pid = np.unique(np.asarray(patients), return_inverse=True)
    n_pat = len(uids)
    ones = np.ones(len(pid))
    value = float(np.nanmean([_auroc(p, ones) for p in preps]))
    rng = np.random.default_rng(SEED)
    vals = np.empty(BOOT)
    for i in range(BOOT):
        counts = np.bincount(rng.integers(0, n_pat, n_pat), minlength=n_pat)
        vals[i] = np.nanmean([_auroc(p, counts[pid]) for p in preps])
    if not np.isfinite(vals).any():
        return value, float("nan"), float("nan")
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return value, float(lo), float(hi)


def _row(reader, line, site, site_key, arrays, overall, overall_n, src):
    y, score, units = arrays
    preps = [_prep(y[:, j], score[:, j]) for j in range(y.shape[1])]
    value, lo, hi = boot(preps, units)
    n = int(len(np.unique(units)))
    small = n < SMALL
    return {"reader": reader, "line": line, "metric": "auroc", "higher_is_better": True,
            "overall": overall, "overall_n": overall_n,
            "site": site + (" (small)" if small else ""), "site_key": site_key,
            "n": n, "rows": int(len(units)),
            "value": round(value, 4), "lo": round(lo, 4), "hi": round(hi, 4),
            "small": bool(small), "source": src}


def _line_rows(reader, line, base, masks, src):
    """base: (y, score, units) over the whole line; masks: [(site, key, boolean mask)]."""
    y, score, units = base
    all_row = _row(reader, line, "all", "all", base, None, None, src)
    overall, overall_n = all_row["value"], all_row["n"]
    all_row["overall"], all_row["overall_n"] = overall, overall_n
    out = [all_row]
    for site, key, m in masks:
        if not m.any():
            continue
        row = _row(reader, line, site, key, (y[m], score[m], units[m]), overall, overall_n, src)
        if not np.isfinite(row["value"]):
            continue                    # a subgroup no finding of the line can score
        out.append(row)
    return out


# ---------------------------------------------------------------- the two lines

def nih_line():
    y, logit, pat, view, sex, age, first = nih_rows()
    masks = ([("view %s" % v, "view:%s" % v, view == v) for v in ("PA", "AP")]
             + [("sex %s" % sx, "sex:%s" % sx, sex == sx) for sx in ("M", "F")]
             + [("age %s" % name, "age:%s" % name, (age >= lo) & (age < hi))
                for lo, hi, name in AGE_BANDS]
             + [("follow-up: the patient's first picture", "followup:first", first),
                ("follow-up: a later picture", "followup:later", ~first)])
    return _line_rows(READER_NIH, L_NIH, (y, logit, pat), masks, nih_source())


def taix_line():
    truth, logits, pat, sex, age = taix_rows()
    masks = ([("sex %s" % sx, "sex:%s" % sx, sex == sx) for sx in ("M", "F")]
             + [("age %s" % name, "age:%s" % name, (age >= lo) & (age < hi))
                for lo, hi, name in AGE_BANDS])
    return _line_rows(READER_TAIX, L_TAIX, (truth, logits, pat), masks, taix_source())


def rows():
    return nih_line() + taix_line()


def _main():
    rs = rows()
    last = None
    for r in rs:
        if r["line"] != last:
            print("\n%s  [mean AUROC, %s]" % (r["line"], "patient bootstrap"))
            last = r["line"]
        print("  %-46s n=%5d rows=%5d  %.4f  (95%% CI %.4f to %.4f)  overall %.4f"
              % (r["site"], r["n"], r["rows"], r["value"], r["lo"], r["hi"], r["overall"]))
    print("\n%d rows" % len(rs))
    for reader in (READER_NIH, READER_TAIX):
        print("reader: %s" % reader)


if __name__ == "__main__":
    _main()