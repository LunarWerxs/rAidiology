"""Worst site for every CT reader line, from out-of-fold development rows already on disk.

Four lines, two readers, all read at CPU, nothing trained, no test row touched.

CT segmenter, line "Mean Dice per scan, v130 at 1.5 mm" -- the standing development read of the last
look: version 130 read at 1.5 mm with version 127's coarse 3 mm map and a floor, each development scan
scored by the fold net that never trained on it. Reads
work/eval/ct/segmenter-v130/oof_fold{0..4}.csv (the five `predict dev` parts).
CT segmenter, line "Mean Dice per scan, v116+v115 averaged at 3 mm" -- the read of look 3 (the two
3 mm nets' probabilities averaged). Reads work/eval/ct/segmenter-v116/oof_fold{0..4}_pair115.csv.
The measure is score.py's (modalities/ct/eval/score.py, `scan_dice`): per scan, the Dice of every
structure present in the scan and in scope, averaged within the scan over the structures the headline
scores (present in at least 10 scans), then averaged over the scans of the site.
A SITE is a published TotalSegmentator attribute of the scan, read by datasets.py from meta.csv through
`datasets.index()`: institute, manufacturer, scanner_model, study_type, pathology. A scan is in the
development set when meta.csv says given_split train or val; the 89 test scans (given_split test) are
refused by an assertion, and the oof files themselves only carry `split=dev` rows.

Lung system, line "CPM, LUNA16's 888 scans, five folds" -- the standing development read of 2026-10-10
00:57 (idea 134): det-v1's places in the whole system, its soft-lowered score in column `p2`. Reads
work/eval/lung/fpr-soft-det/candidates_oof_det_inlung.csv, scored by froc.py (modalities/ct/eval/
froc.py, `_match`/`_curve`/`_sens_at`) against LUNA16's official annotations and 888-scan list.
A SITE is a property of the LIDC scan itself, from the series data lidc.py already reads:
`manufacturer` (series_records(), series.json `Manufacturer`) and `slice spacing mm` (scans()
`slice_spacing`, in bands <=0.7 / 0.7-1.0 / 1.0-1.5 / 1.5-2.0 / 2.0-2.5). A site's CPM counts false
alarms per scan of that site and its own nodules.

Lung system, line "One radiologist against the other three (2-of-3 key)" -- the read of 2026-10-10
01:07. Reads the saved rows work/eval/lung/reader_line_fpr-soft-det_candidates_oof_det_inlung.csv
(row gate / 2of3 / system_minus_doctors): the system catches 57.61 of 100 reference nodules against
the doctors' 77.61 on 886 scans x 4 reader positions, so it is one overall row only -- those saved
rows are pooled and carry no per-scan row, so no site split is possible without re-reading LIDC's
marks. Its interval is the patient bootstrap of reader_line.py (885 patients).

Intervals: 95% bootstrap, 1000 resamples, seed 0, over the unit the line is scored on -- the scan for
the three scan lines, the patient for the reader line. For the segmenter rows every resample is drawn
inside the site. A subgroup with fewer than 30 units is reported but marked " [small]" in `site`.
"""
from __future__ import annotations

import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "modalities", "ct", "eval"), ROOT]

from core import paths            # noqa: E402
import datasets                   # noqa: E402
import froc                       # noqa: E402
import lidc                       # noqa: E402

SEED = 0
BOOT = 1000
MIN_UNITS = 30                    # a subgroup smaller than this is reported but marked " [small]"
MIN_SCANS = 10                    # score.py:39
CT = os.path.join(paths.WORK, "eval", "ct")
LUNG = os.path.join(paths.WORK, "eval", "lung")
SEGMENTER_LINES = (
    ("Mean Dice per scan, v130 at 1.5 mm (127's coarse map)", os.path.join(CT, "segmenter-v130"), ""),
    ("Mean Dice per scan, v116+v115 averaged at 3 mm", os.path.join(CT, "segmenter-v116"), "_pair115"),
)
LUNG_CPM = os.path.join(LUNG, "fpr-soft-det", "candidates_oof_det_inlung.csv")
LUNG_READER = os.path.join(LUNG, "reader_line_fpr-soft-det_candidates_oof_det_inlung.csv")
SEG_DIMS = ("institute", "manufacturer", "scanner_model", "study_type", "pathology")
DIM_LABEL = {"institute": "institute", "manufacturer": "manufacturer", "scanner_model": "scanner model",
             "study_type": "study type", "pathology": "pathology", "slice_mm": "slice spacing mm"}
OOF = re.compile(r"^oof_fold\d(.*)\.csv$")


def _boot(vals):
    """(lo, hi) of the mean of `vals`, 95% bootstrap over the units, 1000 resamples, seed 0."""
    v = np.asarray(vals, dtype=float)
    n = len(v)
    if n == 0:
        return float("nan"), float("nan")
    ix = np.random.default_rng(SEED).integers(0, n, (BOOT, n))
    d = v[ix].mean(axis=1)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def _row(reader, line, metric, higher, overall, overall_n, site, site_key, vals, source):
    v = np.asarray(vals, dtype=float)
    lo, hi = _boot(v)
    n = int(len(v))
    if n and n < MIN_UNITS:
        site = site + " [small]"
    return dict(reader=reader, line=line, metric=metric, higher_is_better=bool(higher),
                overall=float(overall), overall_n=int(overall_n), site=site, site_key=site_key, n=n,
                value=float(v.mean()) if n else float("nan"), lo=lo, hi=hi, source=source)


def _oof(folder, suffix):
    """The five `predict dev` parts of one read, and its relative source path."""
    files = [os.path.join(folder, f) for f in sorted(os.listdir(folder)) if (m := OOF.match(f)) and m.group(1) == suffix]
    if len(files) != 5:
        raise SystemExit("%s holds %d oof_fold*%s.csv parts, not five" % (folder, len(files), suffix))
    d = pd.concat([pd.read_csv(f, keep_default_na=False) for f in files], ignore_index=True)
    if set(d["split"]) != {"dev"}:
        raise SystemExit("%s is not a development read: split %s" % (folder, sorted(set(d["split"]))))
    return d, "work/eval/ct/%s/oof_fold*%s.csv" % (os.path.basename(folder), suffix)


def _scan_dice(d):
    """One mean Dice per scan, exactly score.py's `scan_dice` (in scope, truth present, >=10-scans structures)."""
    r = d[(d["in_scope"] == 1) & (d["truth_voxels"] > 0)].copy()
    r["dice"] = 2.0 * r["both_voxels"] / np.maximum(r["truth_voxels"] + r["pred_voxels"], 1.0)
    counts = r.groupby("structure")["scan"].nunique()
    r = r[r["structure"].isin(counts[counts >= MIN_SCANS].index)]
    return r.groupby("scan")["dice"].mean()


def _seg_rows(index):
    out = []
    meta = index.set_index("image_id")
    test = set(meta.index[meta["given_split"] == "test"])
    for line, folder, suffix in SEGMENTER_LINES:
        d, src = _oof(folder, suffix)
        per = _scan_dice(d)
        unknown = [s for s in per.index if s not in meta.index]
        if unknown:
            raise SystemExit("%s scores scans meta.csv does not name: %s" % (folder, unknown[:3]))
        if test & set(per.index):
            raise SystemExit("%s carries a test scan" % folder)
        overall, overall_n = float(per.mean()), int(len(per))
        out.append(_row("CT segmenter", line, "mean_dice", True, overall, overall_n,
                        "all %d development scans" % overall_n, "all", per.to_numpy(), src))
        m = meta.loc[per.index]
        for dim in SEG_DIMS:
            for val, g in m.groupby(dim, sort=True):
                if not str(val).strip() or str(val).lower().startswith("nan"):
                    continue
                sub = per.loc[g.index]
                out.append(_row("CT segmenter", line, "mean_dice", True, overall, overall_n,
                                "%s %s" % (DIM_LABEL[dim], val),
                                "%s=%s" % (dim, str(val).lower().replace(" ", "_")), sub.to_numpy(), src))
    return out


def _slice_band(x):
    if not np.isfinite(x):
        return None
    for edge, lab in ((0.7, "<=0.7"), (1.0, "0.7-1.0"), (1.5, "1.0-1.5"), (2.0, "1.5-2.0"), (2.5, "2.0-2.5")):
        if x <= edge:
            return lab
    return None


def _lung_cpm_rows():
    cand = pd.read_csv(LUNG_CPM)
    cand["seriesuid"] = cand["seriesuid"].astype(str)
    ann, exc, uids = froc.load_reference()
    uids = [str(u) for u in uids]
    m = froc._match(cand.assign(probability=cand["p2"].astype(float)), ann, exc, uids)
    _, gt, scan, last = froc._curve_inputs(m)
    n = len(uids)
    lesions = np.asarray(m["lesions"], dtype=float)

    def cpm(w, n_images):
        fps, sens = froc._curve(gt, w[scan], last, float(w @ lesions), n_images)
        return float(froc._sens_at(fps, sens).mean())

    def stratum(idx):
        idx = np.asarray(idx, dtype=int)
        w0 = np.zeros(n)
        w0[idx] = 1.0
        point = cpm(w0, len(idx))
        rng = np.random.default_rng(SEED)
        draws = np.empty(BOOT)
        for b in range(BOOT):
            w = np.zeros(n)
            w[idx] = np.bincount(rng.integers(0, len(idx), len(idx)), minlength=len(idx))
            draws[b] = cpm(w, len(idx))
        return point, float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))

    ann_uids = set(m["uids"])
    src = "work/eval/lung/fpr-soft-det/candidates_oof_det_inlung.csv (column p2)"
    pos = {u: i for i, u in enumerate(m["uids"])}
    overall = stratum(list(range(n)))
    out = [dict(reader="Lung system", line="CPM, LUNA16's 888 scans, five folds", metric="cpm",
                higher_is_better=True, overall=overall[0], overall_n=n, site="all 888 scans", site_key="all",
                n=n, value=overall[0], lo=overall[1], hi=overall[2], source=src)]

    recs = pd.read_json(os.path.join(paths.DATASETS, "public", "lidc-idri", "series.json"))
    man = {str(u): m for u, m in zip(recs["SeriesInstanceUID"], recs["Manufacturer"])}

    def num(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return float("nan")

    spac = {}
    try:                                   # the slice spacing lidc.py itself reads off the geometry
        scans = lidc.scans()
        spac = {str(u): s for u, s in zip(scans["series_uid"], scans["slice_spacing"])}
    except Exception:
        spac = {}
    if len(spac) < n:                      # geometry cache absent: the prepared volumes' own spacing
        idx = pd.read_csv(os.path.join(LUNG, "index.csv"), dtype=str)
        for u, s in zip(idx["seriesuid"], idx["original_slice_spacing"]):
            spac.setdefault(str(u), s)
    for dim, attr in (("manufacturer", lambda u: man.get(str(u))),
                      ("slice_mm", lambda u: _slice_band(num(spac.get(str(u)))))):
        groups = {}
        for u in m["uids"]:
            v = attr(u)
            if v is None or (isinstance(v, float) and not np.isfinite(v)) or not str(v).strip():
                continue
            groups.setdefault(str(v), []).append(pos[u])
        for val, idx in sorted(groups.items()):
            point, lo, hi = stratum(idx)
            out.append(dict(reader="Lung system", line="CPM, LUNA16's 888 scans, five folds", metric="cpm",
                            higher_is_better=True, overall=overall[0], overall_n=n,
                            site="%s %s%s" % (DIM_LABEL[dim], val, "" if len(idx) >= MIN_UNITS else " [small]"),
                            site_key="%s=%s" % (dim, val.lower().replace(" ", "_")), n=len(idx), value=point,
                            lo=lo, hi=hi, source=src))
    return out


def _reader_line_rows():
    t = pd.read_csv(LUNG_READER)
    r = t[(t["section"] == "gate") & (t["key"] == "2of3") & (t["item"] == "system_minus_doctors")].iloc[0]
    return [dict(reader="Lung system", line="One radiologist against the other three (2-of-3 key)",
                 metric="system_minus_doctors_points", higher_is_better=True, overall=float(r["system"]),
                 overall_n=3544, site="all (886 scans x 4 reader positions; 885 patients)", site_key="all",
                 n=3544, value=float(r["system"]), lo=float(r["lo"]), hi=float(r["hi"]),
                 source="work/eval/lung/reader_line_fpr-soft-det_candidates_oof_det_inlung.csv")]


_ROWS = None


def rows():
    """One dict per site (and one `all` row per line): see the module docstring for the sources."""
    global _ROWS
    if _ROWS is None:
        index = datasets.index()
        _ROWS = _seg_rows(index) + _lung_cpm_rows() + _reader_line_rows()
    return _ROWS


def main():
    rs = rows()
    df = pd.DataFrame(rs)
    order = list(dict.fromkeys(zip(df["reader"], df["line"])))
    print("%d rows, %d lines, %d small subgroups (n<%d)"
          % (len(df), len(order), int((df["n"] < MIN_UNITS).sum()), MIN_UNITS))
    for reader, line in order:
        g = df[(df["reader"] == reader) & (df["line"] == line)]
        hi_better = bool(g["higher_is_better"].iloc[0])
        sites = g[g["site_key"] != "all"]
        if sites.empty:                # a pooled line: no site row exists (the reader line)
            print("  %s | %s" % (reader, line))
            print("    overall %.4f (n=%d, %s) -> no site split, see the docstring"
                  % (g["overall"].iloc[0], g["overall_n"].iloc[0], g["metric"].iloc[0]))
            continue
        w = sites.sort_values("value", ascending=hi_better, kind="stable").iloc[0]
        print("  %s | %s" % (reader, line))
        print("    overall %.4f (n=%d, %s) -> worst site %s: %.4f [%.4f, %.4f] n=%d"
              % (g["overall"].iloc[0], g["overall_n"].iloc[0], g["metric"].iloc[0], w["site"], w["value"],
                 w["lo"], w["hi"], w["n"]))
    if "--all" in sys.argv:
        with pd.option_context("display.width", 250, "display.max_columns", 20):
            print(df.to_string(index=False))


if __name__ == "__main__":
    main()
