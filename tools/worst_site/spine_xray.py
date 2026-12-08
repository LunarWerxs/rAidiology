"""Worst-site numbers for the spine X-ray lines (VS_DOCTORS.md), from out-of-fold rows already on disk.

Every number here is out of fold (development): each patient or picture is read by a net that never
trained on its fold. Nothing is trained, nothing is re-read from pixels, no test set is touched: the
landmark set's scored-once full read (work/eval/spine_xray/landmarks-test-v7) is deliberately NOT
used, only the per-fold out-of-fold readings. CPU only, numpy/pandas/sklearn from the venv.

Source files this module reads, and how a site is defined:
  * work/eval/spine_xray/landmarks-fold0-v14/, -fold1-v16/, -fold2-v18/, -fold3-v20/ points.csv
    (idea 119): the spondylolisthesis landmark set read out of fold - fold K's pictures held out, the
    other four fifths trained; each file's chain-B columns (x_B, y_B, miss_B) are the reading the line
    keeps (the fold's first-look corners net, then its close-look refine net, one pass, five looks).
    Site = the CSV's `group` column: `buu` (the set's BUU pictures, patients our 2,000-patient release
    lacks) vs `other` (the Honduran patients with a slip). The four folds' held-out pictures are pooled
    for the line's overall number; the line is VS_DOCTORS' "corners within 5 px on the landmark set"
    (pictures scaled to 640 x 640), scored per patient, pooled over points.
  * work/eval/spine_xray/corners-v7/LA-fold0..4.npz: the side-view corner reader's standing read of the
    2,000 BUU patients, out of fold on all five folds (the second look at full resolution, read five
    ways; VS_DOCTORS' 11.8 px line). Used for the BUU out-of-fold mean corner miss and for the side
    view of "vertebrae found". Site = the 400 patients whose slips the dataset's 400-patient diagnosis
    release verifies (buu.verified_ids) vs the other 1,600.
  * work/eval/spine_xray/corners-v10/AP-fold0..4.npz: the front-view corner reader's standing read
    (VS_DOCTORS' 17.3 px / 95.8 found line, v10 on five folds), used for the front view of "vertebrae
    found", same site split.
  * work/eval/spine_xray/corners-v2/LA-fold0..4.npz: the close-look corners the slip line is scored on
    (slip.py --version 2, the standing read: accuracy 75.5, AUROC 0.83, VS_DOCTORS 2026-10-04 23:39).
    The slip call is recomputed exactly as slip.py does it (Meyerding slips from the corners, amended
    score, a Youden threshold chosen inside each training fold and applied to the held-out fold).
    Sites: the 400 verified patients vs patients 401-2000, and per slip level (L1/L2 .. L5/S1): the
    AUROC of that level's |slip| against the level's marks, on all 2,000 patients (the line's overall)
    and on the 400 verified ones.
  * The BUU-LSPINE annotation CSVs themselves, read only through buu.py exactly as slip.py reads them
    (patient ids, patient folds, merged slip labels, the 400 verified ids); no picture pixels.

Intervals are 95% bootstrap over the unit the line is scored on (the patient; one picture a patient on
the landmark set), 1000 resamples, seed 0. A subgroup with fewer than 30 units is reported but marked
small in its site name.
"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

from core import paths  # noqa: E402  repo layout (work/)

EVAL = os.path.join(paths.WORK, "eval", "spine_xray")
sys.path.insert(0, os.path.join(ROOT, "modalities", "spine_xray", "eval"))
import buu  # noqa: E402  annotation CSVs, patient folds, verified ids - read as slip.py reads them

BOOT, SEED = 1000, 0
SMALL = 30
WITHIN = 5.0
TS = np.round(np.arange(0.50, 0.951, 0.05), 2)
LANDMARK_FOLDS = [(0, 14), (1, 16), (2, 18), (3, 20)]   # (landmark fold, first-look corners version)
LEVELS = ["L1/L2", "L2/L3", "L3/L4", "L4/L5", "L5/S1"]
VIEW = "LA"


# --- bootstrap (1000 resamples, seed 0, over the unit the line is scored on) -------------------------------------

def boot_ratio(num, den):
    """95% interval of sum(num) / sum(den) with units (patients) resampled whole."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(num), size=(BOOT, len(num)))
    stat = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-12)
    return (float(v) for v in np.percentile(stat, [2.5, 97.5]))


def boot_mean(vals):
    vals = np.asarray(vals, float)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(vals), size=(BOOT, len(vals)))
    stat = vals[idx].mean(1)
    return (float(v) for v in np.percentile(stat, [2.5, 97.5]))


def boot_auroc(score, label):
    """95% interval of the AUROC with patients resampled whole (nan when a draw holds one class)."""
    from sklearn.metrics import roc_auc_score
    s, t = np.asarray(score, float), np.asarray(label, int)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(s), size=(BOOT, len(s)))
    stat = np.array([roc_auc_score(t[r], s[r]) if t[r].min() != t[r].max() else np.nan for r in idx])
    return (float(v) for v in np.nanpercentile(stat, [2.5, 97.5]))


def auroc(score, label):
    from sklearn.metrics import roc_auc_score
    t = np.asarray(label, int)
    return float("nan") if t.min() == t.max() else float(roc_auc_score(t, np.asarray(score, float)))


def row(reader, line, metric, higher_is_better, overall, overall_n, site, site_key, n, value, lo, hi, source):
    if n < SMALL:
        site = "%s (small: %d units)" % (site, n)
    return {"reader": reader, "line": line, "metric": metric, "higher_is_better": higher_is_better,
            "overall": float(overall), "overall_n": int(overall_n), "site": site, "site_key": site_key,
            "n": int(n), "value": float(value), "lo": float(lo), "hi": float(hi), "source": source}


# --- the landmark set: corners within 5 px, BUU vs the Honduran pictures -----------------------------------------

def landmark_rows():
    pts = []                                   # (patient, group, miss)
    for fold, v in LANDMARK_FOLDS:
        p = os.path.join(EVAL, "landmarks-fold%d-v%d" % (fold, v), "points.csv")
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                m = float(r["miss_B"])
                if m == m:
                    pts.append((r["patient"], r["group"], m))
    src = ("work/eval/spine_xray/landmarks-fold{0,1,2,3}-v{14,16,18,20}/points.csv, chain B "
           "(idea 119: each landmark fold held out, the other four fifths trained; first-look corners "
           "net then its refine net), pooled over the four read folds")
    patient, group, miss = zip(*pts)
    miss = np.asarray(miss)
    ok = miss <= WITHIN
    units, inv = np.unique(np.asarray(patient), return_inverse=True)
    g = np.asarray(group)[np.unique(inv, return_index=True)[1]]      # a patient's group
    num = np.bincount(inv, weights=ok).astype(float)
    den = np.bincount(inv).astype(float)
    value = 100.0 * ok.sum() / len(ok)
    lo, hi = boot_ratio(num, den)
    out = []
    for key, name in (("buu", "BUU (the set's BUU pictures)"), ("other", "Honduran (the slip patients)")):
        m = g == key
        v = 100.0 * num[m].sum() / den[m].sum()
        s_lo, s_hi = boot_ratio(num[m], den[m])
        out.append(row("side-view corner reader", "corners within 5 px on the spondylolisthesis landmark set",
                       "corners within 5 px (%)", True, value, len(units), name, key, int(m.sum()), v,
                       100.0 * s_lo, 100.0 * s_hi, src))
    out.insert(0, row("side-view corner reader", "corners within 5 px on the spondylolisthesis landmark set",
                     "corners within 5 px (%)", True, value, len(units), "all sites (the line's own number)",
                     "all", len(units), value, 100.0 * lo, 100.0 * hi, src))
    return out


# --- the corner reader's out-of-fold corners on the 2,000 BUU patients -------------------------------------------

def corners_oof(view, version):
    ids, pred, truth = [], [], []
    for k in range(buu.FOLDS):
        z = np.load(os.path.join(EVAL, "corners-v%d" % version, "%s-fold%d.npz" % (view, k)))
        ids.append(z["ids"]), pred.append(z["pred"]), truth.append(z["truth"])
    return np.concatenate(ids), np.concatenate(pred), np.concatenate(truth)


def verified_mask(ids):
    return np.isin(np.asarray(ids), sorted(buu.verified_ids()))


def buu_rows():
    out = []
    ids, pred, truth = corners_oof(VIEW, 7)
    miss = np.linalg.norm(pred.astype(np.float64) - truth.astype(np.float64), axis=-1).mean(axis=1)
    ver = verified_mask(ids)
    src = "work/eval/spine_xray/corners-v7/LA-fold0..4.npz (the standing second-look side-view corners, out of fold, folds 0-4)"
    line = "mean corner miss, side view, 2,000 BUU patients out of fold"
    for key, m, name in (("verified400", ver, "the 400 verified patients"), ("rest", ~ver, "patients 401-2000")):
        lo, hi = boot_mean(miss[m])
        out.append(row("side-view corner reader", line, "mean corner miss (px)", False, miss.mean(), len(ids),
                       name, key, int(m.sum()), miss[m].mean(), lo, hi, src))
    lo, hi = boot_mean(miss)
    out.insert(0, row("side-view corner reader", line, "mean corner miss (px)", False, miss.mean(), len(ids),
                     "all 2,000 patients", "all", len(ids), miss.mean(), lo, hi, src))

    # vertebrae found, front (v10) and side (v7): the box round each vertebra's four predicted corners
    for view, version in (("AP", 10), (VIEW, 7)):
        ids, pred, truth = corners_oof(view, version)
        ver = verified_mask(ids)
        src = "work/eval/spine_xray/corners-v%d/%s-fold0..4.npz (out-of-fold corners, folds 0-4)" % (version, view)
        u = _vertebra_iou(pred, truth)
        a = 100.0 * (u >= 0.5).mean(axis=1)
        b = 100.0 * np.mean([(u >= t).mean(axis=1) for t in TS], axis=0)
        for metric, vals, hib in (("vertebrae found at IoU 0.5 (%)", a, True),
                                  ("vertebrae found, mean over IoU 0.50-0.95 (%)", b, True)):
            line = "%s view: lumbar vertebrae found" % view
            for key, m, name in (("verified400", ver, "the 400 verified patients"),
                                 ("rest", ~ver, "patients 401-2000")):
                lo, hi = boot_mean(vals[m])
                out.append(row("corner reader as vertebra finder", line, metric, hib, vals.mean(), len(ids),
                               name, key, int(m.sum()), vals[m].mean(), lo, hi, src))
            lo, hi = boot_mean(vals)
            out.insert(len(out) - 2, row("corner reader as vertebra finder", line, metric, hib, vals.mean(),
                                         len(ids), "all 2,000 patients", "all", len(ids), vals.mean(), lo, hi, src))
    return out


def _vertebra_iou(pred, truth):
    """IoU of the box round each vertebra's four predicted vs drawn corners, (N, 5), as vertebra_boxes.py."""
    def boxes(p):
        p = np.asarray(p, np.float64)[:, :20, :].reshape(len(p), 5, 4, 2)
        return np.concatenate([p.min(axis=2), p.max(axis=2)], axis=-1)
    a, b = boxes(pred), boxes(truth)
    w = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0.0, None)
    h = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0.0, None)
    inter = w * h
    union = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1]) + (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1]) - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1.0), 0.0)


# --- the slip call: corner geometry on the close-look (v2) corners, as slip.py reads it ---------------------------

def slips(pts):
    pts = np.asarray(pts, np.float64)
    out = np.zeros((len(pts), 5))
    for i in range(5):
        a, p = pts[:, 2 * (2 * i + 2)], pts[:, 2 * (2 * i + 2) + 1]
        q = pts[:, 2 * (2 * i + 1) + 1]
        ap = a - p
        out[:, i] = ((q - p) * ap).sum(-1) / np.maximum((ap * ap).sum(-1), 1e-9)
    return out


def amended(sl, fold):
    out = np.zeros(len(sl))
    for k in sorted(set(fold.tolist())):
        te = fold == k
        out[te] = np.abs(sl[te] - np.median(sl[~te], axis=0)).max(axis=1)
    return out


def youden(score, truth):
    s, t = np.asarray(score, float), np.asarray(truth, int)
    pos, neg = max(int(t.sum()), 1), max(int((1 - t).sum()), 1)
    best, at = -2.0, float(np.median(s))
    for c in np.unique(s):
        y = s >= c
        j = (y & (t == 1)).sum() / pos + ((~y) & (t == 0)).sum() / neg - 1.0
        if j > best:
            best, at = j, float(c)
    return at


def slip_rows():
    ids, _, classes = buu.annotations(VIEW)                       # the merged (corrected) slip labels
    fold_all, label_all = buu.folds_of(ids), buu.slip_label(classes)
    level_all = np.isin(classes[:, 1:10:2], buu.SLIP_CLASSES).astype(int)
    r_ids, pred, _ = corners_oof(VIEW, 2)
    where = {int(i): n for n, i in enumerate(ids)}
    keep = np.array(sorted(where[int(i)] for i in r_ids))
    order = {int(i): n for n, i in enumerate(r_ids)}
    pts = pred[[order[int(i)] for i in ids[keep]]]
    pid, fold, label = ids[keep], fold_all[keep], label_all[keep]
    ver = verified_mask(pid)
    sl = slips(pts)
    score = amended(sl, fold)
    call = np.zeros(len(pid), bool)
    for k in sorted(set(fold.tolist())):
        tr, te = fold != k, fold == k
        call[te] = score[te] >= youden(score[tr], label[tr])
    correct = (call == label.astype(bool)).astype(float)
    src = ("work/eval/spine_xray/corners-v2/LA-fold0..4.npz (the close-look corners the slip line is scored on, "
           "out of fold) read as slip.py --version 2 reads them (amended Meyerding score, Youden threshold per fold)")
    out = []
    for metric, vals, hib in (("accuracy", correct, True), ("AUROC (amended score)", score, True)):
        line = "slipped vertebra called right, side view, 2,000 BUU patients out of fold"
        if metric == "accuracy":
            overall, (lo, hi) = vals.mean(), boot_mean(vals)
        else:
            overall, (lo, hi) = auroc(vals, label), boot_auroc(vals, label)
        out.append(row("slip call from corner geometry", line, metric, hib, overall, len(pid),
                       "all 2,000 patients", "all", len(pid), overall, lo, hi, src))
        for key, m, name in (("verified400", ver, "the 400 verified patients"), ("rest", ~ver, "patients 401-2000")):
            if metric == "accuracy":
                v, (s_lo, s_hi) = vals[m].mean(), boot_mean(vals[m])
            else:
                v, (s_lo, s_hi) = auroc(vals[m], label[m]), boot_auroc(vals[m], label[m])
            out.append(row("slip call from corner geometry", line, metric, hib, overall, len(pid),
                           name, key, int(m.sum()), v, s_lo, s_hi, src))
    # per slip level: the AUROC of that level's |slip| against the level's marks
    line = "slipped vertebra per level: AUROC of the level's slip score against the level's marks"
    for i, name in enumerate(LEVELS):
        lv, sc = level_all[keep][:, i], np.abs(sl[:, i])
        pos = int(lv.sum())
        if pos < 5:
            continue
        overall = auroc(sc, lv)
        lo, hi = boot_auroc(sc, lv)
        out.append(row("slip call from corner geometry", line, "AUROC", True, overall, len(pid),
                       "%s, all 2,000 patients" % name, "level_%s_all" % name.replace("/", ""), len(pid), overall,
                       lo, hi, src + "; %d marked lines" % pos))
        mv = ver
        lvm = lv[mv]
        if int(lvm.sum()) < 5:
            continue
        v = auroc(sc[mv], lvm)
        s_lo, s_hi = boot_auroc(sc[mv], lvm)
        out.append(row("slip call from corner geometry", line, "AUROC", True, overall, len(pid),
                       "%s, the 400 verified patients" % name, "level_%s_v400" % name.replace("/", ""),
                       int(mv.sum()), v, s_lo, s_hi, src + "; %d marked lines on the verified 400" % int(lvm.sum())))
    return out


def rows():
    return landmark_rows() + buu_rows() + slip_rows()


def main():
    out = rows()
    cols = ("reader", "line", "metric", "site", "n", "value", "lo", "hi", "overall")
    w = {c: max(len(c), *(len("%s" % r[c]) for r in out)) for c in cols}
    print(" | ".join(c.ljust(w[c]) for c in cols))
    for r in out:
        print(" | ".join(("%s" % r[c]).ljust(w[c]) if c in ("reader", "line", "metric", "site")
                         else ("%d" % r[c] if c == "n" else "%.3f" % r[c]).rjust(w[c]) for c in cols))
    return out


if __name__ == "__main__":
    main()