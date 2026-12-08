"""Slip line, rebuilt once on the corrected labels (ideas 148 and 148b, processor only).

Dataset: Klinwichit P, et al. BUU-LSPINE: A Thai Open Lumbar Spine Dataset for Spondylolisthesis
Detection. Applied Sciences 2023;13(15):8646 (LICENSING.md, BUU-LSPINE row). The owners' EULA: cite the
dataset whenever results that used it are presented, never identify or contact the patients, no
endorsement by Burapha University; per the owner's rulings, no paid labelling and no contact with doctors.
Bar and predictions: docs/efficiency/README.md in the CrAInium, "Spine X-ray: the slip line re-scored on corrected
labels" (idea 148 and 148b, written 2026-10-13 02:31, before any code); docs/DISTRUST.md in the CrAInium row 27.

Why. The standing line (slip.py on corners v2, Youden's cut on the set's own labels) reads 75.5 accuracy
on the 2,000 patients against the paper's 92.3: the cut was chosen for sensitivity plus specificity, and
the labels miss about 148 hidden slips (slip_relabel.py). The processor probe of 2026-10-12
(work/round-2026-10-12/slip_probe.py and slip_probe2.py, run before this bar, so the reads below are
measured, not predicted) re-chooses the cut for ACCURACY (the paper's measure) on the GEOMETRIC labels of
the other folds only, and scores the 400 verified patients only: v2's corners 87.3 (83.7 to 90.5), v1
90.0, v20 91.5, the drawn corners 92.7.

What this runs. The STANDING corners are the version the slip line is read on today (slip.py --version 2, the second-look
corners: VS_DOCTORS row 125 "on the second-look corners" 75.5 / AUROC 0.83, the ledger's corners v2 row):
**the standing corners are never chosen by slip accuracy**, so this run cannot pick v20 after the probe
read 91.5 on it -- that would be selection. The processor runs this command ONCE, on that version
(minutes, no card); --corners-version reads another one only for a look beside it. Scored only on the 400 verified patients
(buu.verified_ids; 59 slipped, merged in by buu.annotations('LA')):

(a) for each held-out fold k, the per-patient cut learned on the other folds' GEOMETRIC labels
    (slip_relabel.relabel on the verified patients of the other folds only -- slip_probe2.py's lab_k),
    chosen for accuracy (acc_cut below), applied to slip.amended(slip.slips(corners)) of fold k: accuracy,
    sensitivity, specificity, a 1000-resample patient bootstrap 95% interval (seed 0, as slip_probe2's),
    and per level (the level's amended slip against the level's own marks, as slip.py reads them).

(b) 148b, the learned call: slip_learned's per-level features and classifier, trained per fold on the
    other folds' geometric PER-LEVEL labels. slip_relabel's CSV has no per-level output (its rows are per
    patient), so the per-level labels are DERIVED the same way relabel derives patient labels: for each
    level, slip_relabel's logistic regression on (that level's amended slip, that level's signature)
    fitted on the verified patients of the OTHER folds only against the merged level marks, its cut chosen
    for accuracy on those same patients, the level called where the probability crosses it. The patient
    call is the largest level probability, its cut chosen for accuracy on the training folds' geometric
    patient labels, scored the same way on the same 400.

(c) (b) minus (a), paired by patient (one resample carries both), 95% interval: the BETTER question of
    148b (BETTER needs the interval wholly above 0). The bar's kill line: the standing corners' (a)
    accuracy under 0.85 KILLS the slip line; it does not touch the corner line. Accuracy against
    slip.PAPER_ACCURACY (92.3) and against a reader that never calls a slip are context only.

Writes work/eval/spine_xray/slip-rebuild-v<V>.json and one ledger row the way slip.write_row records a
slip read (one experiment row, a settings dict, the dataset's note; the exact function does not fit this
run's numbers, so the shape is reused, not imported).

Usage: python slip_rebuild.py [--corners-version N]    the standing corners' version by default
       python slip_rebuild.py --selftest               synthetic corners, no data
"""
import argparse
import contextlib
import io
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
from core import ledger, paths  # noqa: E402
import buu  # noqa: E402
import corners  # noqa: E402
import slip  # noqa: E402
import slip_learned as sl  # noqa: E402
import slip_relabel as sr  # noqa: E402

VIEW = slip.VIEW
BOOT = slip.BOOT                      # 1000 resamples
BOOT_SEED = slip.BOOT_SEED            # seed 0, as the probe's
PRECISION = 0.80                      # the relabelling's precision bar, as slip_relabel.run defaults it
PAPER_ACCURACY = slip.PAPER_ACCURACY  # the paper's 0.923, context only
LEVELS = slip.LEVELS
STANDING = 2                          # the standing corners: the slip line's own (slip.py --version 2, the
                                      # second-look corners), never chosen by slip accuracy
STOP_UNDER = 0.85                     # the bar's kill line: the standing corners' (a) accuracy under this
# Kept also needs (a) over the never-call score on the same patients: on the 400, 341 are normal, so a reader that
# never calls a slip reads 85.25, over the bar's 85 (DISTRUST 110, found 2026-10-13 03:38 by idea 148's run).
CITATION = ("modalities/spine_xray/eval/slip_rebuild.py; BUU-LSPINE (Klinwichit et al., "
            "Applied Sciences 2023;13(15):8646)")


def acc_cut(score, y):
    """The cut (score >= cut calls a slip) with the best accuracy, ties to the lowest value
    (slip_probe.py's acc_cut, measured 2026-10-12)."""
    s, t = np.asarray(score, float), np.asarray(y, int)
    best, at = -1.0, float(np.max(s))
    for c in np.unique(s):
        a = ((s >= c) == (t == 1)).mean()
        if a > best:
            best, at = a, float(c)
    return at


def lab_k(ids, sl_drawn, own, merged, ver, fold):
    """{fold k: the other folds' geometric patient labels}, each from slip_relabel's own rule run on the
    verified patients of the other folds only (slip_probe2.py's lab_k, COLUMNS' new_label)."""
    out = {}
    for k in range(buu.FOLDS):
        with contextlib.redirect_stdout(io.StringIO()):
            rows_k, _s = sr.relabel(ids, sl_drawn, own, merged, ver & (fold != k), PRECISION)
        out[k] = np.array([int(r["new_label"]) for r in rows_k])
    return out


def geo_level_shapes(sl_drawn, own):
    """The per-level rules' inputs: (n, 5) each level's amended slip (that level's median over the set's
    own normals taken off, as slip_relabel.geo_score takes the patient's largest) and (n, 5) the posture
    signature on that level's own lower-edge row (1 where the set's own mark there is a class 9 or 10)."""
    normal = buu.slip_label(own) == 0
    rows = [r for r in buu.SLIP_ROWS if r < own.shape[1]]
    if len(rows) != 5:
        raise SystemExit("own classes carry %d lower-edge rows, wants 5" % len(rows))
    return (np.abs(sl_drawn - np.median(sl_drawn[normal], axis=0)),
            np.isin(own[:, rows], sr.POSTURE).astype(np.int64))


def derived_level_labels(merged_level, ver, fold, lvl_score, sig):
    """{fold k: (n, 5)} the geometric PER-LEVEL labels, derived the way slip_relabel derives patient
    labels: one logistic regression on (level's amended slip, level's signature) per level, fitted on the
    verified patients of the OTHER folds only against the merged level marks, its cut chosen for accuracy
    on those same patients, the level called where the probability crosses the cut. Every held-out fold's
    patients (verified or not) are out of their own fold's fits."""
    out = {}
    for k in range(buu.FOLDS):
        sel = ver & (fold != k)
        marks = []
        for i in range(5):
            x = sr.features(lvl_score[:, i], sig[:, i])
            y = merged_level[sel, i]
            m = sr.fit(x[sel], y)
            cut = acc_cut(m.predict_proba(x[sel])[:, 1], y)
            marks.append(m.predict_proba(x)[:, 1] >= cut)
        out[k] = np.stack(marks, axis=1).astype(np.int64)
    return out


def readers(pts, fold, labs, lvls, folds):
    """(a) and (b) on these corners: (score_a, call_a, cuts_a, prob_b, call_b, cuts_b). (a)'s amended score
    with a call out of fold at each fold's accuracy cut on the other folds' geometric patient labels; (b)'s
    per-level probabilities, each fold's classifier fit on the other folds' (base, level labels) and its
    largest level probability crossed at that fold's cut on the same patient labels."""
    score_a = slip.amended(slip.slips(pts), fold)
    base = sl.features(pts)
    call_a, cuts_a = np.zeros(len(pts), bool), {}
    prob, call_b, cuts_b = np.zeros((len(pts), sl.N_LEVELS)), np.zeros(len(pts), bool), {}
    for k in folds:
        tr, te = fold != k, fold == k
        cuts_a[k] = acc_cut(score_a[tr], labs[k][tr])
        call_a[te] = score_a[te] >= cuts_a[k]
        prob_k = sl.fit(base[tr], lvls[k][tr])(base)
        pat_k = prob_k.max(axis=1)
        cuts_b[k] = acc_cut(pat_k[tr], labs[k][tr])
        prob[te], call_b[te] = prob_k[te], pat_k[te] >= cuts_b[k]
    return score_a, call_a, cuts_a, prob, call_b, cuts_b


def level_amended(sl, fold):
    """(n, 5) each level's slip minus that level's median over the OTHER folds' patients, absolute: slip.amended
    before it takes the patient's largest, so (a)'s score has a per-level AUROC beside (b)'s probabilities."""
    out = np.zeros(sl.shape)
    for k in sorted(set(fold.tolist())):
        te = fold == k
        out[te] = np.abs(sl[te] - np.median(sl[~te], axis=0))
    return out


def boot_rates(call, truth, idx):
    """(acc, sens, spec), each (BOOT,): the resamples' rates."""
    vals = np.array([slip.rates(call[r], truth[r]) for r in idx])
    return vals[:, 0], vals[:, 1], vals[:, 2]


def judge(numbers, call, truth, idx, level_score=None, level_truth=None):
    """One reader's numbers on the 400 verified patients: the point rates with their 95%
    patient-bootstrap intervals, the never-call accuracy beside them, per level the marks and (when a
    level score is given) its AUROC."""
    acc, sens, spec = slip.rates(call, truth)
    accs, senss, specs = boot_rates(call, truth, idx)
    ac, se, sp = (np.percentile(v, [2.5, 97.5]) for v in (accs, senss, specs))
    numbers.update({"accuracy": (acc, ""), "accuracy_low": (ac[0], ""), "accuracy_high": (ac[1], ""),
                    "sensitivity": (sens, ""), "sensitivity_low": (se[0], ""), "sensitivity_high": (se[1], ""),
                    "specificity": (spec, ""), "specificity_low": (sp[0], ""), "specificity_high": (sp[1], ""),
                    "patients_verified400": (int(len(truth)), "count"),
                    "patients_with_slip_verified400": (int(truth.sum()), "count"),
                    "never_call": (1.0 - truth.mean(), "")})
    if level_score is not None:
        for i, name in enumerate(LEVELS):
            pos = int(level_truth[:, i].sum())
            lv = slip.auroc(level_score[:, i], level_truth[:, i]) if pos >= 5 else float("nan")
            numbers["auroc_level%d_verified400" % (i + 1)] = (lv, "")
            numbers["marks_level%d_verified400" % (i + 1)] = (pos, "count")
    return numbers


def as_float(numbers):
    """The ledger's numbers carry plain floats, never numpy's."""
    return {k: (float(v), u) for k, (v, u) in numbers.items()}


def boot_diff(accs_a, accs_b, idx):
    """(c)'s paired accuracy differences on the same resamples, then their 95% interval."""
    d = accs_b - accs_a
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def boot_draws(m):
    """(BOOT, m) row indices over the m verified patients, one draw set for both readers and the paired
    difference (seed 0, as slip_probe2.py's RandomState(0) draws 1000)."""
    return np.random.default_rng(BOOT_SEED).integers(0, m, (BOOT, m))


def write_row(version, t0, fold, numbers, kept, better, cuts_a, cuts_b, folds):
    """One experiment row, the way slip.write_row records a slip read on its corners (its exact signature
    carries this run's two readers and the two verdicts instead of one AUROC bar)."""
    numbers = as_float({**numbers, "b_minus_a": (better[0], ""), "b_minus_a_low": (better[1], ""),
                        "b_minus_a_high": (better[2], "")})
    settings = {"source": "corners v%d" % version, "folds": ",".join(map(str, sorted(folds))),
                "cut_a": "accuracy cut, geometric labels of the other folds (slip_relabel's lab_k)",
                "cut_b": "largest level probability, accuracy cut (slip_learned's classifier)",
                "labels": "corrected: merged inside the 400 verified, geometric outside",
                "cut_a_per_fold": {str(k): float(c) for k, c in sorted(cuts_a.items())},
                "cut_b_per_fold": {str(k): float(c) for k, c in sorted(cuts_b.items())},
                "verdict_a": kept, "verdict_b_minus_a": better[3]}
    name = ("spine xray slips rebuilt on the corrected labels: corners v%d out of fold, (a) accuracy cut "
            "on the geometric labels, (b) learned per level" % version)
    return ledger.write("experiment", name, time.time() - t0, numbers, settings=settings, note=CITATION)


# --- the run ------------------------------------------------------------------------------------------

def run(version, folds, json_only=False):
    """The whole read on one corners version: (a), (b), (c) on the 400 verified, the JSON, the prints."""
    t0 = time.time()
    ids, truth_pts, merged = buu.annotations(VIEW)
    _i, _p, own = buu.annotations(VIEW, merged=False)
    r = corners.load_oof(VIEW, version, folds)
    order = {int(i): n for n, i in enumerate(r["ids"])}
    pts = r["pred"][[order[int(i)] for i in ids]].astype(np.float64)    # row j is patient ids[j], as slip_probe2.py takes it
    fold, label, merged_level = buu.folds_of(ids), buu.slip_label(merged), np.isin(
        merged[:, 1:10:2], buu.SLIP_CLASSES).astype(int)
    ver = np.isin(ids, sorted(buu.verified_ids()))

    sl_drawn = slip.slips(truth_pts)           # the drawn corners' slips, the relabel's input
    labs = lab_k(ids, sl_drawn, own, merged, ver, fold)
    lvl_score, sig = geo_level_shapes(sl_drawn, own)
    lvls = derived_level_labels(merged_level, ver, fold, lvl_score, sig)
    score_a, call_a, cuts_a, prob, call_b, cuts_b = readers(pts, fold, labs, lvls, folds)
    idx_v = boot_draws(int(ver.sum()))

    y, ca, cb = label[ver], call_a[ver], call_b[ver]
    num_a = judge({}, ca, y, idx_v, level_amended(slip.slips(pts), fold)[ver], merged_level[ver])
    num_b = judge({}, cb, y, idx_v, prob[ver], merged_level[ver])
    accs_a = np.array([slip.rates(ca[rr], y[rr])[0] for rr in idx_v])
    accs_b = np.array([slip.rates(cb[rr], y[rr])[0] for rr in idx_v])
    dmean, dlo, dhi = boot_diff(accs_a, accs_b, idx_v)
    better = "BETTER" if dlo > 0 else "WORSE" if dhi < 0 else "INCONCLUSIVE"
    kept_a = "KEPT" if num_a["accuracy"][0] >= max(STOP_UNDER, num_a["never_call"][0]) else "NOT KEPT"

    full = {"version": version, "folds": list(folds), "view": VIEW,
            "a": {k: (float(v) if v == v else None) for k, (v, _u) in num_a.items()},
            "b": {k: (float(v) if v == v else None) for k, (v, _u) in num_b.items()},
            "c": {"b_minus_a": dmean, "b_minus_a_low": dlo, "b_minus_a_high": dhi, "verdict": better},
            "cuts_a": {str(k): c for k, c in sorted(cuts_a.items())},
            "cuts_b": {str(k): c for k, c in sorted(cuts_b.items())},
            "kill_line_under": STOP_UNDER, "accuracy_a_verdict": kept_a,
            "boot": BOOT, "boot_seed": BOOT_SEED}
    d = os.path.join(paths.WORK, "eval", "spine_xray")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "slip-rebuild-v%d.json" % version)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(full, f, indent=1)
    print(json.dumps(full, indent=1))
    return full, num_a, num_b, (dmean, dlo, dhi, better), kept_a, cuts_a, cuts_b, fold, p, t0


def selftest():
    """Synthetic corner geometry and labels where the right cut is known, no data, seconds. Runs the probe's
    whole path (lab_k, derived_level_labels, readers) and asserts the cross-fitting never lets a held-out
    verified patient's own label choose its fold's cut, and that the patient bootstrap brackets the point."""
    rng = np.random.RandomState(11)
    n = 500
    ids = np.arange(1, n + 1)
    fold = np.arange(n) % buu.FOLDS
    ver = np.zeros(n, bool)
    ver[:250] = True
    # drawn corners: straight spines, each slipped patient shifting one vertebra so one level's slip is clear
    slipped = (np.arange(n) % 7 == 0) | (np.arange(n) % 11 == 0)
    sl_lev = rng.permutation(n) % 5                             # which level each slipped patient slips (fold-independent)
    pts = np.stack([sr._spine() if not s else sr._spine((sl_lev[i], 20.0 if i % 7 == 0 else -20.0))
                    for i, s in enumerate(slipped)])
    sl_drawn = slip.slips(pts)
    assert (np.abs(sl_drawn[np.arange(n), sl_lev]) > 0.15).sum() >= 10, "the synthetic slips must be clear"
    own = np.zeros((n, 11), np.int64)
    merged = own.copy()
    rows = np.array([buu.SLIP_ROWS[l] for l in sl_lev])
    merged[ver & slipped, rows[ver & slipped]] = 3             # class 3 on the slipped level's lower-edge row
    merged_level = np.isin(merged[:, 1:10:2], buu.SLIP_CLASSES).astype(int)
    label = buu.slip_label(merged)
    labs = lab_k(ids, sl_drawn, own, merged, ver, fold)
    lvl_score, sig = geo_level_shapes(sl_drawn, own)
    lvls = derived_level_labels(merged_level, ver, fold, lvl_score, sig)
    score_a, call_a, cuts_a, prob, call_b, cuts_b = readers(pts, fold, labs, lvls, list(range(buu.FOLDS)))
    for k in range(buu.FOLDS):
        tr, te = fold != k, fold == k
        # (a): the cut for fold k is the accuracy cut on the OTHER folds' geometric labels and their scores only
        assert cuts_a[k] == acc_cut(score_a[tr], labs[k][tr]), "fold %d's (a) cut moved off the training folds" % k
        # (b): the held-out fold's probabilities and cut come from a classifier trained on the other folds only
        base = sl.features(pts)
        prob_k = sl.fit(base[tr], lvls[k][tr])(base)
        assert np.allclose(prob[te], prob_k[te]) and cuts_b[k] == acc_cut(prob_k[tr].max(axis=1), labs[k][tr])
        # a held-out verified patient's own label never chose its fold's cut: flipping those marks (which a
        # leaking fit would have seen) leaves the training folds' cut and held-out probabilities unchanged
        bada = labs[k].copy()
        bada[te] = 1 - labs[k][te]
        assert cuts_a[k] == acc_cut(score_a[tr], bada[tr]), "fold %d's (a) cut saw its own patients" % k
        badl = lvls[k].copy()
        badl[te] = 1 - lvls[k][te]
        assert np.allclose(sl.fit(base[tr], badl[tr])(base)[te], prob[te]), "fold %d's (b) net saw its own marks" % k
    # acc_cut finds the known best accuracy: a separable score's cut is exact
    s = np.concatenate([np.full(50, 0.9), np.full(50, 0.1)])
    y = np.concatenate([np.ones(50, int), np.zeros(50, int)])
    assert ((s >= acc_cut(s, y)) == (y == 1)).mean() == 1.0, "acc_cut missed the known best cut"
    idx_v = boot_draws(int(ver.sum()))
    ca = call_a[ver]
    acc, _, _ = slip.rates(ca, label[ver])
    accs = np.array([slip.rates(ca[rr], label[ver][rr])[0] for rr in idx_v])
    lo, hi = np.percentile(accs, [2.5, 97.5])
    assert lo <= acc <= hi, "the bootstrap interval does not bracket the point accuracy"
    assert len(idx_v) == BOOT and idx_v.dtype.kind == "i"
    print("slip_rebuild selftest OK")


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--corners-version", type=int, default=STANDING,
                    help="the standing corners by default (corners v%d, the slip line's own, never chosen "
                         "by slip accuracy)" % STANDING)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    full, num_a, num_b, better, kept_a, cuts_a, cuts_b, fold, path, t0 = run(a.corners_version,
                                                                             list(range(buu.FOLDS)))
    numbers = {}
    for tag, nums in (("a", num_a), ("b", num_b)):
        for k, (v, u) in nums.items():
            numbers["%s_%s" % (tag, k)] = (v, u)
    write_row(a.corners_version, t0, fold, numbers, kept_a, better, cuts_a, cuts_b, sorted(set(fold.tolist())))
    print("JSON %s" % path)
    print("kill line (the standing corners' (a) accuracy under %.2f, or under never calling a slip, %.4f): %s at %.4f"
          % (STOP_UNDER, num_a["never_call"][0], kept_a, num_a["accuracy"][0]))


if __name__ == "__main__":
    main()
