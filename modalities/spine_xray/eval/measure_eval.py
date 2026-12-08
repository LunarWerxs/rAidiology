"""How close the corner reader's lumbar measurements come to the same measurements on the drawn corners.

Phase 1a of the radiograph measurement line (docs/research/mensuration-proposal-2026-11-05.md in the CrAInium).
The measurements and their definitions are modalities/spine_xray/measure.py's, fixed before this was run.

Dataset: Klinwichit P, et al. BUU-LSPINE: A Thai Open Lumbar Spine Dataset for Spondylolisthesis Detection.
Applied Sciences 2023;13(15):8646 (LICENSING.md, BUU-LSPINE row).

What is scored. Each patient's side-view corners from corners.py's held-out predictions (fold k read by a net
that never saw fold k), against the corners BUU's annotators drew. Truth is therefore the drawer's measurement,
not a radiologist's own: the score says how closely the reader reproduces the person who drew the points.

For each measurement: the mean absolute error over patients (a per-level measurement is averaged over its five
levels first, so a patient counts once), with a patient-bootstrap 95% interval (1000 resamples, seed 0, one
draw shared by every number), and the share of patients within a set distance (angles 2, 5 and 10 degrees;
ratios 0.02, 0.05 and 0.10). No tolerance is a clinical bar yet: each gets one only from a cited source.

Two baselines, both from corners.py's own outputs or the training folds alone:
- mean shape: corners.py's `base`, the training folds' mean shape placed by their mean size and centre;
- mean value: for held-out fold k, the mean of that measurement over the drawn corners of the other folds.
The bar, the repo's rule: the model's error below the better baseline's, with the paired interval of the
difference (model minus baseline) entirely below zero. A measurement that clears it prints BEATS.

Usage: python measure_eval.py --version N [--version M ...] [--folds all]
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
from core import ledger  # noqa: E402
import buu  # noqa: E402
import measure  # noqa: E402

BOOT = 1000
BOOT_SEED = 0
VIEW = "LA"
# key, kind, within-distances
KEYS = [("lordosis", "angle"), ("sacral_slope", "angle"), ("disc_angle", "angle"),
        ("slip", "ratio"), ("disc_index", "ratio"), ("wedge", "ratio")]
WITHIN = {"angle": (2.0, 5.0, 10.0), "ratio": (0.02, 0.05, 0.10)}


def per_patient_error(a, b):
    e = np.abs(np.asarray(a, float) - np.asarray(b, float))
    return e.mean(axis=1) if e.ndim == 2 else e


def mean_value_baseline(truth, fold):
    out = np.zeros_like(truth, dtype=float)
    for k in sorted(set(fold.tolist())):
        te = fold == k
        out[te] = truth[~te].mean(axis=0)
    return out


def load(version, folds):
    import corners
    r = corners.load_oof(VIEW, version, folds)
    ids, _, _ = buu.annotations(VIEW)
    fold_all = buu.folds_of(ids)
    where = {int(i): n for n, i in enumerate(ids)}
    order = np.argsort(r["ids"])
    pid = r["ids"][order]
    fold = fold_all[[where[int(i)] for i in pid]]
    return pid, fold, r["pred"][order], r["truth"][order], r["base"][order]


def score(version, folds):
    t0 = time.time()
    pid, fold, pred, truth, base = load(version, folds)
    mp, mt, mb = measure.side(pred), measure.side(truth), measure.side(base)
    idx = np.random.default_rng(BOOT_SEED).integers(0, len(pid), (BOOT, len(pid)))
    print("corners v%d, side view, out of fold: %d patients in folds %s" %
          (version, len(pid), ",".join(map(str, sorted(set(fold.tolist()))))))
    print("%-13s %-28s %-28s %-28s %-30s %s" % ("measurement", "model MAE (95% CI)", "mean-shape MAE",
                                              "mean-value MAE", "model - better baseline", "within"))
    numbers, beats = {}, []
    for key, kind in KEYS:
        em = per_patient_error(mp[key], mt[key])
        es = per_patient_error(mb[key], mt[key])
        ev = per_patient_error(mean_value_baseline(mt[key], fold), mt[key])
        better = es if es.mean() <= ev.mean() else ev
        which = "shape" if better is es else "value"
        bm, bs, bv = em[idx].mean(1), es[idx].mean(1), ev[idx].mean(1)
        diff = bm - better[idx].mean(1)
        lo, hi = np.percentile(diff, [2.5, 97.5])
        win = " ".join("%g:%.0f%%" % (w, 100 * (em <= w).mean()) for w in WITHIN[kind])
        ok = bool(hi < 0)
        beats.append((key, ok))
        unit = "°" if kind == "angle" else ""
        print("%-13s %-28s %-28s %-28s %-30s %s%s" % (
            key, "%.3f%s (%.3f to %.3f)" % (em.mean(), unit, *np.percentile(bm, [2.5, 97.5])),
            "%.3f (%.3f to %.3f)" % (es.mean(), *np.percentile(bs, [2.5, 97.5])),
            "%.3f (%.3f to %.3f)" % (ev.mean(), *np.percentile(bv, [2.5, 97.5])),
            "%+.3f (%+.3f to %+.3f) vs %s" % (em.mean() - better.mean(), lo, hi, which), win,
            "  BEATS" if ok else ""))
        numbers.update({"%s_mae" % key: (float(em.mean()), "deg" if kind == "angle" else ""),
                        "%s_mae_low" % key: (float(np.percentile(bm, 2.5)), ""),
                        "%s_mae_high" % key: (float(np.percentile(bm, 97.5)), ""),
                        "%s_mae_shape_baseline" % key: (float(es.mean()), ""),
                        "%s_mae_value_baseline" % key: (float(ev.mean()), ""),
                        "%s_diff_low" % key: (float(lo), ""), "%s_diff_high" % key: (float(hi), ""),
                        "%s_beats" % key: (float(ok), "")})
    # The drawn corners' own spread, for scale: what the measurements look like on BUU's annotations.
    print("on the drawn corners: lordosis median %.1f° (IQR %.1f to %.1f), sacral slope median %.1f°, "
          "L5/S1 disc angle median %.1f°, wedge L1 median %.3f" % (
              np.median(mt["lordosis"]), *np.percentile(mt["lordosis"], [25, 75]), np.median(mt["sacral_slope"]),
              np.median(mt["disc_angle"][:, 4]), np.median(mt["wedge"][:, 0])))
    g = measure.genant_provisional(mt["wedge"])
    print("provisional Genant grade (front height loss alone, no reader grades to check it): grade 1+ on %.1f%% of "
          "drawn vertebrae, model agrees on the grade for %.1f%%" % (
              100 * (g > 0).mean(), 100 * (measure.genant_provisional(mp["wedge"]) == g).mean()))
    n_beat = sum(ok for _, ok in beats)
    print("Verdict (each measurement against the better baseline, interval of the difference below zero): "
          "%d of %d BEAT: %s" % (n_beat, len(beats), ", ".join(k for k, ok in beats if ok) or "none"))
    numbers["patients"] = (len(pid), "count")
    numbers["measurements_beating"] = (n_beat, "count")
    ledger.write("experiment", "spine xray measurements: corners v%d out of fold vs drawn corners" % version,
                 time.time() - t0, numbers,
                 settings={"source": "corners v%d" % version, "folds": ",".join(map(str, sorted(set(fold.tolist())))),
                           "bar": "MAE below the better baseline, paired 95% CI of the difference below zero"},
                 note="modalities/spine_xray/eval/measure_eval.py; BUU-LSPINE (Klinwichit et al., Applied Sciences "
                      "2023;13(15):8646)")


def main():
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--version", type=int, action="append", required=True, help="corners.py side-view version")
    ap.add_argument("--folds", default="all")
    a = ap.parse_args()
    import corners
    folds = corners.parse_folds(a.folds)
    for v in a.version:
        score(v, folds)
        print()


if __name__ == "__main__":
    main()
