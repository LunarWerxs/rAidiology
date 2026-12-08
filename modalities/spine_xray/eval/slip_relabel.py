"""BUU-LSPINE's hidden slips, found again from the hand-drawn corners (DISTRUST row 27).

Dataset: Klinwichit P, et al. BUU-LSPINE: A Thai Open Lumbar Spine Dataset for Spondylolisthesis
Detection. Applied Sciences 2023;13(15):8646 (LICENSING.md, BUU-LSPINE row); cite it in every report that uses it.

Why. In the 2,000-patient side-view set, posture marks (class 9 flexion, 10 extension) and some 0s overwrote the
slip classes 3 and 4 on the lower-edge rows. For the first 400 patients the 400-patient diagnosis release puts them
back (`buu.annotations('LA')`, merged): 59 of the 400 slipped, and the set alone calls 49 of them normal. For ids 401
to 2000 there is no second source, and the audit estimated about 70 to 85 more slipped patients there labelled
normal. Every slip reader is graded against those labels, so a hidden slip the reader finds counts against it.

What it does. Each patient's slip at each level is measured on the DRAWN corners (`slip.slips`, a Meyerding share
of the endplate). The geometric score is slip.py's amended one with the medians fixed: each level's slip minus that
level's median over the patients the set itself labels normal, then the largest absolute value over the five
levels. The overwrite signature is a class 9 or 10 mark on a lower-edge row (`buu.SLIP_ROWS`), where a slip class
would sit. The rule is a logistic regression on the two (the score and the signature), written down before it was
run; the score alone is printed beside it as context.

How it is judged. Only on the 400 verified patients, and only among those the SET ALONE labels normal, since that is
where a hidden slip hides: the truth there is the merged label. AUROC is out of fold (five folds of those patients,
seed 0). The rule's cut is the lowest one whose precision is at least --precision (default 0.80) on the folds it was
chosen on, applied to the held-out fold, so no patient's call comes from a cut chosen on that patient; its out-of-
fold precision and recall get 95% patient-bootstrap intervals (1000 resamples, seed 0).

What it changes. Nothing that exists. The rule fitted on all of those verified patients is applied to the patients
outside the 400 that the set labels normal; it writes <WORK>/eval/spine_xray/slip_labels_geo_v1.csv (id, set_label,
verified, merged_label, geo_score, signature, flipped, new_label, source in {verified, geo, set}) and a .json summary
beside it. The flips, the true slips expected among them (flips x precision) and the hidden slips estimated
(expected true slips / recall) are printed against DISTRUST's 70 to 85. buu.py's labels and every version's labels
stay as they are: a label change applies only to versions trained after it, by an opt-in later.

Usage: python slip_relabel.py run [--precision P]
       python slip_relabel.py selftest
"""
import argparse
import csv
import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
from core import paths  # noqa: E402
import buu  # noqa: E402
import slip  # noqa: E402

FOLDS = 5
SEED = 0
BOOT = 1000
POSTURE = (9, 10)                    # the posture classes that overwrote slip marks
NAME = "slip_labels_geo_v1"
COLUMNS = ["id", "set_label", "verified", "merged_label", "geo_score", "signature", "flipped", "new_label", "source"]


def out_dir():
    return os.path.join(paths.WORK, "eval", "spine_xray")


def geo_score(sl, normal):
    """(N, 5) slips -> (N,) the largest absolute slip after each level's median over the `normal` patients is taken
    off (slip.py's amended score, with the medians from the set's own normals rather than other folds)."""
    return np.abs(sl - np.median(sl[normal], axis=0)).max(axis=1)


def signature(own_classes):
    """(N, rows) the set's own LA classes -> (N,) 1 where a posture mark sits on a lower-edge row."""
    rows = [r for r in buu.SLIP_ROWS if r < own_classes.shape[1]]
    return np.isin(own_classes[:, rows], POSTURE).any(axis=1).astype(np.int64)


def features(score, sig):
    return np.stack([score, sig.astype(np.float64)], axis=1)


def fit(x, y):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=1.0, max_iter=1000).fit(x, y)


def cut_for(p, y, precision):
    """The lowest cut (p >= cut calls a slip) whose precision on these patients is at least `precision`; the highest
    probability when none is (it then calls the fewest)."""
    best = float(np.max(p)) if len(p) else 1.0
    for c in np.sort(np.unique(p))[::-1]:
        call = p >= c
        if y[call].mean() >= precision:
            best = float(c)
    return best


def fold_of(n, seed=SEED):
    """Five folds of n patients, balanced by shuffling with a fixed seed."""
    order = np.random.RandomState(seed).permutation(n)
    fold = np.zeros(n, np.int64)
    fold[order] = np.arange(n) % FOLDS
    return fold


def cross_fit(x, y, precision, fold):
    """Out-of-fold probabilities and calls: each fold's model and cut come from the other four folds only.
    Returns (probability, call, the cuts, the training rows each fold used)."""
    prob, call, cuts, used = np.zeros(len(y)), np.zeros(len(y), bool), [], []
    for k in range(FOLDS):
        tr, te = fold != k, fold == k
        m = fit(x[tr], y[tr])
        p_tr = m.predict_proba(x[tr])[:, 1]
        c = cut_for(p_tr, y[tr], precision)
        prob[te] = m.predict_proba(x[te])[:, 1]
        call[te] = prob[te] >= c
        cuts.append(c)
        used.append(np.flatnonzero(tr))
    return prob, call, cuts, used


def prec_rec(call, y):
    tp = int((call & (y == 1)).sum())
    return tp / max(int(call.sum()), 1), tp / max(int(y.sum()), 1)


def boot(call, y, seed=SEED):
    """95% patient-bootstrap intervals of precision and recall."""
    rng = np.random.RandomState(seed)
    ps, rs = [], []
    for _ in range(BOOT):
        i = rng.randint(0, len(y), len(y))
        if y[i].sum() == 0 or call[i].sum() == 0:
            continue
        p, r = prec_rec(call[i], y[i])
        ps.append(p)
        rs.append(r)
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    return q(ps), q(rs)


def relabel(ids, sl, own, merged, verified, precision):
    """The whole measurement on arrays, so the selftest can run it on synthetic corners. Returns (rows, summary)."""
    set_label, merged_label = buu.slip_label(own), buu.slip_label(merged)
    normal = set_label == 0
    score, sig = geo_score(sl, normal), signature(own)
    x = features(score, sig)
    judged = verified & normal                         # where a hidden slip hides, and the truth is known
    xj, yj = x[judged], merged_label[judged]
    fold = fold_of(int(judged.sum()))
    prob, call, cuts, _used = cross_fit(xj, yj, precision, fold)
    p_oof, r_oof = prec_rec(call, yj)
    p_ci, r_ci = boot(call, yj)
    s_prob, _s_call, _c, _u = cross_fit(xj[:, :1], yj, precision, fold)
    m = fit(xj, yj)
    cut = cut_for(m.predict_proba(xj)[:, 1], yj, precision)
    outside = ~verified & normal
    flip = np.zeros(len(ids), bool)
    flip[outside] = m.predict_proba(x[outside])[:, 1] >= cut
    expected = int(flip.sum()) * p_oof
    hidden = expected / r_oof if r_oof > 0 else float("nan")
    new = np.where(verified, merged_label, np.maximum(set_label, flip.astype(np.int64)))
    source = np.where(verified, "verified", np.where(flip, "geo", "set"))
    rows = [{"id": int(i), "set_label": int(a), "verified": int(v), "merged_label": int(b) if v else "",
             "geo_score": round(float(s), 5), "signature": int(g), "flipped": int(f), "new_label": int(n), "source": src}
            for i, a, v, b, s, g, f, n, src in zip(ids, set_label, verified, merged_label, score, sig, flip, new, source)]
    summary = {
        "name": NAME, "precision_bar": precision, "rule": "logistic regression on (geo_score, signature)",
        "judged_on": {"patients": int(judged.sum()), "hidden_slips": int(yj.sum()),
                      "who": "the 400 verified patients the set alone labels normal; truth the merged label"},
        "auroc_oof": slip.auroc(prob, yj), "auroc_oof_score_alone": slip.auroc(s_prob, yj),
        "auroc_signature_alone": slip.auroc(sig[judged].astype(float), yj),
        "signature_rate": {"hidden_slips": float(sig[judged][yj == 1].mean()) if yj.sum() else float("nan"),
                           "true_normals": float(sig[judged][yj == 0].mean()) if (yj == 0).any() else float("nan")},
        "fold_cuts": cuts, "precision_oof": p_oof, "precision_ci95": p_ci, "recall_oof": r_oof, "recall_ci95": r_ci,
        "cut_all": cut, "coef": [float(v) for v in m.coef_[0]] + [float(m.intercept_[0])],
        "outside": {"patients_labelled_normal": int(outside.sum()), "flipped": int(flip.sum()),
                    "expected_true_slips": expected, "estimated_hidden_slips": hidden,
                    "distrust_row_27_estimate": [70, 85]},
        "labels": {"set_slipped": int(set_label.sum()), "new_slipped": int(new.sum()), "patients": int(len(ids))},
    }
    return rows, summary


def write(d, rows, summary):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, NAME + ".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(d, NAME + ".json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)


def report(s):
    j, o = s["judged_on"], s["outside"]
    print("judged on %d verified patients the set calls normal, %d of them truly slipped" % (j["patients"], j["hidden_slips"]))
    print("  out-of-fold AUROC: the rule %.3f; the score alone %.3f; the signature alone %.3f"
          % (s["auroc_oof"], s["auroc_oof_score_alone"], s["auroc_signature_alone"]))
    print("  the signature sits on %.0f%% of the hidden slips and %.0f%% of the true normals"
          % (100 * s["signature_rate"]["hidden_slips"], 100 * s["signature_rate"]["true_normals"]))
    print("  at precision >= %.2f (cut chosen on the other folds): precision %.3f (%.3f to %.3f), recall %.3f (%.3f to %.3f)"
          % (s["precision_bar"], s["precision_oof"], s["precision_ci95"][0], s["precision_ci95"][1],
             s["recall_oof"], s["recall_ci95"][0], s["recall_ci95"][1]))
    print("outside the 400: %d patients the set calls normal; %d flipped; about %.0f true slips among them; about %.0f "
          "hidden slips in all (DISTRUST row 27 estimated 70 to 85)"
          % (o["patients_labelled_normal"], o["flipped"], o["expected_true_slips"], o["estimated_hidden_slips"]))
    print("patients with a slip: %d by the set's labels, %d by the new ones, of %d"
          % (s["labels"]["set_slipped"], s["labels"]["new_slipped"], s["labels"]["patients"]))


def run(precision):
    ids, pts, own = buu.annotations("LA", merged=False)
    ids_m, _p, merged = buu.annotations("LA")
    if not np.array_equal(ids, ids_m):
        raise SystemExit("merged and unmerged annotations list different patients")
    verified = np.isin(ids, sorted(buu.verified_ids()))
    rows, summary = relabel(ids, slip.slips(pts), own, merged, verified, precision)
    write(out_dir(), rows, summary)
    report(summary)
    print("wrote %s.csv and .json under %s" % (NAME, out_dir()))


def _spine(shift=None):
    """One synthetic side view: 22 points, front end (smaller x) first on every line; `shift` = (vertebra, dx)."""
    pts = []
    for v in range(6):                                  # L1..L5 and S1, which has only its upper edge
        dx = shift[1] if shift and shift[0] == v else 0.0
        for y in ((100.0 * v, 100.0 * v + 60.0) if v < 5 else (500.0,)):
            pts += [(100.0 + dx, y), (200.0 + dx, y)]
    return np.array(pts)


def selftest():
    """Synthetic corner geometry, no data, seconds."""
    sl = slip.slips(np.stack([_spine(), _spine((3, -20.0)), _spine((3, 20.0))]))
    assert np.allclose(sl[0], 0.0), sl[0]
    assert sl[1, 3] > 0.15 and sl[1, 2] < -0.15, sl[1]           # L4 forward: L4/L5 anterolisthesis, L3/L4 retro
    assert sl[2, 3] < -0.15, sl[2]
    rng = np.random.RandomState(1)
    n = 600
    truth = (rng.rand(n) < 0.15).astype(np.int64)
    sl = rng.normal(0.0, 0.03, (n, 5))
    sl[truth == 1, 3] += rng.choice([-1.0, 1.0], int(truth.sum())) * rng.uniform(0.08, 0.25, int(truth.sum()))
    own = np.zeros((n, 11), np.int64)
    merged = own.copy()
    merged[truth == 1, 7] = 3
    hid = (truth == 1) & (rng.rand(n) < 0.8)                     # most slips hidden behind a posture mark
    own[truth == 1, 7] = np.where(hid[truth == 1], 9, 3)
    own[(truth == 0) & (rng.rand(n) < 0.1), 5] = 10              # posture marks on some normals too
    ids = np.arange(1, n + 1)
    verified = ids <= 300
    fold = fold_of(100)
    _prob, _call, _cuts, used = cross_fit(np.zeros((100, 2)) + rng.rand(100, 2), (rng.rand(100) < 0.3).astype(int),
                                          0.8, fold)
    for k, tr in enumerate(used):
        assert not np.isin(tr, np.flatnonzero(fold == k)).any(), "fold %d's cut saw its own patients" % k
    rows, s = relabel(ids, sl, own, merged, verified, 0.8)
    assert s["auroc_oof"] > 0.9, s
    assert s["outside"]["flipped"] > 0 and s["precision_oof"] >= 0.6, s
    assert all(r["new_label"] >= r["set_label"] for r in rows)
    with tempfile.TemporaryDirectory() as d:
        write(d, rows, s)
        with open(os.path.join(d, NAME + ".csv"), encoding="utf-8") as f:
            assert next(csv.reader(f)) == COLUMNS
        json.load(open(os.path.join(d, NAME + ".json"), encoding="utf-8"))
    print("slip_relabel selftest OK")


def main():
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="measure on the 400 verified patients, relabel the rest, write the CSV and summary")
    r.add_argument("--precision", type=float, default=0.80, help="the precision the cut must keep (default 0.80)")
    sub.add_parser("selftest", help="synthetic corner geometry, no data")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.precision)
    else:
        selftest()


if __name__ == "__main__":
    main()
