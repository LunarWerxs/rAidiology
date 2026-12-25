"""Score saved test outputs again without the pictures a published card says should not have counted.

No model runs and no test picture is opened: the outputs of the last look are read, the published number is made again
first (the script stops if it does not match), then the same number without the flagged pictures.

  chest     NIH's official test list, read 216 (versions 118 and 215), without the 901 pictures that were in the
            unlabelled pre-training pool (tools/remote/aws/chest_leaks_2026-10-14.json)
  fracture  FracAtlas test, versions 140 and 141, without the 33 pictures that have a copy among the training pictures
            (modalities/xray/eval/copies.py; the list is made with --copies-from the picture cache)
  mammo     CMMD per breast, paired by patient: the five-version read and version 38 against version 212

Usage: python tools/rescore_saved_tests.py chest <test_logits.npz>
       python tools/rescore_saved_tests.py fracture <pred_cnn_fracatlas_test.csv> <FracAtlas/dataset.csv> <copies.json>
       python tools/rescore_saved_tests.py mammo <folder holding mammo-v29 ... mammo-v38> <mammo-v212/oof.csv>
The outputs are in the cloud copy: tools/cloud_store.py cat work-eval chest/nih_test/look3-v216/test_logits.npz --prefix work"""
import csv
import importlib.util
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from core import ledger  # noqa: E402

BOOT, SEED = 2000, 0


def module(*parts):
    path = os.path.join(REPO, *parts)
    sys.path.insert(0, os.path.dirname(path))
    spec = importlib.util.spec_from_file_location(parts[-1][:-3], path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def must_match(what, got, published):
    if abs(got - published) > 0.00051:
        sys.exit("%s: the saved outputs give %.4f, the card says %.4f; nothing was scored" % (what, got, published))


def chest(logits_file):
    fe = module("modalities", "chest_xray", "eval", "final_eval.py")
    z = np.load(logits_file)
    leaks = json.load(open(os.path.join(REPO, "tools", "remote", "aws", "chest_leaks_2026-10-14.json"), encoding="utf-8"))
    known = set(z["image"].tolist())
    flagged = {c for row in leaks["nih_test_lookalikes"]["left_out"] for c in row if isinstance(c, str) and c in known}
    if len(flagged) != 901:
        sys.exit("chest: %d flagged test pictures, not 901" % len(flagged))
    keep = ~np.isin(z["image"], list(flagged))
    full = float(np.mean(fe.auroc_points(z["logits"], z["truth"])[:fe.N_FINDINGS]))
    must_match("chest", full, 0.8175)
    with ledger.run("measurement", "chest test read 216 without the 901 pre-training pictures") as led:
        m, lo, hi = fe.bootstrap(z["logits"][keep], z["truth"][keep], z["patient"][keep])["mean"]
        led.number("mean_auroc", m).number("mean_auroc_low", lo).number("mean_auroc_high", hi)
        led.number("published", full).number("pictures", int(keep.sum()), "count")
        # what leaving out any 901 pictures does: patients are not matched, so this is only the size of the noise
        rng, noise = np.random.default_rng(SEED), []
        for _ in range(20):
            k = np.ones(len(keep), bool)
            k[rng.choice(len(keep), 901, replace=False)] = False
            noise.append(np.mean(fe.auroc_points(z["logits"][k], z["truth"][k])[:fe.N_FINDINGS]) - full)
        led.number("random_901_sd", float(np.std(noise)))
        line = "chest: %.4f with all %d pictures; %.4f (%.4f to %.4f) on the %d left, %d patients; random 901 move it by %.4f (sd)" % (
            full, len(keep), m, lo, hi, keep.sum(), len(np.unique(z["patient"][keep])), np.std(noise))
        led.note_is(line)
    print(line)


def auroc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def picture_interval(y, s):
    rng, vals = np.random.default_rng(SEED), []
    for _ in range(BOOT):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            vals.append(auroc(y[i], s[i]))
    return [float(v) for v in np.percentile(vals, [2.5, 97.5])]


def fracture(pred_file, index_file, copies_file):
    truth = {r["image_id"].strip(): int(r["fractured"].strip() == "1") for r in csv.DictReader(open(index_file, encoding="utf-8"))}
    rows = [r for r in csv.DictReader(open(pred_file, encoding="utf-8")) if r["split"] == "test" and r["fracture_score"] != ""]
    copies = set(json.load(open(copies_file, encoding="utf-8")))
    rows = [r for r in rows if r["in_scope"] == "1" and not r["drop_reason"]]
    y = np.array([truth[r["image"]] for r in rows])
    s = np.array([float(r["fracture_score"]) for r in rows])
    call = np.array([float(r["fracture_pred"]) for r in rows]) > 0.5
    keep = np.array([r["image"] not in copies for r in rows])
    if len(rows) != 798 or (~keep).sum() != 33:
        sys.exit("fracture: %d pictures, %d copies; expected 798 and 33" % (len(rows), (~keep).sum()))
    full = auroc(y, s)
    must_match("fracture", full, 0.918)
    with ledger.run("measurement", "FracAtlas test, v140+v141, without the 33 copied pictures") as led:
        a, (lo, hi) = auroc(y[keep], s[keep]), picture_interval(y[keep], s[keep])
        led.number("auroc", a).number("auroc_low", lo).number("auroc_high", hi).number("published", full)
        led.number("pictures", int(keep.sum()), "count")
        out = []
        for name, k in (("all", np.ones(len(y), bool)), ("without copies", keep)):
            out.append("%s: %d pictures, %d broken, AUROC %.4f, caught %.3f, cleared %.3f" % (
                name, k.sum(), y[k].sum(), auroc(y[k], s[k]), call[k & (y == 1)].mean(), (~call[k & (y == 0)]).mean()))
        line = "fracture: " + "; ".join(out) + "; interval without copies %.4f to %.4f" % (lo, hi)
        led.note_is(line)
    print(line)


def mammo(folder, v212_file):
    import pandas as pd
    mm = module("modalities", "mammo", "eval", "mammo.py")
    files = {v: os.path.join(folder, "mammo-v%d" % v, "oof.csv") for v in (29, 30, 34, 35, 38)}
    files[212] = v212_file
    got = {v: pd.read_csv(f, keep_default_na=False).drop_duplicates("path").set_index("path") for v, f in files.items()}
    base = got[212]
    for v, d in got.items():
        d = d.loc[base.index]
        if len(d) != 3744 or (d.fold.astype(int).values != base.fold.astype(int).values).any() or \
                (d.label.astype(int).values != base.label.astype(int).values).any():
            sys.exit("mammo: version %d does not hold the same pictures, labels and folds" % v)
        got[v] = d
    df = base[["patient", "side", "label"]].copy()
    df["label"] = df.label.astype(int)
    p = {v: 1 / (1 + np.exp(-d.logit.astype(float).to_numpy())) for v, d in got.items()}
    df["five"], df["v38"], df["v212"] = np.mean([p[v] for v in (29, 30, 34, 35, 38)], axis=0), p[38], p[212]
    br = df.groupby(["patient", "side"], as_index=False).agg(
        label=("label", "first"), five=("five", "mean"), v38=("v38", "mean"), v212=("v212", "mean"))
    for c, want in (("five", 0.8147), ("v38", 0.8209), ("v212", 0.7975)):
        must_match("mammo %s" % c, mm.auroc(br.label, br[c]), want)
    with ledger.run("measurement", "CMMD per breast, paired by patient: five versions and v38 against v212") as led:
        out = []
        for a, b in (("five", "v212"), ("v38", "v212"), ("v38", "five")):
            d, lo, hi = mm.paired_bootstrap(br.patient, br.label, br[a], br[b])
            led.number("%s_minus_%s" % (a, b), d).number("%s_minus_%s_low" % (a, b), lo).number("%s_minus_%s_high" % (a, b), hi)
            out.append("%s minus %s %+.4f (%+.4f to %+.4f)" % (a, b, d, lo, hi))
        line = "mammo per breast, %d breasts: " % len(br) + "; ".join(out)
        led.note_is(line)
    print(line)


if __name__ == "__main__":
    jobs = {"chest": (chest, 1), "fracture": (fracture, 3), "mammo": (mammo, 2)}
    if len(sys.argv) < 2 or sys.argv[1] not in jobs or len(sys.argv) - 2 != jobs[sys.argv[1]][1]:
        sys.exit(__doc__)
    jobs[sys.argv[1]][0](*sys.argv[2:])
