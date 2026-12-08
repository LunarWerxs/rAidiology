"""The locked CT split. Written once, committed as `split.json`, never regenerated.

**The test set is the authors' own.** The TotalSegmentator dataset publishes a train/validation/test
split, and this keeps the authors' 89 test scans as the held-out test rather than cutting a new one.
Two reasons, and both matter more than tidiness: it is a split nobody here chose after seeing a
single result, and it is the split the published numbers for this dataset were produced on, so a
comparison with them means something. Cutting our own would have bought nothing except the chance
to pick a favourable one by accident.

Their train and validation scans become our development set, 1,139 scans, dealt into 5 folds here.

**The unit is the scan, not the patient**, because the dataset publishes no patient identifier.
Two scans of one person could therefore fall on both sides of the split, exactly the limitation
FracAtlas has on the X-ray side. It goes on the scorecard rather than being quietly hoped away.

Development folds are stratified by facts from the published metadata: study type x institute x
whether the scan is marked as showing pathology. Strata with fewer than 10 scans are pooled into one
"pooled small strata" stratum, so a rare combination does not land entirely in one fold.

Procedure, deterministic, one numpy Generator seeded with `datasets.SEED`: for each stratum in
sorted name order, its scans sorted by image id are permuted, then dealt to folds 0..4 in turn with
one running counter carried across strata, so small strata spread over folds instead of each
starting again at fold 0.

Usage: python split.py [out.json]        (refuses to overwrite a committed split; see --force)
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import datasets  # noqa: E402

MIN_STRATUM = 10
FOLDS = 5
PATH = os.path.join(HERE, "split.json")


def stratum_of(row):
    return "%s|%s|%s" % (row["study_type"] or "unknown", row["institute"] or "unknown",
                         "pathology" if str(row["pathology"]) not in ("no_pathology", "", "nan")
                         else "no_pathology")


def build():
    table = datasets.index()
    key = datasets.SET["key"]
    table["stratum"] = table.apply(stratum_of, axis=1)

    held = table[table["given_split"] == "test"]
    dev = table[table["given_split"] != "test"].copy()

    counts = dev["stratum"].value_counts()
    small = set(counts[counts < MIN_STRATUM].index)
    dev["stratum"] = dev["stratum"].where(~dev["stratum"].isin(small), "pooled small strata")

    rng = np.random.default_rng(datasets.SEED)
    folds = {}
    turn = 0
    for name in sorted(dev["stratum"].unique()):
        ids = sorted(str(v) for v in dev.loc[dev["stratum"] == name, key])
        for i in rng.permutation(len(ids)):
            folds[ids[int(i)]] = turn % FOLDS
            turn += 1

    return {
        "dataset": datasets.NAME,
        "seed": datasets.SEED,
        "folds": FOLDS,
        "unit": "scan",
        "unit_note": ("The dataset publishes no patient identifier, so the scan is the unit and two "
                      "scans of one person could fall on both sides. This is on the scorecard."),
        "test_from": ("the authors' own published test split, kept rather than re-cut, so the held-out "
                      "set was not chosen by anybody here and matches the split the published "
                      "numbers for this dataset use"),
        "test": sorted(str(v) for v in held[key]),
        "dev_folds": {s: int(f) for s, f in sorted(folds.items())},
        "strata_used": sorted(dev["stratum"].unique().tolist()),
        "min_stratum": MIN_STRATUM,
    }


def extend_v3(old, dup):
    """The split moved to TotalSegmentator v3.0.0 (Zenodo 22688904), extending the committed one rather than
    re-cutting it. Run with TOTALSEGMENTATOR_ROOT at a folder holding v3.0.0's meta.csv.

    - **The test is v3.0.0's own published test split** (109 scans), for the same two reasons as before: nobody
      here chose it, and it is the split the dataset's own numbers use. It holds all 89 of our v2.0.1 test pictures
      (checked by content, `dup`: grid, then the first 1-4 MB of voxels equal): 65 under the same ids, and 24
      (s1406-s1429) under new ids, `renamed_test`. The other 20 are new.
    - **v3.0.0 gave those 24 old ids to other pictures** (children's scans, in its train split). They are left out of
      development, so an id never names two pictures across this repository's v2.0.1 and v3.0.0 records.
    - **Development is v3.0.0's train split less those 24 and less every scan whose picture is a test scan's** (s1445
      is s1446's, a v3.0.0 test scan): the 1,139 keep their folds, the rest are dealt as `build` deals, one Generator
      seeded [SEED, 300], the running counter going on from 1,139.
    """
    table = datasets.index()
    key = datasets.SET["key"]
    given = dict(zip(table[key].astype(str), table["given_split"]))
    v3_test = sorted(s for s, g in given.items() if g == "test")
    clash = sorted(dup["reused_test_ids"])
    renamed = {o[1]: c[1] for o, c, _ in dup["lost_found"]}
    leaks = sorted({t[1] for t, _, _ in dup["leaks"]})
    assert sorted(renamed) == clash and set(renamed.values()) <= set(v3_test), (renamed, clash)
    assert (set(old["test"]) - set(clash)) | set(renamed.values()) <= set(v3_test), "an old test picture is not test"
    assert all(given[s] == "train" for s in clash), "a reused id is not in v3.0.0's train split"
    assert set(old["dev_folds"]) <= {s for s, g in given.items() if g == "train"}
    assert not set(leaks) & set(old["dev_folds"]), "a scan already in development is a test scan's picture"
    dropped = sorted(set(clash) | set(leaks))
    new = table[(table["given_split"] == "train") & ~table[key].astype(str).isin(
        set(old["dev_folds"]) | set(dropped))].copy()
    new["stratum"] = new.apply(stratum_of, axis=1)
    counts = new["stratum"].value_counts()
    small = set(counts[counts < MIN_STRATUM].index)
    new["stratum"] = new["stratum"].where(~new["stratum"].isin(small), "pooled small strata")
    rng = np.random.default_rng([datasets.SEED, 300])
    folds = dict(old["dev_folds"])
    turn = len(folds)
    for name in sorted(new["stratum"].unique()):
        ids = sorted(str(v) for v in new.loc[new["stratum"] == name, key])
        for i in rng.permutation(len(ids)):
            folds[ids[int(i)]] = turn % FOLDS
            turn += 1
    return dict(old, dataset=datasets.NAME, test=v3_test, dev_folds=dict(sorted(folds.items())),
                test_from=("TotalSegmentator v3.0.0's own published test split (109 scans), kept rather than re-cut: "
                           "all 89 of v2.0.1's test pictures (65 under the same ids, 24 renamed) and 20 new"),
                renamed_test=renamed,
                renamed_note=("v2.0.1 test id -> the v3.0.0 test id of the same picture (grid and voxels equal)"),
                dropped_from_dev=dropped,
                dropped_note=("v3.0.0 train scans left out: s1406-s1429 (v3.0.0 gave the ids of 24 v2.0.1 test "
                              "scans to other pictures) and every scan whose picture is a test scan's (s1445 = s1446)"),
                strata_used=sorted(set(old["strata_used"]) | set(new["stratum"].unique().tolist())),
                v2_split=("the v2.0.1 split (1,139 development scans, the authors' 89 test scans) is this file at "
                          "commit 2f0c8cd and before"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default=PATH)
    ap.add_argument("--extend-v3", metavar="DUP_JSON",
                    help="move the committed split to v3.0.0 (extend_v3), given the content check's result")
    ap.add_argument("--force", action="store_true",
                    help="overwrite an existing split. The split is the record of what was held "
                         "out; regenerating it after a model has seen the development set is how a "
                         "test set stops being a test set.")
    a = ap.parse_args()
    if a.extend_v3:
        old = json.load(open(PATH, encoding="utf-8"))
        if old["dataset"] == datasets.NAME:
            raise SystemExit("%s is already the v3.0.0 split" % PATH)
        out = extend_v3(old, json.load(open(a.extend_v3, encoding="utf-8")))
        with open(PATH, "w", encoding="utf-8", newline="\n") as f:
            json.dump(out, f, indent=1, sort_keys=True)
        per = {}
        for f_ in out["dev_folds"].values():
            per[f_] = per.get(f_, 0) + 1
        print("v3.0.0: test %d (the authors' own; %d renamed), development %d (%d new) in folds %s, dropped %d"
              % (len(out["test"]), len(out["renamed_test"]), len(out["dev_folds"]),
                 len(out["dev_folds"]) - len(old["dev_folds"]), per, len(out["dropped_from_dev"])))
        return
    if os.path.exists(a.out) and not a.force:
        raise SystemExit("%s already exists. That file is the locked split and is committed. Pass "
                         "--force only if nothing has been trained against it yet." % a.out)
    out = build()
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    per_fold = {}
    for f_ in out["dev_folds"].values():
        per_fold[f_] = per_fold.get(f_, 0) + 1
    print("test %d scan(s) (the authors' own), development %d scan(s) in %d folds: %s"
          % (len(out["test"]), len(out["dev_folds"]), FOLDS,
             ", ".join("%d=%d" % (k, per_fold[k]) for k in sorted(per_fold))))
    print("%d stratum/strata used" % len(out["strata_used"]))
    print("wrote %s" % a.out)


if __name__ == "__main__":
    main()
