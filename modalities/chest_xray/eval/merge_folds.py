"""Merge per-fold reader versions (one fold each, from separate fleet jobs) into one version that compare.py reads.

  python merge_folds.py NEW SRC[:FOLD] SRC[:FOLD] ...    NEW = the merged version number; each SRC a reader version whose
                                                         oof_logits.npz holds the folds wanted (all of its rows, or only FOLD's)
Writes work/eval/chest/reader-v<NEW>/oof_logits.npz and meta.json (the sources' fold infos). Stops if a picture is in two
sources or the merged folds are not 0-4 once each."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
from core import paths  # noqa: E402


def run_dir(v):
    return os.path.join(paths.WORK, "eval", "chest", "reader-v%d" % v)


def main(argv):
    new, srcs = int(argv[0]), argv[1:]
    parts, infos = [], []
    for sp in srcs:
        v, _, f = sp.partition(":")
        d = np.load(os.path.join(run_dir(int(v)), "oof_logits.npz"), allow_pickle=False)
        take = np.ones(len(d["fold"]), bool) if not f else d["fold"] == int(f)
        parts.append({k: d[k][take] for k in d.files})
        mp = os.path.join(run_dir(int(v)), "meta.json")
        if os.path.exists(mp):
            with open(mp, encoding="utf-8") as fh:
                meta = json.load(fh)
            infos += [i for i in meta.get("folds", []) if not f or int(i["fold"]) == int(f)]
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    if len(set(out["image"])) != len(out["image"]):
        raise SystemExit("a picture is in two of the sources")
    if sorted(set(out["fold"].tolist())) != [0, 1, 2, 3, 4]:
        raise SystemExit("folds merged: %s, not 0-4" % sorted(set(out["fold"].tolist())))
    dst = run_dir(new)
    os.makedirs(dst, exist_ok=True)
    np.savez(os.path.join(dst, "oof_logits.npz"), **out)
    secs = [i for i in infos if "epoch_seconds" in i] or [{"fold": 0, "epoch_seconds": [0.0]}]
    with open(os.path.join(dst, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump({"version": new, "merged_from": srcs, "folds": sorted(secs, key=lambda i: i["fold"])}, fh, indent=1)
    print("merged v%d: %d pictures, folds %s, from %s" % (new, len(out["image"]), sorted(set(out["fold"].tolist())), srcs))


if __name__ == "__main__":
    main(sys.argv[1:])
