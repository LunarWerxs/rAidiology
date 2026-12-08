"""Make a freshly downloaded CMMD (tools/fetch_box.py) line up with the working copy's picture table (fleet box).

NBIA's zips name the images 1-1.dcm, 1-2.dcm; the original working copy's are uuid names. Every table, outline file and
earlier version's out-of-fold csv is keyed on the picture's path, so a box with different names cannot read them.

    python box_align.py <local cmmd_index.csv>     after `mammo.py gate` on the box: renames each labelled picture's file to the
                                                   path the local table gives the same (patient, side, view), after checking
                                                   that the two tables hold the same pictures, labels and folds; then rerun gate
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mammo  # noqa: E402


def main():
    local = pd.read_csv(sys.argv[1], keep_default_na=False)
    box = pd.read_csv(mammo.INDEX, keep_default_na=False)
    key = ["patient", "side", "view"]
    if local.duplicated(key).any() or box.duplicated(key).any():
        sys.exit("a (patient, side, view) is not unique")
    m = local.merge(box, on=key, how="outer", suffixes=("_local", "_box"), indicator=True)
    if (m._merge != "both").any():
        sys.exit("the tables differ: %s" % m._merge.value_counts().to_dict())
    if (m.label_local != m.label_box).any() or (m.fold_local != m.fold_box).any():
        sys.exit("labels or folds differ: %d, %d" % ((m.label_local != m.label_box).sum(), (m.fold_local != m.fold_box).sum()))
    moved = 0
    for a, b in zip(m.path_box, m.path_local):
        if a == b:
            continue
        src, dst = os.path.join(mammo.CMMD, a), os.path.join(mammo.CMMD, b)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        os.replace(src, dst)
        moved += 1
    print("aligned: %d pictures, %d renamed" % (len(m), moved))


if __name__ == "__main__":
    main()
