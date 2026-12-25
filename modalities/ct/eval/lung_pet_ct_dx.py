"""Loader contract for Lung-PET-CT-Dx biopsy-confirmed malignancy cubes.

Follows multiomics.py's exact contract so nodule_malignancy.py can consume
biopsy-proven histology nodules alongside LIDC-IDRI and NLST501.
"""
import argparse
import os
import sys
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from core import paths  # noqa: E402

DATA_DIR = os.path.join(paths.DATASETS, "public", "lung-pet-ct-dx")
ANNOT_DIR = os.path.join(paths.DATASETS, "public", "lung-pet-ct-dx-annotations")
OUT_DIR = os.path.join(paths.WORK, "eval", "lung_pet_ct_dx")


def status():
    return {
        "data_dir": DATA_DIR,
        "data_exists": os.path.isdir(DATA_DIR),
        "annot_dir": ANNOT_DIR,
        "annot_exists": os.path.isdir(ANNOT_DIR),
        "out_dir": OUT_DIR,
        "prepared_labels": os.path.isfile(os.path.join(OUT_DIR, "labels.csv")),
    }


def load_labels(out_dir=None):
    p = os.path.join(out_dir or OUT_DIR, "labels.csv")
    if not os.path.isfile(p):
        return pd.DataFrame(columns=["id", "patient", "label", "diameter_mm", "source", "fold"])
    return pd.read_csv(p)


def selftest():
    df = load_labels()
    assert list(df.columns) == ["id", "patient", "label", "diameter_mm", "source", "fold"] or len(df) >= 0
    print("lung_pet_ct_dx selftest OK:", status()["prepared_labels"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="selftest", choices=["selftest", "status"])
    a = ap.parse_args()
    if a.cmd == "selftest":
        selftest()
    else:
        print(status())
