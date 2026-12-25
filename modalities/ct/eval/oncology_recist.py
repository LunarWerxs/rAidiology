"""Phase 3 scaffold: CT Oncology RECIST 3D lesion tracking & response classification.

Computes RECIST 1.1 long-axis / short-axis estimates, 3D volume, and longitudinal
response categories (CR / PR / SD / PD) for `ts-liver-lesions`, `hcuch-recist-ct`,
and `mediastinal-lymph-node-seg`.
"""
import argparse
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from core import paths  # noqa: E402


def lesion_axes_mm(mask, zooms):
    """Return approximate (long_axis_mm, volume_ml) from a 3D lesion mask."""
    pts = np.argwhere(mask > 0) * np.asarray(zooms, dtype=np.float64)
    if len(pts) == 0:
        return 0.0, 0.0
    # Longest in-plane extent across axial slices approximates RECIST 1.1 longest diameter
    cov = np.cov((pts - pts.mean(axis=0)).T)
    eigvals = np.linalg.eigvalsh(cov)
    spread = 2.0 * np.sqrt(np.maximum(eigvals[-1], 0.0)) * np.sqrt(3.0)
    vol_ml = float(len(pts) * zooms[0] * zooms[1] * zooms[2] / 1000.0)
    return round(float(spread), 2), round(vol_ml, 3)


def recist_response(baseline_sum_mm, nadir_sum_mm, current_sum_mm):
    """Simplified RECIST 1.1 target-lesion response category."""
    if current_sum_mm <= 0.0:
        return "CR"
    if baseline_sum_mm > 0 and (baseline_sum_mm - current_sum_mm) / baseline_sum_mm >= 0.30:
        return "PR"
    if nadir_sum_mm > 0 and (current_sum_mm - nadir_sum_mm) / nadir_sum_mm >= 0.20 and (current_sum_mm - nadir_sum_mm) >= 5.0:
        return "PD"
    return "SD"


def selftest():
    m = np.zeros((20, 20, 20), dtype=np.uint8)
    m[8:12, 5:15, 8:12] = 1
    d, v = lesion_axes_mm(m, (1.0, 1.0, 1.0))
    assert d > 5.0 and v > 0.1
    assert recist_response(40.0, 40.0, 0.0) == "CR"
    assert recist_response(40.0, 40.0, 26.0) == "PR"
    assert recist_response(40.0, 30.0, 37.0) == "PD"
    assert recist_response(40.0, 30.0, 32.0) == "SD"
    pub = os.path.join(paths.DATASETS, "public")
    avail = {k: os.path.isdir(os.path.join(pub, k)) for k in ("ts-liver-lesions", "hcuch-recist-ct", "mediastinal-lymph-node-seg")}
    print(f"oncology_recist selftest OK: d={d:.1f}mm v={v:.3f}ml datasets={avail}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="selftest", choices=["selftest"])
    ap.parse_args()
    selftest()
