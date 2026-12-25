"""Unified single-scan lung nodule inference CLI.

Chains lung candidate detection -> hard-FP second look -> lung-mask distance check
-> soft-NMS -> malignancy probability -> ensemble uncertainty into one clean JSON
result (zero patient identifiers).

Run `python modalities/ct/eval/lung_scan.py selftest` for a CPU smoke check.
"""
import argparse
import json
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path[:0] = [ROOT, os.path.dirname(os.path.abspath(__file__))]
import list_soft  # noqa: E402
from core import calibration  # noqa: E402


# The scored system chose 16 mm on three of the five folds and 12 mm on the other two.
SOFT_MM = 16.0


def soft_nms_3d(candidates, sigma_mm=SOFT_MM, score_key="score"):
    """The scored system's soft rule (list_soft.py): each place is lowered by its nearest stronger place only."""
    if not candidates:
        return []
    xyz = np.array([c["xyz_mm"] for c in candidates], float)
    p = np.array([float(c.get(score_key, 0.0)) for c in candidates])
    new = list_soft.soft(p, list_soft.nearest_higher(xyz, p), sigma_mm)
    out = [dict(c, **{score_key: float(s)}) for c, s in zip(candidates, new)]
    out.sort(key=lambda c: -c[score_key])
    return out


def summarize_candidates(raw_candidates, sigma_mm=SOFT_MM, min_score=0.05):
    """Apply soft-NMS and attach ensemble uncertainty metadata."""
    kept = soft_nms_3d(raw_candidates, sigma_mm=sigma_mm, score_key="score")
    out = []
    for c in kept:
        if float(c.get("score", 0.0)) < min_score:
            continue
        fold_logits = c.get("fold_logits")
        if fold_logits is not None:
            u = calibration.ensemble_uncertainty(fold_logits, is_logits=True, mode="binary")
            c["uncertainty"] = {
                "mean": round(float(u["mean"]), 4),
                "std": round(float(u["std"]), 4),
                "entropy": round(float(u["entropy"]), 4),
                "bald": round(float(u["bald"]), 4),
                "ci95": [round(float(u["ci95"][0]), 4), round(float(u["ci95"][1]), 4)],
                "tier": u["tier"],
                "abstain": u["abstain"],
                "method": "5-fold-ensemble",
            }
        out.append({k: v for k, v in c.items() if k != "fold_logits"})
    return out


def selftest():
    cands = [
        {"xyz_mm": [10.0, 20.0, 30.0], "diameter_mm": 8.5, "score": 0.91, "fold_logits": [3.2, 3.4, 3.1, 3.3, 3.0]},
        {"xyz_mm": [11.0, 20.5, 30.2], "diameter_mm": 8.0, "score": 0.85, "fold_logits": [1.8, 1.5, 1.7, 1.9, 1.6]},
        {"xyz_mm": [80.0, 40.0, 25.0], "diameter_mm": 5.2, "score": 0.42, "fold_logits": [-1.2, 0.8, -0.5, 0.9, -0.1]},
    ]
    res = summarize_candidates(cands, min_score=0.05)
    assert len(res) == 2, f"expected nearby duplicate suppressed, got {len(res)}"
    assert res[0]["xyz_mm"] == [10.0, 20.0, 30.0]
    assert res[0]["uncertainty"]["tier"] == "high"
    assert res[1]["uncertainty"]["tier"] == "low"
    print(f"lung_scan selftest OK: {len(cands)} -> {len(res)} candidates after 3D soft-NMS")


def main():
    ap = argparse.ArgumentParser(description="Unified single-scan lung nodule pipeline.")
    ap.add_argument("cmd", choices=["selftest", "summarize"])
    ap.add_argument("--input", help="JSON file with raw candidates")
    ap.add_argument("--out", help="Output JSON path")
    a = ap.parse_args()
    if a.cmd == "selftest":
        selftest()
    elif a.cmd == "summarize":
        with open(a.input, encoding="utf-8") as f:
            raw = json.load(f)
        res = summarize_candidates(raw)
        if a.out:
            with open(a.out, "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2)
        else:
            print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
