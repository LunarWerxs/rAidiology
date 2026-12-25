"""Longitudinal scan registration and delta quantification (prior vs current).

Zero-PII by design: uses relative `days_between` rather than calendar StudyDate.
Supports:
- Kabsch/Procrustes SVD rigid alignment from matched anatomical anchors (prevents
  FOV-mismatch failures across partial vs full-body scans).
- SimpleITK multi-resolution Mattes Mutual Information rigid/affine refinement.
- Per-organ volume deltas (`delta_ml`, `delta_pct`).
- Nodule matching + diameter delta + spherical volume doubling time (VDT).
- Spine per-level disc height and Pfirrmann grade deltas.

Run `python core/longitudinal.py --selftest` to verify.
"""
import argparse
import math
import numpy as np


def kabsch_rigid(src_pts, dst_pts):
    """Best-fit proper rigid transform (R, t) mapping src_pts -> dst_pts (N, 3)."""
    p = np.asarray(src_pts, dtype=np.float64)
    q = np.asarray(dst_pts, dtype=np.float64)
    if p.shape != q.shape or p.ndim != 2 or p.shape[1] != 3 or len(p) < 3:
        raise ValueError("kabsch_rigid needs matched (N>=3, 3) point arrays")
    pm, qm = p.mean(axis=0), q.mean(axis=0)
    H = (p - pm).T @ (q - qm)
    U, _S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = qm - R @ pm
    return R, t


def register_volumes(prior_img, current_img, mode="rigid", shrink=(4, 2, 1), sigmas=(2.0, 1.0, 0.0)):
    """Multi-resolution SimpleITK Mattes MI registration mapping prior -> current."""
    import SimpleITK as sitk  # noqa: PLC0415

    fixed = sitk.Cast(current_img, sitk.sitkFloat32)
    moving = sitk.Cast(prior_img, sitk.sitkFloat32)
    base_tx = sitk.AffineTransform(3) if mode == "affine" else sitk.Euler3DTransform()
    init = sitk.CenteredTransformInitializer(fixed, moving, base_tx, sitk.CenteredTransformInitializerFilter.GEOMETRY)

    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.05)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsGradientDescent(learningRate=1.0, numberOfIterations=100, convergenceMinimumValue=1e-6, convergenceWindowSize=10)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel(shrinkFactors=list(shrink))
    reg.SetSmoothingSigmasPerLevel(smoothingSigmas=list(sigmas))
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetInitialTransform(init, inPlace=False)
    return reg.Execute(fixed, moving)


def compare_labels(prior_lab, current_lab, zooms, id_to_name):
    """Per-structure volume delta between prior (already resampled to current) and current."""
    vox_ml = float(zooms[0]) * float(zooms[1]) * float(zooms[2]) / 1000.0
    out = {}
    for cls_id, name in id_to_name.items():
        v0 = float((prior_lab == cls_id).sum() * vox_ml)
        v1 = float((current_lab == cls_id).sum() * vox_ml)
        if v0 == 0.0 and v1 == 0.0:
            continue
        pct = round(100.0 * (v1 - v0) / v0, 2) if v0 > 0 else None
        out[name] = {"prior_ml": round(v0, 2), "current_ml": round(v1, 2), "delta_ml": round(v1 - v0, 2), "delta_pct": pct}
    return out


def vdt_days(d0_mm, d1_mm, days_between):
    if not days_between or days_between <= 0 or d0_mm <= 0 or d1_mm <= d0_mm * 1.001:
        return None
    return round(float(days_between * math.log(2.0) / math.log((d1_mm / d0_mm) ** 3)), 1)


def compare_nodules(prior_nodules, current_nodules, match_mm=12.0, days_between=None):
    """Match 3D nodules across two timepoints, the closest pair of all first, so the order of neither list
    decides which is which."""
    for nodules in (prior_nodules, current_nodules):
        if not isinstance(nodules, (list, tuple)) or not all(
                isinstance(n, dict) and len(n.get("xyz_mm") or ()) == 3 and n.get("diameter_mm") is not None
                for n in nodules):
            raise ValueError("Each list of nodules needs, for every nodule, xyz_mm (three numbers) and diameter_mm.")

    def what(n):                    # breaks a tie in distance by what the nodule is, not where it was listed
        return [float(v) for v in n["xyz_mm"]] + [float(n["diameter_mm"])]

    pairs = sorted(
        (float(np.linalg.norm(np.subtract(what(c)[:3], what(p)[:3]))), what(c), what(p), i, j)
        for i, c in enumerate(current_nodules) for j, p in enumerate(prior_nodules))
    matched, used = {}, set()
    for d, _c, _p, i, j in pairs:
        if d <= match_mm and i not in matched and j not in used:
            matched[i] = (j, d)
            used.add(j)
    rows = []
    for i, cur in enumerate(current_nodules):
        if i in matched:
            j, best_d = matched[i]
            pri = prior_nodules[j]
            d0 = float(pri["diameter_mm"])
            d1 = float(cur["diameter_mm"])
            rows.append({
                "status": "changed" if abs(d1 - d0) >= 1.0 else "stable",
                "distance_mm": round(best_d, 2),
                "prior_diameter_mm": round(d0, 2),
                "current_diameter_mm": round(d1, 2),
                "delta_diameter_mm": round(d1 - d0, 2),
                "vdt_days": vdt_days(d0, d1, days_between),
            })
        else:
            rows.append({
                "status": "new",
                "current_diameter_mm": round(float(cur["diameter_mm"]), 2),
                "delta_diameter_mm": None,
                "vdt_days": None,
            })
    for j, pri in enumerate(prior_nodules):
        if j not in used:
            rows.append({"status": "resolved", "prior_diameter_mm": round(float(pri["diameter_mm"]), 2)})
    return rows


def compare_spine(prior_levels, current_levels):
    """Per-level disc height & Pfirrmann delta between two spine MRI dictionaries."""
    out = {}
    for lvl in sorted(set(prior_levels) | set(current_levels)):
        p = prior_levels.get(lvl)
        c = current_levels.get(lvl)
        if p and c:
            row = {}
            if "disc_height_mm" in p and "disc_height_mm" in c:
                row["delta_height_mm"] = round(float(c["disc_height_mm"]) - float(p["disc_height_mm"]), 2)
            if "pfirrmann" in p and "pfirrmann" in c:
                row["delta_pfirrmann"] = int(c["pfirrmann"]) - int(p["pfirrmann"])
            out[lvl] = row
    return out


def selftest():
    # Kabsch recovery test
    src = np.array([[0, 0, 0], [10, 0, 0], [0, 20, 0], [5, 5, 15]], dtype=np.float64)
    shift = np.array([3.5, -2.0, 7.0])
    R, t = kabsch_rigid(src, src + shift)
    assert np.allclose(R, np.eye(3), atol=1e-6) and np.allclose(t, shift, atol=1e-6)

    # Label delta test
    p_lab = np.zeros((10, 10, 10), dtype=np.uint8)
    c_lab = np.zeros((10, 10, 10), dtype=np.uint8)
    p_lab[1:5, 1:5, 1:5] = 1
    c_lab[1:6, 1:5, 1:5] = 1
    ld = compare_labels(p_lab, c_lab, (1.0, 1.0, 1.0), {1: "liver"})
    assert ld["liver"]["delta_pct"] == 25.0

    # Nodule matching + VDT test
    pri = [{"xyz_mm": [10, 10, 10], "diameter_mm": 6.0}, {"xyz_mm": [50, 50, 50], "diameter_mm": 4.0}]
    cur = [{"xyz_mm": [11, 10, 9], "diameter_mm": 6.0 * (2 ** (1 / 3))}, {"xyz_mm": [80, 20, 10], "diameter_mm": 5.0}]
    nr = compare_nodules(pri, cur, days_between=180)
    statuses = sorted(r["status"] for r in nr)
    assert statuses == ["changed", "new", "resolved"], statuses
    changed = next(r for r in nr if r["status"] == "changed")
    assert abs(changed["vdt_days"] - 180.0) < 0.5

    # The order of either list changes nothing: the closest pair is matched first
    pri = [{"xyz_mm": [0, 0, 0], "diameter_mm": 6.0}]
    cur = [{"xyz_mm": [10, 0, 0], "diameter_mm": 10.0}, {"xyz_mm": [1, 0, 0], "diameter_mm": 4.0}]
    one, two = compare_nodules(pri, cur), compare_nodules(pri, cur[::-1])
    assert sorted(map(repr, one)) == sorted(map(repr, two)), (one, two)
    assert next(r for r in one if "distance_mm" in r)["current_diameter_mm"] == 4.0
    for bad in (None, [{"diameter_mm": 4.0}], [{"xyz_mm": [1, 2, 3]}]):
        try:
            compare_nodules(bad, cur)
        except ValueError:
            continue
        raise AssertionError("incomplete input was accepted: %r" % (bad,))

    # Spine delta test
    sd = compare_spine({"L4-L5": {"disc_height_mm": 10.0, "pfirrmann": 2}}, {"L4-L5": {"disc_height_mm": 8.5, "pfirrmann": 3}})
    assert sd["L4-L5"] == {"delta_height_mm": -1.5, "delta_pfirrmann": 1}
    print(f"longitudinal selftest OK: Kabsch err=0, delta_pct={ld['liver']['delta_pct']}%, VDT={changed['vdt_days']}d")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("cmd", nargs="?", default="")
    a = ap.parse_args()
    if a.selftest or a.cmd == "selftest":
        selftest()
    else:
        ap.print_help()
