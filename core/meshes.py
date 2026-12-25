"""Universal 3D .glb mesh generator for CT organs, lung nodules, and Spine MRI (incl. sacrum).

Generalizes modalities/spine_mri/build_meshes.py:
- Canonicalizes NIfTI volumes to RAS before mapping to the viewer app frame
  (+X patient's LEFT, +Y superior, +Z anterior, millimetres).
- Supports adaptive isotropic resampling (`iso_mm=0.7` for spine/small lesions,
  `iso_mm=1.5-2.0` for large CT organs so RAM stays bounded).
- Groups CT TotalSegmentator structures into bones, organs, vessels, muscles, spine.
- Exports lung nodule 3D sphere/contour .glb meshes with diameter/uncertainty anchors.

Run `python core/meshes.py --selftest` to verify synthetic .glb + anchors generation.
"""
import argparse
import json
import os
import tempfile
import numpy as np

RAS_TO_APP = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])

ORGAN_GROUPS = {
    "bones": ("vertebrae_", "rib_", "hip_", "femur_", "humerus_", "scapula_", "clavicula_", "sternum", "sacrum", "skull", "costal_cartilages"),
    "vessels": ("aorta", "vena_cava", "iliac_", "carotid", "subclavian", "brachiocephalic", "portal_vein", "pulmonary_vein", "atrial_appendage"),
    "muscles": ("autochthon", "gluteus_", "iliopsoas"),
    "organs": ("liver", "spleen", "kidney", "stomach", "pancreas", "gallbladder", "lung_", "heart", "trachea", "esophagus", "urinary_bladder", "prostate", "adrenal", "brain", "thyroid", "colon", "small_bowel", "duodenum"),
}


def group_of(name):
    low = str(name).lower()
    if low.startswith("vertebrae_") or low == "sacrum" or low.startswith("disc_"):
        return "spine"
    for grp, keys in ORGAN_GROUPS.items():
        if any(k in low for k in keys):
            return grp
    return "other"


def to_app(ijk, affine):
    """Voxel coordinates (N, 3) in RAS NIfTI -> viewer app frame (mm, +X left, +Y sup, +Z ant)."""
    ras = (affine[:3, :3] @ ijk.T + affine[:3, 3:4]).T
    return (RAS_TO_APP @ ras.T).T


def surface_mesh(mask, zooms, affine, offset, iso_mm=1.0, sigma=0.8, target_faces=6000):
    """Extract a smoothed, optionally decimated trimesh from a binary 3D mask."""
    from scipy import ndimage  # noqa: PLC0415
    from skimage import measure  # noqa: PLC0415
    import trimesh  # noqa: PLC0415

    scales = [max(float(z) / float(iso_mm), 0.2) for z in zooms]
    vol = ndimage.zoom(mask.astype(np.float32), scales, order=1)
    # zoom runs end sample to end sample, so a step back is (n_in - 1) / (n_out - 1) voxels, not 1 / scale
    n_in, n_out = np.array(mask.shape), np.array(vol.shape)
    step = np.where((n_in > 1) & (n_out > 1), (n_in - 1) / np.maximum(n_out - 1, 1), 1 / np.array(scales))
    shift = np.where(n_in > 1, 0.0, -(n_out - 1) / 2 * step)     # a single slice stays centred on itself
    vol = ndimage.gaussian_filter(vol, sigma=sigma)
    if float(vol.max()) < 0.5:
        return None
    verts, faces, _n, _v = measure.marching_cubes(vol, level=0.5)
    ijk = verts * step + shift + np.array(offset)
    pts = to_app(ijk, affine)
    mesh = trimesh.Trimesh(vertices=pts, faces=faces[:, ::-1], process=True)
    if len(mesh.faces) == 0:
        return None
    trimesh.smoothing.filter_taubin(mesh, iterations=10)
    if target_faces and len(mesh.faces) > target_faces:
        try:
            mesh = mesh.simplify_quadric_decimation(face_count=int(target_faces))
        except Exception:  # noqa: BLE001  optional fast_simplification dependency
            pass
    mesh.fix_normals()
    return mesh


def build_from_label_volume(lab, zooms, affine, id_to_name, out_dir, iso_mm=1.5, min_voxels=25, target_faces=6000):
    """Build per-structure .glb files + anchors.json from a discrete label volume."""
    from scipy import ndimage  # noqa: PLC0415

    os.makedirs(out_dir, exist_ok=True)
    anchors = {}
    files = []
    groups = {}
    for cls_id, sl in enumerate(ndimage.find_objects(lab.astype(np.int32)), start=1):
        if sl is None or cls_id not in id_to_name:
            continue
        name = str(id_to_name[cls_id])
        crop = lab[sl] == cls_id
        vox = int(crop.sum())
        if vox < min_voxels:
            continue
        pad = 2
        sl_p = tuple(slice(max(0, s.start - pad), min(lab.shape[i], s.stop + pad)) for i, s in enumerate(sl))
        mask = lab[sl_p] == cls_id
        offset = np.array([s.start for s in sl_p], dtype=np.float64)
        # Adaptive isotropic spacing: keep large organs fast
        eff_iso = max(iso_mm, 2.0) if vox > 50000 else iso_mm
        mesh = surface_mesh(mask, zooms, affine, offset, iso_mm=eff_iso, target_faces=target_faces)
        if mesh is None:
            continue
        fname = f"{name}.glb"
        out_path = os.path.join(out_dir, fname)
        mesh.export(out_path)
        grp = group_of(name)
        groups.setdefault(grp, []).append(fname)
        files.append(fname)
        centre = mesh.centroid.tolist()
        vol_ml = float(vox * zooms[0] * zooms[1] * zooms[2] / 1000.0)
        anchors[name] = {"file": fname, "group": grp, "centre": [round(v, 2) for v in centre], "ml": round(vol_ml, 2)}

    meta = {"coordinate_frame": "mm +X left +Y superior +Z anterior", "files": files, "groups": groups, "anchors": anchors}
    with open(os.path.join(out_dir, "anchors.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    return meta


def build_nodule_spheres(nodules, out_dir):
    """Export detected lung nodules as 3D icosphere .glb meshes with metadata."""
    import trimesh  # noqa: PLC0415

    os.makedirs(out_dir, exist_ok=True)
    anchors = {}
    files = []
    for i, nod in enumerate(nodules, start=1):
        radius = max(float(nod.get("diameter_mm", 4.0)) / 2.0, 1.0)
        xyz = np.asarray(nod.get("xyz_mm", [0.0, 0.0, 0.0]), dtype=np.float64)
        sp = trimesh.creation.icosphere(subdivisions=2, radius=radius)
        sp.apply_translation((RAS_TO_APP @ xyz))
        fname = f"nodule_{i}.glb"
        sp.export(os.path.join(out_dir, fname))
        files.append(fname)
        anchors[f"nodule_{i}"] = {
            "file": fname,
            "group": "nodules",
            "diameter_mm": round(2.0 * radius, 2),
            "score": nod.get("score"),
            "uncertainty": nod.get("uncertainty"),
        }
    return {"files": files, "anchors": anchors}


def selftest():
    try:
        import trimesh  # noqa: F401, PLC0415
    except ImportError:
        print("meshes selftest SKIP (trimesh not installed in this Python env; run via _tools/venv)")
        return 0
    lab = np.zeros((32, 32, 32), dtype=np.uint8)
    zz, yy, xx = np.ogrid[:32, :32, :32]
    lab[(xx - 12) ** 2 + (yy - 16) ** 2 + (zz - 16) ** 2 <= 6 ** 2] = 1
    lab[(xx - 22) ** 2 + (yy - 16) ** 2 + (zz - 16) ** 2 <= 4 ** 2] = 2
    affine = np.eye(4)
    with tempfile.TemporaryDirectory() as tmp:
        meta = build_from_label_volume(lab, (1.5, 1.5, 1.5), affine, {1: "liver", 2: "sacrum"}, tmp, iso_mm=1.5)
        assert "liver.glb" in meta["files"] and "sacrum.glb" in meta["files"]
        assert meta["anchors"]["liver"]["group"] == "organs"
        assert meta["anchors"]["sacrum"]["group"] == "spine"
        nod_meta = build_nodule_spheres([{"xyz_mm": [10, 20, 30], "diameter_mm": 8.0, "score": 0.9}], tmp)
        assert nod_meta["files"] == ["nodule_1.glb"]
        print(f"meshes selftest OK: {len(meta['files'])} organ glbs + {len(nod_meta['files'])} nodule glb")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("cmd", nargs="?", default="")
    a = ap.parse_args()
    if a.selftest or a.cmd == "selftest":
        raise SystemExit(selftest())
    ap.print_help()
