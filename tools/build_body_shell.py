"""Build compact, clean, non-genital production GLB models for rAidiology from the
CC BY 4.0 anatomy-studio chunks in site/data/anatomy-demo/.

Outputs to site/data/models/:
  - body-male.glb        (BodyParts3D FJ2810 skin shell, aligned to skeleton.json)
  - body-female.glb      (HuBMAP HRAF0003 skin shell, centered on X/Z, feet y=0)
  - skeleton-female.glb  (HuBMAP + BoneHub female skeleton grouped like build_skeleton.py)
  - skeleton-female.json (vertebra centres, group face counts, height_mm, attribution)
  - organs-male.glb      (clean lungs, heart, liver, kidneys — zero guts/genitalia)
  - organs-female.glb    (clean lungs, heart, liver, kidneys — zero guts/genitalia)

Usage: python tools/build_body_shell.py
"""
from __future__ import annotations

import collections
import gzip
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import trimesh

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "site" / "data" / "anatomy-demo"
OUT_DIR = REPO_ROOT / "site" / "data" / "models"

EXCLUDED_SYSTEMS = {"reproductive", "pregnancy"}
EXCLUDED_PART_RE = re.compile(
    r"\b(penis|penile|testis|testicle|scrot|epididym|spermatic|seminal|prostate|"
    r"bulbourethral|corpus cavern|corpus spong|glans|prepuce|foreskin|"
    r"deferent duct|vas deferens|vagina|vulva|clitor|labia|ovary|uterus|uterine|"
    r"fallopian|cervicovaginal|mammary|nipple|areola|perineum|perineal|"
    r"bulbospongios|ischiocavernos|cremaster|anus|anal|rectum)\b",
    re.IGNORECASE,
)

ORD = {w: i + 1 for i, w in enumerate(
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth".split()
)}

SKEL_GROUPS = [
    ("skull", ["skull", "cranium", "cranial", "frontal bone", "parietal bone", "occipital bone", "temporal bone",
               "sphenoid", "ethmoid", "mandible", "maxilla", "zygomatic", "nasal bone", "lacrimal", "palatine",
               "vomer", "nasal concha", "hyoid", "incus", "malleus", "stapes", "auditory ossicle", "tooth", "jaw"]),
    ("ribcage", ["rib", "sternum", "manubrium", "xiphoid", "costal cartilage"]),
    ("shoulders", ["scapula", "clavicle"]),
    ("hands", ["carpal", "scaphoid", "lunate", "triquetr", "pisiform", "trapezium", "trapezoid", "capitate",
               "hamate", "metacarp", "of hand", "finger", "thumb", "sesamoid bone of hand", "hand"]),
    ("arms", ["humerus", "radius", "ulna"]),
    ("pelvis", ["hip bone", "ilium", "ischium", "pubis", "pelvis"]),
    ("feet", ["talus", "calcaneus", "navicular", "cuboid", "cuneiform", "metatars", "of foot", "toe",
              "sesamoid bone of foot", "tarsal", "foot"]),
    ("legs", ["femur", "patella", "tibia", "fibula"]),
]

BUDGET_SHARE = {
    "vertebra": 0.22, "sacrum": 0.02, "coccyx": 0.01, "skull": 0.16, "ribcage": 0.14,
    "shoulders": 0.05, "arms": 0.07, "hands": 0.07, "pelvis": 0.07, "legs": 0.10, "feet": 0.07, "other": 0.02,
}


def is_excluded(p: dict) -> bool:
    return p.get("system") in EXCLUDED_SYSTEMS or bool(EXCLUDED_PART_RE.search(p.get("name") or ""))


def vertebra_level(name: str) -> str | None:
    n = name.lower().strip()
    n_clean = re.sub(r"\s*\([^)]*\)\s*", "", n).strip()
    if n_clean in ("atlas", "first cervical vertebra", "c1", "c1 vertebra"):
        return "C1"
    if n_clean in ("axis", "second cervical vertebra", "c2", "c2 vertebra"):
        return "C2"
    m = re.match(r"^([ctl])(\d{1,2})(?:\s+vertebra)?$", n_clean)
    if m:
        return f"{m.group(1).upper()}{int(m.group(2))}"
    m = re.match(r"^(cervical|thoracic|lumbar)\s+vertebra\s+(\d+)$", n_clean)
    if m:
        num = int(m.group(2))
        if m.group(1) == "lumbar" and num > 5:
            return None  # BoneHub specimen has a 6th lumbar vertebra; group as 'other'
        return {"cervical": "C", "thoracic": "T", "lumbar": "L"}[m.group(1)] + str(num)
    m = re.match(r"(\w+)\s+(cervical|thoracic|lumbar)\s+vertebra", n_clean)
    if m and m.group(1) in ORD:
        return {"cervical": "C", "thoracic": "T", "lumbar": "L"}[m.group(2)] + str(ORD[m.group(1)])
    if n_clean == "sacrum":
        return "sacrum"
    if n_clean == "coccyx":
        return "coccyx"
    return None


def skel_group_of(name: str) -> str:
    lv = vertebra_level(name)
    if lv:
        return lv
    n = name.lower()
    for g, kws in SKEL_GROUPS:
        if any(k in n for k in kws):
            return g
    return "other"


def organ_group_of(p: dict) -> str | None:
    if is_excluded(p):
        return None
    sys_id = p.get("system")
    name = (p.get("name") or "").lower()
    if sys_id == "respiratory":
        if ("bronchopulmonary segment" in name or "lung" in name or "lobe of" in name or "segmental bronchial tree" in name):
            if not any(x in name for x in ("artery", "vein", "lymph", "nerve", "hilum", "pleura", "trachea", "larynx", "pharynx", "nasal", "nose")):
                return "lungs"
    elif sys_id == "cardiac":
        if not any(x in name for x in ("pericardium", "coronary", "sinus", "node", "valve", "septum", "chordae", "papillary")):
            return "heart"
        if name.strip() == "heart":
            return "heart"
    elif sys_id == "digestive":
        if "liver" in name and not any(x in name for x in ("duct", "gallbladder", "portal", "vein", "artery", "ligament", "segment")):
            return "liver"
    elif sys_id == "urinary":
        if "kidney" in name and not any(x in name for x in ("ureter", "artery", "vein", "pelvis", "calyx", "pyramids", "papilla", "capsule", "hilum", "nerve")):
            return "kidneys"
    return None


def load_chunk(cache: dict[int, bytes], manifest: dict, idx: int) -> bytes:
    if idx not in cache:
        ch = manifest["chunks"][idx]
        gz_path = SRC_DIR / ch["gzip"]
        raw = gzip.decompress(gz_path.read_bytes())
        if len(raw) != ch["bytes"]:
            raise RuntimeError(f"Unexpected size for {gz_path}: {len(raw)} != {ch['bytes']}")
        cache[idx] = raw
    return cache[idx]


def extract_mesh(cache: dict[int, bytes], manifest: dict, p: dict, scale: float = 1000.0, offset: np.ndarray | None = None) -> trimesh.Trimesh:
    buf = load_chunk(cache, manifest, p["chunk"])
    vc = int(p["vertexCount"])
    ic = int(p["indexCount"])
    pos = np.frombuffer(buf, dtype=np.float32, count=vc * 3, offset=int(p["positions"])).reshape((vc, 3)).astype(np.float64)
    pos *= scale
    if offset is not None:
        pos += offset
    idx = np.frombuffer(buf, dtype=np.uint32, count=ic, offset=int(p["indices"])).reshape((-1, 3))
    return trimesh.Trimesh(vertices=pos, faces=idx, process=False)


def simplify_mesh(mesh: trimesh.Trimesh, target_faces: int) -> trimesh.Trimesh:
    mesh.merge_vertices()
    if len(mesh.faces) > target_faces:
        try:
            mesh = mesh.simplify_quadric_decimation(face_count=target_faces)
        except Exception as exc:
            print(f"    (simplify skipped: {exc})")
    try:
        mesh.fix_normals()
    except Exception:
        pass
    return mesh


def fit_similarity(src_pts: np.ndarray, dst_pts: np.ndarray) -> tuple[float, np.ndarray, float]:
    """Uniform scale + translation least squares: dst ≈ s * src + t."""
    pm = src_pts.mean(axis=0)
    qm = dst_pts.mean(axis=0)
    dp = src_pts - pm
    dq = dst_pts - qm
    den = float(np.sum(dp * dp))
    num = float(np.sum(dp * dq))
    s = num / den if den > 1e-9 else 1.0
    t = qm - s * pm
    err = np.linalg.norm((s * src_pts + t) - dst_pts, axis=1)
    rms = float(np.sqrt(np.mean(err * err)))
    return s, t, rms


def build_male() -> None:
    print("=== Building Male assets (aligned to skeleton.json) ===")
    manifest = json.loads((SRC_DIR / "atlas-male-ccby.json").read_text(encoding="utf-8"))
    skel_info = json.loads((OUT_DIR / "skeleton.json").read_text(encoding="utf-8"))
    target_levels = skel_info["levels"]

    src_pts, dst_pts, matched = [], [], []
    for p in manifest["parts"]:
        if p.get("system") != "skeletal":
            continue
        lv = vertebra_level(p.get("name") or "")
        if lv and lv in target_levels and p.get("bounds"):
            b0, b1 = p["bounds"]
            c_mm = np.array([(b0[0] + b1[0]) / 2, (b0[1] + b1[1]) / 2, (b0[2] + b1[2]) / 2], dtype=np.float64) * 1000.0
            src_pts.append(c_mm)
            dst_pts.append(np.array(target_levels[lv], dtype=np.float64))
            matched.append(lv)

    s, t, rms = fit_similarity(np.array(src_pts), np.array(dst_pts))
    print(f"  Male vertebra alignment: {len(matched)} levels, scale={s:.6f}, offset={np.round(t, 2).tolist()}, RMS={rms:.2f} mm")
    if rms > 15.0:
        raise RuntimeError(f"Male alignment RMS too high: {rms:.2f} mm")

    cache: dict[int, bytes] = {}
    # Skin shell
    skin_part = next(p for p in manifest["parts"] if p["id"] == "FJ2810")
    skin = extract_mesh(cache, manifest, skin_part, scale=1000.0 * s, offset=t)
    orig_f = len(skin.faces)
    skin = simplify_mesh(skin, 28000)
    sc = trimesh.Scene()
    sc.add_geometry(skin, node_name="skin", geom_name="skin")
    out_skin = OUT_DIR / "body-male.glb"
    sc.export(str(out_skin))
    print(f"  body-male.glb: {orig_f} -> {len(skin.faces)} faces, {out_skin.stat().st_size / 1024:.0f} KB")

    # Clean clinical organs (lungs, heart, liver, kidneys only)
    groups: dict[str, list[trimesh.Trimesh]] = collections.defaultdict(list)
    for p in manifest["parts"]:
        g = organ_group_of(p)
        if g:
            groups[g].append(extract_mesh(cache, manifest, p, scale=1000.0 * s, offset=t))

    org_scene = trimesh.Scene()
    targets = {"lungs": 9000, "heart": 7000, "liver": 6000, "kidneys": 5000}
    for g in ("lungs", "heart", "liver", "kidneys"):
        if not groups[g]:
            print(f"  (warning: no male parts for {g})")
            continue
        merged = trimesh.util.concatenate(groups[g])
        orig = len(merged.faces)
        merged = simplify_mesh(merged, targets[g])
        org_scene.add_geometry(merged, node_name=g, geom_name=g)
        print(f"  organs-male [{g}]: {len(groups[g])} parts, {orig} -> {len(merged.faces)} faces")
    out_org = OUT_DIR / "organs-male.glb"
    org_scene.export(str(out_org))
    print(f"  organs-male.glb: {out_org.stat().st_size / 1024:.0f} KB")


def build_female() -> None:
    print("=== Building Female assets (HuBMAP/HRA + BoneHub, CC BY 4.0) ===")
    manifest = json.loads((SRC_DIR / "atlas-female-ccby.json").read_text(encoding="utf-8"))
    skin_part = next(p for p in manifest["parts"] if p["id"] == "HRAF0003")
    b0, b1 = skin_part["bounds"]
    offset = np.array([
        -((b0[0] + b1[0]) / 2) * 1000.0,
        -b0[1] * 1000.0,
        -((b0[2] + b1[2]) / 2) * 1000.0,
    ], dtype=np.float64)

    cache: dict[int, bytes] = {}
    # Skin shell (HRAF0003 only — zero nipple/areola parts)
    skin = extract_mesh(cache, manifest, skin_part, scale=1000.0, offset=offset)
    orig_f = len(skin.faces)
    skin = simplify_mesh(skin, 28000)
    sc = trimesh.Scene()
    sc.add_geometry(skin, node_name="skin", geom_name="skin")
    out_skin = OUT_DIR / "body-female.glb"
    sc.export(str(out_skin))
    height_mm = float(skin.vertices[:, 1].max() - skin.vertices[:, 1].min())
    print(f"  body-female.glb: {orig_f} -> {len(skin.faces)} faces, height={height_mm:.1f} mm, {out_skin.stat().st_size / 1024:.0f} KB")

    # Skeleton
    skel_parts: dict[str, list[trimesh.Trimesh]] = collections.defaultdict(list)
    for p in manifest["parts"]:
        if p.get("system") != "skeletal" or is_excluded(p):
            continue
        g = skel_group_of(p.get("name") or "")
        skel_parts[g].append(extract_mesh(cache, manifest, p, scale=1000.0, offset=offset))

    budget = 140000
    n_vert = sum(1 for g in skel_parts if re.match(r"^[CTL]\d+$", g))
    skel_scene = trimesh.Scene()
    info = {
        "levels": {},
        "groups": {},
        "height_mm": round(height_mm, 1),
        "floor_y": 0.0,
        "attribution": (
            "HuBMAP / HRA 3D Reference Organ Set for Female (CC BY 4.0) and "
            "BoneHub Educational Atlas Visible Human Female skeleton (CC BY 4.0); "
            "modified (parts merged and simplified) by LunarWerx"
        ),
    }
    for g, ms in sorted(skel_parts.items()):
        kind = "vertebra" if re.match(r"^[CTL]\d+$", g) else (g if g in BUDGET_SHARE else "other")
        share = BUDGET_SHARE[kind] / (max(1, n_vert) if kind == "vertebra" else 1)
        target = max(400, int(budget * share))
        mesh = trimesh.util.concatenate(ms)
        mesh = simplify_mesh(mesh, target)
        skel_scene.add_geometry(mesh, node_name=g, geom_name=g)
        info["groups"][g] = int(len(mesh.faces))
        if kind == "vertebra" or g in ("sacrum", "coccyx"):
            info["levels"][g] = [round(float(x), 1) for x in mesh.bounding_box.centroid]

    out_skel = OUT_DIR / "skeleton-female.glb"
    out_json = OUT_DIR / "skeleton-female.json"
    skel_scene.export(str(out_skel))
    out_json.write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(f"  skeleton-female.glb: {len(info['groups'])} groups, {sum(info['groups'].values())} faces, {len(info['levels'])} levels, {out_skel.stat().st_size / 1024:.0f} KB")

    # Clean clinical organs (lungs, heart, liver, kidneys only)
    groups: dict[str, list[trimesh.Trimesh]] = collections.defaultdict(list)
    for p in manifest["parts"]:
        g = organ_group_of(p)
        if g:
            groups[g].append(extract_mesh(cache, manifest, p, scale=1000.0, offset=offset))

    org_scene = trimesh.Scene()
    targets = {"lungs": 9000, "heart": 7000, "liver": 6000, "kidneys": 5000}
    for g in ("lungs", "heart", "liver", "kidneys"):
        if not groups[g]:
            print(f"  (warning: no female parts for {g})")
            continue
        merged = trimesh.util.concatenate(groups[g])
        orig = len(merged.faces)
        merged = simplify_mesh(merged, targets[g])
        org_scene.add_geometry(merged, node_name=g, geom_name=g)
        print(f"  organs-female [{g}]: {len(groups[g])} parts, {orig} -> {len(merged.faces)} faces")
    out_org = OUT_DIR / "organs-female.glb"
    org_scene.export(str(out_org))
    print(f"  organs-female.glb: {out_org.stat().st_size / 1024:.0f} KB")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_male()
    build_female()
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
