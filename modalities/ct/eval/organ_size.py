"""Organ size from the CT segmenter's own outlines: how big the spleen and the aorta are, in millimetres,
on CT scans from outside our own set. Spleen length for splenomegaly (README ideas 152, 146 stage 2);
aortic diameter for an aneurysm (159) and for the Mayer dissection CTAs' Table 1 diameters (160).

The model is the standing 1.5 mm segmenter, version 130 (`segmenter.py`'s own `reading` for it: floor 0.01,
prior from version 127's out-of-fold 3 mm maps). It is read the way segmenter.py reads a scan no fold
trained on: version 127's five nets average a 3 mm label map of the scan (`probabilities`, `coarse_labels`),
then version 130's five nets read the 1.5 mm scan window by window with that map as the prior (`read_fine`),
and `under_the_floor` drops the tiny islands. Nothing is tuned on an answer key. The class numbers come from
the dataset's own structure list (`datasets.structures()`, sorted, 1-based): spleen 84, aorta 3, checked
2026-10-13 against work/eval/ct/segmenter-v130/model/meta.json (`structures`, 117 names).

segmenter.py's `read_scan` refuses a 1.5 mm version and reads NIfTI only, so nothing of it is edited: this
module reads each outside scan itself (SimpleITK for DICOM series, NIfTI and NRRD), resamples it to 1.5 mm
isotropic (linear, HU), turns it into the RAS-ordered array the segmenter was trained on, and reads it there.

Sets (LICENSING.md rows 701, 703, 706; each owner-approved with its licence read at the source):

- Datasets/public/splenoct-kauh: SplenoCT_KAUH (Zenodo 15824373), 248 contrast-enhanced abdominal CTs from
  King Abdullah University Hospital, Jordan, DICOM, CC BY 4.0. Layout: `SplenoCT-KAUH dataset/<Splenomegaly |
  No splenomegaly>/<diagnosis>/<patient id>/IMG-*.dcm`. The answer key is the set's own `SplenoCT_data.xlsx`
  (Data in Brief 63:112114, PMC12546689), sheet 1: Patient_ID, the radiologist's spleen maximum dimension in
  the axial, coronal and sagittal plane (cm), Splenomegaly_Status, Diagnosis. Its call is the 14 cm rule: a
  spleen whose longest of the three planes is over 14 cm (the score checks this against the sheet).
- Datasets/public/aortaseg-60: AortaSeg-60 (Zenodo 18147026), 60 thoraco-abdominal CT and CTA scans, NIfTI,
  licence "cc-zero" at the Zenodo record (LICENSING.md row 703). Folders `<Group>_<nn>/nifti/` and
  `segmentation/`; the aneurysm group is the ten folders `Anev_01`..`Anev_10`. The set carries no diameter
  answer key, and its aorta masks are TotalSegmentator's, not hand-corrected, so it is used for the aneurysm
  yes/no only.
- Datasets/public/aortic-dissection-mayer: Mayer et al., Scientific Data 2024 (figshare 22269091), 40 type B
  dissection CTAs, NRRD (`ctaNNs/ctaNNs.nrrd`), CC BY 4.0 (LICENSING.md row 706). Expert true and false lumen
  masks (`truelumenNN.seg.nrrd`, `falselumenNN.seg.nrrd`). No file in the set carries Table 1's ascending and
  descending diameters (PMC11156948), so they come from work/eval/ct/answer_keys/mayer_table1.csv
  (patient, ascending_mm, descending_mm, slice_mm), transcribed at source by the orchestrator. Patient N is
  read as `cta%02d` (the set's own folder numbering, unverified against the paper's patient numbers).

Spleen measurements (the sheet's three planes against the array's axes, which are patient axes after the
RAS reorientation: x left-right, y front-back, z head-foot):

- extent along each patient axis, in mm: (last voxel - first voxel + 1) x 1.5 mm, over the spleen mask.
- longest 3D axis, in mm: the largest pairwise distance between the spleen's surface voxel centres, the
  diameter of their convex hull (`scipy.spatial.ConvexHull`; the furthest pair of any point cloud is a pair
  of hull vertices), plus one voxel (1.5 mm), so it runs from the outside of one surface voxel to the other.

Aorta measurements:

- centreline: `skimage.morphology.skeletonize` (scikit-image is in _tools/venv and venv-next, checked
  2026-10-13) on the aorta mask.
- widest diameter: 2 x the Euclidean distance-map maximum of the mask at the centreline points
  (`scipy.ndimage.distance_transform_edt` with the 1.5 mm spacing): the radius of the largest circle that fits
  inside the cross-section, i.e. the max-inscribed-circle diameter. Reported as the widest diameter, for each
  of the two segments.
- equivalent-area diameter: sqrt(4 A / pi) of the cross-section at each centreline point, A being the mask
  voxels in a 1.5 mm slab across the local centreline direction (PCA of the nearby centreline points), times
  the voxel area.
- ascending and descending: the centreline's highest point (largest z, head-foot) is the arch's roof; the
  centreline is split there into the branch that runs down to the lower end (ascending, the root side) and the
  branch that runs down away from it (descending). The arch band itself is not split out.

    python modalities/ct/eval/organ_size.py read --set splenoct-kauh --limit 5
    python modalities/ct/eval/organ_size.py read --set aortaseg-60
    python modalities/ct/eval/organ_size.py read --set aortic-dissection-mayer
    python modalities/ct/eval/organ_size.py score --set splenoct-kauh
    python modalities/ct/eval/organ_size.py score --set aortaseg-60
    python modalities/ct/eval/organ_size.py score --set aortic-dissection-mayer
    python modalities/ct/eval/organ_size.py selftest          CPU only, no data: an ellipsoid, a straight and a bent tube

Every new behaviour is off by default: the module writes only under work/eval/ct/organ_size/<set>/, and it
reads nothing that a run of segmenter.py depends on, so no fingerprint, meta.json or output of an existing run
changes.
"""
import argparse
import json
import math
import os
import re
import sys
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))  # the repo, as segmenter.py sets it

from core import paths  # noqa: E402

OUT = os.path.join(paths.WORK, "eval", "ct", "organ_size")
PUBLIC = os.path.join(paths.DATASETS, "public")
MAYER_KEY = os.path.join(paths.WORK, "eval", "ct", "answer_keys", "mayer_table1.csv")
SHEET = os.path.join(PUBLIC, "splenoct-kauh", "SplenoCT-KAUH dataset", "SplenoCT_data.xlsx")
MODEL_VERSION = 130                                      # the prior is read from v130's meta.json `reading`
SPLEEN_CLASS, AORTA_CLASS = 84, 3                        # sorted structure list, 1-based (verified, see above)
SPLEEN_LONG_CM = 14.0                                    # the 14 cm rule of the SplenoCT_KAUH sheet's call
# DISTRUST 111 (2026-10-13): v130's masks carry stray specks (24 of 40 SplenoCT spleens in several parts, specks of a
# few hundred voxels), and a hull over every voxel took them for the organ. The spleen is measured on its largest part;
# the aorta on its parts of MIN_PART voxels or more (3.4 mL at 1.5 mm), since a gap can split real aorta into pieces.
MIN_PART = 1000
# DISTRUST 112 (2026-10-13): the sheet's Patient_ID for the folder SPL_Leukemia_Case25 is spelt SPL_Leukemia_Cas25
SHEET_ID_FIX = {"SPL_Leukemia_Cas25": "SPL_Leukemia_Case25"}
MM = 1.5                                                 # the segmenter's grid, millimetres on every axis
WITHIN_MM = 5.0                                          # Table 1 agreement: the share within 5 mm


# ---------------------------------------------------------------- reading outside scans

def load_volume(path):
    """A scan as a RAS-ordered float32 HU array (x, y, z), resampled to 1.5 mm isotropic, plus its origin.
    `path` is a DICOM folder (a series) or one NIfTI / NRRD file. SimpleITK reads both and applies the
    DICOM rescale to HU."""
    import SimpleITK as sitk  # noqa: PLC0415

    if os.path.isdir(path):
        names = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(path)
        reader = sitk.ImageSeriesReader()
        reader.SetFileNames(names)
        img = reader.Execute()
    else:
        img = sitk.ReadImage(path)
    img = to_mm_grid(img, sitk.sitkLinear, -1024)
    arr = sitk.GetArrayFromImage(img)                    # (z, y, x) in the image's own index order
    return reorient_ras(arr, img.GetDirection()), np.array(img.GetOrigin())


def to_mm_grid(img, interpolator, default):
    """`img` resampled to 1.5 mm isotropic on its own origin and directions (SimpleITK)."""
    import SimpleITK as sitk  # noqa: PLC0415

    spacing = img.GetSpacing()
    size = [max(2, int(math.ceil(s * v / MM))) for s, v in zip(img.GetSize(), spacing)]
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing([MM, MM, MM])
    resampler.SetSize(size)
    resampler.SetOutputDirection(img.GetDirection())
    resampler.SetOutputOrigin(img.GetOrigin())
    resampler.SetInterpolator(interpolator)
    resampler.SetDefaultPixelValue(default)
    return resampler.Execute(img)


def reorient_ras(arr, direction):
    """Turn a (z, y, x) array with the image's own direction cosines (LPS) into an (x, y, z) array whose
    axes point to the patient's right, anterior and superior (RAS, the NIfTI convention the segmenter was
    trained on). Each image axis is flipped where its direction runs against RAS, and transposed to x, y, z."""
    d = np.array(direction).reshape(3, 3)
    perm, flip = [None] * 3, [False] * 3
    for i in range(3):                                   # image index i runs along column i of d
        col = np.array([-d[0, i], -d[1, i], d[2, i]])    # LPS to RAS: x and y change sign
        t = int(np.argmax(np.abs(col)))
        perm[t] = 2 - i                                  # the (z, y, x) array's axis for image index i
        flip[t] = col[t] < 0
    out = arr.transpose(perm)
    for t in range(3):
        if flip[t]:
            out = np.flip(out, axis=t)
    return np.ascontiguousarray(out.astype(np.float32))


_NETS = {}


def nets_of(version):
    """The five nets of a version, loaded once per run (segmenter.load_models), as (models, meta)."""
    import segmenter as seg  # noqa: PLC0415

    if version not in _NETS:
        _NETS[version] = seg.load_models(version, range(seg.FOLDS))
    return _NETS[version]


def read_fine(ct15):
    """The segmenter's own 1.5 mm reading of one scan (v130), with v127's coarse map as its prior, as
    segmenter.py's predict_scans reads a scan no fold trained on. Returns the class of each voxel (uint8)."""
    import torch  # noqa: PLC0415

    import segmenter as seg  # noqa: PLC0415

    seg.steady_inference()
    seg.limit_card_memory()
    models, meta = nets_of(MODEL_VERSION)
    names = meta["structures"]
    reading = seg.reading_of(meta)
    prior = seg.reading_prior(meta)                      # 127: meta.json `reading.prior_from`
    prior_models, prior_meta = nets_of(prior)
    raw = dict(prior_meta["cfg"], **prior_meta.get("reading", {}))
    overlap, trim = raw.get("overlap", seg.READING["overlap"]), raw.get("trim", seg.READING["trim"])
    lo = seg.prepare.average_down(np.rint(ct15).astype(np.int16))
    acc, _ = seg.probabilities(prior_models, lo, prior_meta["cfg"]["patch"], overlap, trim)
    coarse = seg.coarse_labels(acc).to(torch.uint8).cpu().numpy()
    del acc
    pred = seg.read_fine(models, ct15, meta["cfg"]["patch"], reading, names, coarse=coarse)
    pred = seg.under_the_floor(pred, reading["floor"], names)
    return pred.cpu().numpy().astype(np.uint8)


# ---------------------------------------------------------------- measurements (CPU, numpy/scipy/skimage)

def extent_mm(mask):
    """Span of a mask along each of its three axes, in mm: first to last voxel, both included."""
    idx = np.argwhere(mask)
    if idx.size == 0:
        return None
    return (idx.max(0) - idx.min(0) + 1) * MM


def longest_axis_mm(mask):
    """Longest 3D axis of a mask, in mm: the largest distance between two of its surface voxel centres (a pair of
    convex-hull vertices, `scipy.spatial.ConvexHull`), plus one voxel, so it runs from one outer surface to the
    other."""
    from scipy.ndimage import binary_erosion  # noqa: PLC0415
    from scipy.spatial import ConvexHull  # noqa: PLC0415
    from scipy.spatial.distance import pdist  # noqa: PLC0415

    surface = mask & ~binary_erosion(mask)
    pts = np.argwhere(surface).astype(np.float64) * MM
    if len(pts) < 4:
        return None
    hull = pts[ConvexHull(pts).vertices]
    return float(pdist(hull).max()) + MM


def _parts(mask):
    """26-connected parts of a mask: (labels, sizes), sizes[0] the background's."""
    from scipy.ndimage import label  # noqa: PLC0415

    lab, _ = label(mask, structure=np.ones((3, 3, 3), bool))
    return lab, np.bincount(lab.ravel())


def largest_part(mask):
    """The mask's largest 26-connected part (DISTRUST 111: a spleen is one piece; a speck off it is not spleen)."""
    lab, sizes = _parts(mask)
    if len(sizes) <= 2:
        return mask
    return lab == int(np.argmax(sizes[1:])) + 1


def parts_at_least(mask, voxels=MIN_PART):
    """The mask's 26-connected parts of `voxels` or more (the largest part if none is that big)."""
    lab, sizes = _parts(mask)
    if len(sizes) <= 2:
        return mask
    keep = np.nonzero(sizes[1:] >= voxels)[0] + 1
    return np.isin(lab, keep) if len(keep) else largest_part(mask)


def centreline(mask):
    """Skeleton voxels of a mask (skimage's 3D skeletonize), as an (n, 3) int array."""
    from skimage.morphology import skeletonize  # noqa: PLC0415

    return np.argwhere(skeletonize(mask))


def neighbours(points):
    """For each skeleton point, the indices of the points within one voxel step (26-neighbourhood)."""
    index = {tuple(p): i for i, p in enumerate(points)}
    out = []
    for p in points:
        found = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    j = index.get((p[0] + dx, p[1] + dy, p[2] + dz))
                    if j is not None and (dx, dy, dz) != (0, 0, 0):
                        found.append(j)
        out.append(found)
    return out


def geodesic(adj, start):
    """Steps along the skeleton from `start` to every point (breadth-first, -1 where not reached)."""
    dist = np.full(len(adj), -1)
    dist[start] = 0
    queue = [start]
    for i in queue:
        for j in adj[i]:
            if dist[j] < 0:
                dist[j] = dist[i] + 1
                queue.append(j)
    return dist


def aorta_measures(mask):
    """The aorta's widest and equivalent-area diameters along its centreline, split at the arch's roof.

    Returns {"ascending": {...}, "descending": {...}} with `widest_mm` (2 x the distance-map maximum on the
    segment, i.e. the max-inscribed-circle diameter) and `equal_area_mm` (the largest of the cross-sections'
    equivalent-area diameters on the segment), and `ok` False when the skeleton is too small to split."""
    from scipy.ndimage import distance_transform_edt  # noqa: PLC0415

    empty = {"widest_mm": None, "equal_area_mm": None}
    pts = centreline(mask)
    if len(pts) < 4:
        return {"ascending": dict(empty), "descending": dict(empty), "ok": False}
    edt = distance_transform_edt(mask, sampling=[MM, MM, MM])
    radius = edt[pts[:, 0], pts[:, 1], pts[:, 2]]
    adj = neighbours(pts)
    roof = int(np.argmax(pts[:, 2]))                     # the highest point (superior is +z)
    from_roof = geodesic(adj, roof)
    ends = [i for i in range(len(pts)) if len(adj[i]) == 1 and from_roof[i] >= 0]
    low = min(ends or np.nonzero(from_roof >= 0)[0], key=lambda i: pts[i, 2])
    # Two sides of the roof: the branch toward the skeleton's lowest end (in a chest-and-belly CTA the descending aorta's)
    # and the rest. The ascending aorta is the anterior one (RAS: +y), compared within 6 cm below the roof, so a field
    # of view that cuts the descending aorta above the aortic root still splits the right way.
    along = geodesic(adj, low)
    toward_low = (along >= 0) & (along <= along[roof])
    near = (pts[roof, 2] - pts[:, 2]) * MM <= 60
    a_side, b_side = toward_low & near, ~toward_low & near & (from_roof >= 0)
    low_is_ascending = a_side.any() and b_side.any() and pts[a_side, 1].mean() > pts[b_side, 1].mean()
    seg_of = np.where(toward_low == low_is_ascending, "ascending", "descending")
    area_d = equal_area_diameters(mask, pts, adj)
    result = {"ok": True}
    for name in ("ascending", "descending"):
        sel = (seg_of == name) & (from_roof >= 0)
        if not sel.any():
            result[name] = dict(empty)
            continue
        equal = area_d[sel]
        result[name] = {"widest_mm": float(2 * radius[sel].max()),
                        "equal_area_mm": float(np.nanmax(equal)) if np.isfinite(equal).any() else None}
    return result


def widest_mm(measures):
    """The widest diameter of an aorta over both its segments, in mm (None when neither segment has one)."""
    found = [m["widest_mm"] for m in (measures["ascending"], measures["descending"]) if m["widest_mm"] is not None]
    return max(found) if found else None


def auroc(score, label):
    """Area under the ROC curve by ranks (Mann-Whitney): the chance a positive scores above a negative."""
    from scipy.stats import rankdata  # noqa: PLC0415

    pos, neg = label == 1, label == 0
    if not pos.any() or not neg.any():
        return None
    ranks = rankdata(score)
    n1, n0 = int(pos.sum()), int(neg.sum())
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def equal_area_diameters(mask, pts, adj):
    """At each centreline point, the equivalent-area diameter of the cross-section: the mask's voxels in a
    1.5 mm slab through the point, perpendicular to the local centreline direction (PCA of the point and its
    nearby centreline points within 4 steps), times the voxel area."""
    out = np.full(len(pts), np.nan)
    for i, p in enumerate(pts):
        near = np.array(sorted(_within(adj, i, 4)))
        block = pts[near] * MM
        if len(block) < 3:
            continue
        centred = block - block.mean(0)
        t = np.linalg.svd(centred, full_matrices=False)[2][0]
        lo = np.maximum(p - 40, 0)
        hi = np.minimum(p + 41, mask.shape)
        sub = np.argwhere(mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]) + lo
        if sub.size == 0:
            continue
        rel = (sub - p) * MM
        slab = np.abs(rel @ t) <= MM / 2
        area = slab.sum() * MM * MM
        if area > 0:
            out[i] = math.sqrt(4 * area / math.pi)
    return out


def _within(adj, start, steps):
    """Skeleton points within `steps` steps of `start`, itself included."""
    seen = {start}
    frontier = [start]
    for _ in range(steps):
        frontier = [j for i in frontier for j in adj[i] if j not in seen]
        seen.update(frontier)
    return seen


def measure_all_organs(label_vol, zooms, id_to_name, fold_vols=None):
    """Per-organ millilitres and 3-axis extent (mm), with optional inter-fold uncertainty bands."""
    from scipy import ndimage  # noqa: PLC0415

    vox_ml = float(zooms[0]) * float(zooms[1]) * float(zooms[2]) / 1000.0
    out = {}
    for cls_id, sl in enumerate(ndimage.find_objects(label_vol.astype(np.int32)), start=1):
        if sl is None or cls_id not in id_to_name:
            continue
        vox = int((label_vol[sl] == cls_id).sum())
        if vox == 0:
            continue
        ext = [round(float((s.stop - s.start) * z), 1) for s, z in zip(sl, zooms)]
        rec = {"millilitres": round(float(vox * vox_ml), 2), "extent_mm": ext}
        if fold_vols:
            fvals = [float((fv == cls_id).sum() * vox_ml) for fv in fold_vols]
            rec["ml_std"] = round(float(np.std(fvals)), 2)
            rec["ml_ci95"] = [round(float(np.quantile(fvals, 0.025)), 2), round(float(np.quantile(fvals, 0.975)), 2)]
        out[id_to_name[cls_id]] = rec
    return out


# ---------------------------------------------------------------- answer keys

def read_sheet(path):
    """SplenoCT_data.xlsx's first sheet as a list of dicts (standard library only: an xlsx is a zip of XML)."""
    z = zipfile.ZipFile(path)
    shared = [re.sub(r"<[^>]+>", "", s) for s in re.findall(r"<si>(.*?)</si>", z.read("xl/sharedStrings.xml").decode("utf8"), re.S)]
    rows = []
    for row in re.findall(r"<row[^>]*>(.*?)</row>", z.read("xl/worksheets/sheet1.xml").decode("utf8"), re.S):
        vals = {}
        for attrs, body in re.findall(r"<c ([^>]*?)(?:/>|>(.*?)</c>)", row, re.S):
            ref = re.search(r'r="([A-Z]+)\d+"', attrs).group(1)
            v = re.search(r"<v>(.*?)</v>", body or "")
            if v is None:
                continue
            val = v.group(1)
            if 't="s"' in attrs:
                val = shared[int(val)]
            vals[ref] = val.strip()
        rows.append(vals)
    head = rows[0]
    cols = {k: v for k, v in head.items()}
    out = []
    for r in rows[1:]:
        out.append({cols[k]: r.get(k, "") for k in cols})
    return out


def sheet_row_fields(row):
    """The three planes in cm, the call, and the diagnosis, from a sheet row with its cleaned headers."""
    get = lambda key: next(v for k, v in row.items() if key in k.replace("\r", "").replace("\n", " "))
    planes = [float(get("(Axial)")), float(get("(Coronal)")), float(get("(Sagittal)"))]
    return planes, get("Splenomegaly_Status"), get("Diagnosis")


def read_mayer_key():
    """Mayer Table 1 (answer_keys/mayer_table1.csv): {patient: (ascending_mm, descending_mm)}."""
    if not os.path.exists(MAYER_KEY):
        raise SystemExit("%s is missing: the Table 1 diameters are not in the set, so Mayer cannot be scored yet."
                         % MAYER_KEY)
    key = {}
    with open(MAYER_KEY, encoding="utf-8") as f:
        next(f)
        for line in f:
            p, a, d = line.strip().split(",")[:3]
            key[int(p)] = (float(a), float(d))
    return key


# ---------------------------------------------------------------- the sets

def splenoct_groups(base):
    """SplenoCT_KAUH's patient folders as two lists, enlarged then not: (patient id, folder, call), sorted by diagnosis
    then patient. DISTRUST 112: a diagnosis folder may hold a folder per subtype (Myeloproliferative neoplasms: CML,
    Myelofibrosis, Polycythemia vera) with the patients one level down; those are listed in the subtype's place, so
    the order of every scan found before stays as it was."""
    groups = []
    for status in ("Splenomegaly", "No splenomegaly"):
        group = []
        for dx in sorted(os.listdir(os.path.join(base, status))):
            for pid in sorted(os.listdir(os.path.join(base, status, dx))):
                p = os.path.join(base, status, dx, pid)
                kids = sorted(os.listdir(p))
                if kids and all(os.path.isdir(os.path.join(p, k)) for k in kids):
                    group.extend((k, os.path.join(p, k), status) for k in kids)
                else:
                    group.append((pid, p, status))
        groups.append(group)
    return groups


def splenoct_sheet():
    """The sheet's rows by patient id, the id spelt as its folder is (SHEET_ID_FIX)."""
    return {SHEET_ID_FIX.get(r["Patient_ID"], r["Patient_ID"]): r for r in read_sheet(SHEET)}


def scans_of(set_name):
    """(scan id, path to read, group) for every scan of a set, from its own folder names only."""
    root = os.path.join(PUBLIC, set_name)
    if set_name == "splenoct-kauh":
        groups = splenoct_groups(os.path.join(root, "SplenoCT-KAUH dataset"))
        # Interleaved, so the first N scans hold both calls (listed one group after the other, the first 40 are all one call).
        out = [s for pair in zip(*groups) for s in pair]
        return out + groups[0][len(groups[1]):] + groups[1][len(groups[0]):]
    if set_name == "aortaseg-60":
        out = []
        for d in sorted(os.listdir(root)):
            nifti = os.path.join(root, d, "nifti")
            if os.path.isdir(nifti):
                f = next(n for n in sorted(os.listdir(nifti)) if n.endswith((".nii", ".nii.gz")))
                out.append((d, os.path.join(nifti, f), "aneurysm" if d.startswith("Anev") else "other"))
        return out
    if set_name == "aortic-dissection-mayer":
        return [("cta%02d" % n, os.path.join(root, "cta%02ds" % n, "cta%02ds.nrrd" % n), "dissection")
                for n in range(1, 41)]
    raise SystemExit("unknown set %r: read splenoct-kauh, aortaseg-60 or aortic-dissection-mayer" % set_name)


def out_dir(set_name):
    return os.path.join(OUT, set_name)


def read(a):
    """Read the set's scans with v130: save each scan's spleen and aorta masks, its 1.5 mm spacing and origin.
    Resumable: a scan with a saved file is skipped. The Mayer CTAs are read the same way; their Table 1
    diameters are the answer, not their lumen outlines (which the set also carries and this module does not use)."""
    scans = scans_of(a.set)
    scans = scans[getattr(a, "skip", 0):]                # idea 152b: leave out the 40 seen in 152's stage 1
    if a.limit:
        scans = scans[:a.limit]
    d = out_dir(a.set)
    os.makedirs(d, exist_ok=True)
    for scan_id, path, group in scans:
        target = os.path.join(d, "%s.npz" % scan_id)
        if os.path.exists(target):
            continue
        ct, origin = load_volume(path)
        pred = read_fine(ct)
        spleen, aorta = pred == SPLEEN_CLASS, pred == AORTA_CLASS
        tmp = target + ".part.npz"
        np.savez_compressed(tmp, spleen=spleen, aorta=aorta, spacing=np.array([MM, MM, MM]), origin=origin)
        os.replace(tmp, target)
        print("%s %s spleen %d vox, aorta %d vox" % (scan_id, group, int(spleen.sum()), int(aorta.sum())), flush=True)


def score(a):
    """Score the saved reads against the set's own answers, using the spleen and aorta masks v130 read."""
    d = out_dir(a.set)
    report = {"set": a.set}
    if a.set == "splenoct-kauh":
        sheet = splenoct_sheet()
        missing = sorted(set(sheet) - {scan_id for scan_id, _, _ in scans_of(a.set)})
        if missing:     # DISTRUST 112: 16 of the 248 were missed once, silently
            raise SystemExit("splenoct-kauh: %d sheet rows have no scan folder: %s" % (len(missing), ", ".join(missing[:8])))
        rows = []
        for scan_id, _, _ in scans_of(a.set)[getattr(a, "skip", 0):]:
            f = os.path.join(d, "%s.npz" % scan_id)
            if not os.path.exists(f) or scan_id not in sheet:
                continue
            spleen = np.load(f)["spleen"]
            planes, status, _ = sheet_row_fields(sheet[scan_id])
            ours = longest_axis_mm(largest_part(spleen))
            rows.append((ours / 10.0 if ours else float("nan"), max(planes), status == "Splenomegaly",
                         (ours / 10.0 > SPLEEN_LONG_CM) if ours else False))
        ok = [r for r in rows if not np.isnan(r[0])]
        ours = np.array([r[0] for r in ok])
        theirs = np.array([r[1] for r in ok])
        call = np.array([r[2] for r in ok], float)
        report.update({"n": len(ok), "auroc_longest_for_call": auroc(ours, call),
                       "median_abs_error_cm": float(np.median(np.abs(ours - theirs))),
                       "pearson_r": float(np.corrcoef(ours, theirs)[0, 1]),
                       "rule_14cm_accuracy": float(np.mean([r[3] == r[2] for r in ok])),
                       "sheet_rule_agreement": float(np.mean((theirs > SPLEEN_LONG_CM) == (call > 0.5)))})
    elif a.set == "aortaseg-60":
        ours, label = [], []
        for scan_id, _, group in scans_of(a.set):
            f = os.path.join(d, "%s.npz" % scan_id)
            if not os.path.exists(f):
                continue
            m = aorta_measures(parts_at_least(np.load(f)["aorta"]))
            if m["ok"] and widest_mm(m) is not None:
                ours.append(widest_mm(m))
                label.append(1.0 if group == "aneurysm" else 0.0)
        report.update({"n": len(ours), "auroc_widest_for_aneurysm": auroc(np.array(ours), np.array(label)),
                       "cutoff_mm": "not used: the 3.0 cm cut-off is unverified at source"})
    else:
        key = read_mayer_key()
        errs = {"ascending": [], "descending": []}
        for scan_id, _, _ in scans_of(a.set):
            f = os.path.join(d, "%s.npz" % scan_id)
            n = int(scan_id[3:5])
            if not os.path.exists(f) or n not in key:
                continue
            m = aorta_measures(parts_at_least(np.load(f)["aorta"]))
            for seg_name, col in (("ascending", 0), ("descending", 1)):
                if m[seg_name]["widest_mm"] is not None:
                    errs[seg_name].append(abs(m[seg_name]["widest_mm"] - key[n][col]))
        for seg_name, e in errs.items():
            e = np.array(e)
            report[seg_name] = {"n": len(e), "median_abs_error_mm": float(np.median(e)),
                                "share_within_5mm": float(np.mean(e <= WITHIN_MM))}
    print(json.dumps(report, indent=1))
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "score.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)


# ---------------------------------------------------------------- selftest (CPU, no data)

def _selftest_splenoct_groups():
    """DISTRUST 112: patients one folder down (a subtype folder) are found, in the subtype's place."""
    import tempfile  # noqa: PLC0415
    with tempfile.TemporaryDirectory() as d:
        for rel in ("Splenomegaly/A/p1", "Splenomegaly/M/CML/c1", "Splenomegaly/M/CML/c2", "Splenomegaly/Z/p2",
                    "No splenomegaly/A/n1"):
            os.makedirs(os.path.join(d, *rel.split("/")))
            open(os.path.join(d, *rel.split("/"), "IMG-0001.dcm"), "wb").close()
        en, no = splenoct_groups(d)
        assert [x[0] for x in en] == ["p1", "c1", "c2", "p2"], en
        assert [x[0] for x in no] == ["n1"] and all(x[2] == "Splenomegaly" for x in en), no


def selftest(a=None):
    """Synthetic shapes of known size: an ellipsoid, a straight tube and a bent tube, read as the module reads
    a scan; and SplenoCT's folder walk on a made-up tree. Nothing is read from the datasets and no model is run."""
    _selftest_splenoct_groups()
    grid = np.indices((120, 120, 120)).astype(np.float64)
    c = np.array([60, 60, 60], float)[:, None, None, None]
    semi = np.array([45.0, 30.0, 18.0])[:, None, None, None] / MM          # semi-axes 45, 30, 18 mm, in voxels
    ell = ((((grid - c) / semi) ** 2).sum(0) <= 1)
    ext = extent_mm(ell)
    assert np.allclose(ext, [90 + MM, 60 + MM, 36 + MM], atol=MM * 2), ext
    long_mm = longest_axis_mm(ell)
    assert abs(long_mm - (90 + MM)) < 2 * MM, long_mm
    # DISTRUST 111: a speck 50 mm off the ellipsoid stretches the hull; its largest part does not
    specked = ell.copy()
    specked[5:8, 5:8, 5:8] = True
    assert longest_axis_mm(specked) > 100, longest_axis_mm(specked)
    assert abs(longest_axis_mm(largest_part(specked)) - (90 + MM)) < 2 * MM
    assert largest_part(ell) is ell and parts_at_least(specked).sum() == ell.sum()

    # A straight tube of radius 10 mm: widest diameter 20 mm.
    # A straight tube along z, radius 10 mm: widest diameter 20 mm, one segment of the centreline holds it.
    zz, yy, xx = np.mgrid[0:120, 0:120, 0:120]
    x_mm, y_mm, z_mm = xx * MM, yy * MM, zz * MM
    straight = (np.hypot(x_mm - 90, y_mm - 90) <= 10) & (z_mm >= 30) & (z_mm <= 150)
    m = aorta_measures(straight)
    assert m["ok"]
    assert abs(widest_mm(m) - 20.0) < 2 * MM, m
    # DISTRUST 111: a speck above the tube's top is the mask's highest point; parts_at_least drops it before the roof
    specked = straight.copy()
    specked[60:63, 60:63, 110:113] = True                 # axis 2 is superior: 165 mm, over the top at 100
    assert int(np.argwhere(specked)[:, 2].max()) == 112
    m = aorta_measures(parts_at_least(specked))
    assert m["ok"] and abs(widest_mm(m) - 20.0) < 2 * MM, m

    # A bent tube: a half-arc of radius 40 mm in the x-z plane, tube radius 8 mm, widest diameter 16 mm.
    dist_to_arc = np.sqrt((np.hypot(x_mm - 90, z_mm - 90) - 40) ** 2 + (y_mm - 90) ** 2)
    bent = (dist_to_arc <= 8) & (z_mm >= 90)
    m = aorta_measures(bent)
    assert m["ok"]
    assert abs(widest_mm(m) - 16.0) < 2 * MM, m
    # A candy cane in the y-z plane (RAS: +y anterior): the ascending limb anterior (y 120 mm, radius 14 mm, from z 80 mm),
    # the arch (radius 10 mm) over to the descending limb posterior (y 60 mm, radius 10 mm). With the descending limb
    # reaching lower (z 15 mm, a chest-and-belly CTA) and cut above the root (z 100 mm, a chest-only one), the split
    # names the anterior, wider limb ascending both ways.
    zc, yc, xc = np.mgrid[0:120, 0:120, 0:40]
    xm, ym, zm = xc * MM, yc * MM, zc * MM
    arch = (np.sqrt((np.hypot(ym - 90, zm - 130) - 30) ** 2 + (xm - 30) ** 2) <= 10) & (zm >= 130)
    asc = (np.hypot(xm - 30, ym - 120) <= 14) & (zm >= 80) & (zm <= 130)
    for desc_from in (15, 100):
        desc = (np.hypot(xm - 30, ym - 60) <= 10) & (zm >= desc_from) & (zm <= 130)
        cane = np.ascontiguousarray((arch | asc | desc).transpose(2, 1, 0))       # (z, y, x) grid -> (x, y, z), RAS
        m = aorta_measures(cane)
        assert m["ok"], m
        assert abs(m["ascending"]["widest_mm"] - 28.0) < 2 * MM, (desc_from, m)
        assert abs(m["descending"]["widest_mm"] - 20.0) < 2 * MM, (desc_from, m)
    print("organ_size selftest: ok (ellipsoid extent %s mm, longest %.1f mm; straight tube 20 mm; bent tube 16 mm; "
          "candy cane ascending 28 mm, descending 20 mm)" % (np.round(ext, 1).tolist(), long_mm))


# ---------------------------------------------------------------- command line

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    r = sub.add_parser("read")
    r.add_argument("--set", required=True)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--skip", type=int, default=0,
                   help="leave out the first N scans of the read order (idea 152b: the 40 seen in 152's stage 1)")
    s = sub.add_parser("score")
    s.add_argument("--set", required=True)
    s.add_argument("--skip", type=int, default=0,
                   help="splenoct-kauh: leave out the first N scans of the read order (idea 152b: the 40 seen in 152's stage 1)")
    a = ap.parse_args()
    {"selftest": selftest, "read": read, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
