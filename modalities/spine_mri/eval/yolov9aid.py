"""YOLOv9-AID's lumbar MRI set (PMC12457671) as extra training rows for the disc grader (ideas 151 and 154).

Set and licence (LICENSING.md line 697): 1,110 sagittal T2 slices, five per patient, of 222 adults
scanned at the First Affiliated Hospital of Jishou University; every disc boxed with its Pfirrmann
grade (P1 to P5) and any bulge, protrusion, extrusion, high-intensity zone or Schmorl's node, drawn
by two board-certified radiologists with a senior radiologist settling disagreements; PNG with YOLO
label files. Taken as "GPL-3.0" (GitHub's licence detection, read 2026-10-11) under the share-alike
ruling of LICENSING.md: an adapted copy of these files that rAidiology shares goes out under
GPL-3.0. Only `datasets/`, `LICENSE.md` and `README.md` are used, not the repo's code. Verified on
disk: 1,110 PNGs with the 1,110 matching label files, 2,220 files; the top-level README.md is
upstream YOLOv9's, so the class map below comes from the set's own two yamls.

Class map (verified from `datasets/lumbar.yaml` and `datasets/lumbar-test.yaml`, `nc: 10`,
`names: ['P1','P2','P3','P4','P5','HIZ','S1','S2','S3','Schmorl']`): P1..P5 are Pfirrmann grades
1..5; S1 bulge, S2 protrusion, S3 extrusion; HIZ and Schmorl are ignored here. All boxes sit in YOLO
format (class, normalized centre x, y, width, height). Counted over every file the set ships, which
is the set's own totals (PMC12457671): P1 2164, P2 3261, P3 1821, P4 1752, P5 185; S1 1319,
S2 1021, S3 601; HIZ 314; Schmorl 239. Dropping the duplicated subject's second copy (below) takes
50 of those boxes with it, since those scans are byte-identical.

A file name is `patient_<n>_<subject>_<sex><age>_<slice>.png`. `n` is *not* a patient id: it takes
202 values, and 20 of them (101..120) name two different subjects, because the set's second
sub-dataset `lumbar_test` reuses that range. The `<subject>` field (numbers in the 200,000s) is
unique per scan: 222 entries cover 221 subjects, and one subject, 274858, is filed twice (as `n` 35
in `lumbar` and 109 in `lumbar_test`) with pixel-for-pixel identical slices, correlation 1.0 over
the 561x456 T2 image. So the split unit and the index's `patient` are the subject, and that
duplicate's second copy is dropped. The authors' own `lumbar/images/{train,val,test}` lists are
slice-level, not patient-level: all 79 of their val subjects and all 81 of their test subjects
reappear in their train, and 28 subjects are in both val and test, so they cannot be reused and this
module makes its own subject-level split.

Rows: one per Pfirrmann box, 9,148 in all (verified by running the index and join over the set's
labels), each graded for Pfirrmann (grade = class + 1) and for herniation joined from the S1/S2/S3
boxes *by box overlap* (IoU > 0): herniation = 1 when an S2 protrusion or S3 extrusion overlaps, 0
when only an S1 bulge overlaps or none does, which gives 1,610 herniated of 9,148. Five S1/S2/S3
boxes (all but three of them protrusions or extrusions) overlap no Pfirrmann box and are dropped,
because a row with no grade cannot enter the grader's targets; every returned row is fully graded.
`ivd` is the box's rank down its slice, not a disc across slices: a disc is boxed on each of the
five slices, so (patient, ivd) is unique per slice, not per patient, and these rows are
training-only anyway. The mismatch a 2D box forces on the grader's crops is stated with `crop_disc`.

Usage: python yolov9aid.py index      (once: writes index.csv and the locked split.json)
       python yolov9aid.py prepare    -> <work>/eval/spine_mri/yolov9aid/crops.npz, crops_index.csv
       python yolov9aid.py prepare --index-only   (rewrites index.csv alone, after a ROOT change)
       python yolov9aid.py selftest
       python yolov9aid.py load       (prints the cached dev set's size)
The stage-1 training starts from `index` then `prepare`: a run's `--extra yolov9aid` reads the cache,
which is built once and never on a machine that cannot reach Datasets/ (the junction to G:)."""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))  # the repository root
from core import paths  # noqa: E402
from crops import H, W, PLANES  # noqa: E402
from spider import ITEMS  # noqa: E402

ROOT = os.environ.get("YOLOV9AID_ROOT", os.path.join(paths.DATASETS, "public", "yolov9-aid-lumbar", "datasets"))
OUT = os.path.join(paths.WORK, "eval", "spine_mri", "yolov9aid")
INDEX = os.path.join(OUT, "index.csv")
SPLIT = os.path.join(OUT, "split.json")
SEED = 20261013         # this module's own seed, so no fold here sits on SPIDER's or LSMA's draw
FOLDS = 5
GRADE_CLASSES = set(range(5))       # P1..P5
BULGE, PRO, EXT = 6, 7, 8           # S1, S2, S3
# image subdir -> label subdir (they share names; `lumbar_test`'s only split is `test`)
PAIRS = [("lumbar/images/train", "lumbar/labels/train"), ("lumbar/images/val", "lumbar/labels/val"),
         ("lumbar/images/test", "lumbar/labels/test"), ("lumbar_test/images/test", "lumbar_test/labels/test")]
COLUMNS = ["patient", "slice", "box", "cls", "x", "y", "w", "h"]


def _overlap(a, b):
    """Two YOLO boxes describe the same disc when they overlap on both axes (IoU > 0)."""
    ix = min(a[0] + a[2] / 2, b[0] + b[2] / 2) - max(a[0] - a[2] / 2, b[0] - b[2] / 2)
    iy = min(a[1] + a[3] / 2, b[1] + b[3] / 2) - max(a[1] - a[3] / 2, b[1] - b[3] / 2)
    return ix > 0 and iy > 0


def boxes_of(rows):
    """(x, y, w, h) tuples of the box records `rows`."""
    return [(r["x"], r["y"], r["w"], r["h"]) for r in rows]


def graded(rows, fold):
    """The graded rows of one slice's boxes: one per Pfirrmann box, in the order the boxes stand down
    the slice (`ivd`), each carrying its Pfirrmann grade and its herniation flag. An S1/S2/S3 box that
    overlaps no Pfirrmann box on the slice is dropped: it has no grade to train on."""
    ps = sorted([r for r in rows if r["cls"] in GRADE_CLASSES], key=lambda r: r["y"])
    hs = boxes_of([r for r in rows if r["cls"] in (BULGE, PRO, EXT)])
    hers = [r["cls"] >= PRO for r in rows if r["cls"] in (BULGE, PRO, EXT)]
    out = []
    for i, p in enumerate(ps):
        hern = int(any(_overlap((p["x"], p["y"], p["w"], p["h"]), b) and h for b, h in zip(hs, hers)))
        out.append({**p, "ivd": i, "fold": fold, "pfirrmann": p["cls"] + 1, "herniation": hern})
    return out


def read_set():
    """Every box of the set, one row per box (COLUMNS): patient is the file name's subject field, slice
    its slice number and box the box's number within that slice. The duplicated subject 274858, filed
    under two patient numbers with identical slices, is read once."""
    rows, seen = [], set()
    for img_dir, lbl_dir in PAIRS:
        for name in sorted(os.listdir(os.path.join(ROOT, img_dir))):
            if not name.endswith(".png"):
                continue
            p = name[:-4].split("_")
            assert p[0] == "patient" and len(p) == 5, name     # patient_<n>_<subject>_<sex><age>_<slice>
            patient, slice_no = int(p[2]), int(p[4][1:])
            if (patient, slice_no) in seen:
                continue                                       # the same scan under a second patient number
            seen.add((patient, slice_no))
            with open(os.path.join(ROOT, lbl_dir, name[:-4] + ".txt"), encoding="utf-8") as f:
                for box, line in enumerate(l for l in f if l.strip()):
                    c, x, y, w, h = (float(v) for v in line.split())
                    rows.append({"patient": patient, "slice": slice_no, "box": box, "cls": int(c),
                                 "x": x, "y": y, "w": w, "h": h})
    return pd.DataFrame(rows, columns=COLUMNS)


def make_split(patients):
    """A patient-level five-fold split, seeded with this module's SEED (never SPIDER's or LSMA's)."""
    rng = np.random.default_rng(SEED)
    pts = sorted(int(p) for p in patients)
    order = [pts[i] for i in rng.permutation(len(pts))]
    assign = {p: i % FOLDS for i, p in enumerate(order)}
    return {"source": "YOLOv9-AID lumbar MRI set, PMC12457671, GPL-3.0 share-alike (LICENSING.md)",
            "seed": SEED, "folds": FOLDS,
            "rule": "the disc grader's extra training rows join every fold's training, one fold each patient's",
            "n": {"patients": len(assign),
                  "per_fold": {str(k): sum(1 for v in assign.values() if v == k) for k in range(FOLDS)}},
            "assignment": {str(p): assign[p] for p in sorted(assign)}}


def assignment():
    with open(SPLIT, encoding="utf-8") as f:
        return {int(p): v for p, v in json.load(f)["assignment"].items()}


def disc_rows(index, assign):
    """One graded row per Pfirrmann box of `index`, with its fold from `assign`. The patient ids here
    are scans in the 200,000s, above SPIDER's 1..252 and LSMA's 100,000s, so they share grader.py's
    patient column without an offset."""
    out = []
    for (patient, _), g in index.sort_values(["patient", "slice", "box"]).groupby(["patient", "slice"]):
        out.extend(graded(g.to_dict("records"), assign[int(patient)]))
    frame = pd.DataFrame(out)
    frame["localisation"] = "yolov9aid_box"
    frame["has_t1"] = 0                                        # the set is sagittal T2 only
    return frame


def crop_disc(img, row):
    """The grader's (2, PLANES, H, W) crop of one box: the same fixed 112 x 80 grid at crops.py's
    0.6 mm PIX_MM (lines 26 and 74-78) placed on the box centre, the disc's long axis in the W columns
    as crops.py puts its ap axis there (grid: columns follow ap, rows si), rotated 90 degrees when the
    box is taller than wide so the longer side takes the W columns. T1 is the zero channel and has_t1
    is 0, crops.py line 87-91's treatment of a patient with no T1. The mismatch a 2D box forces:
    (1) PLANES planes are this one 2D slice replicated, as a screenshot has no volume to step through
    by PLANE_MM, so the grader sees five identical planes where a real disc has five neighbouring
    ones; (2) no long-axis angle and no ap/si sign can be recovered without an affine (crops.py lines
    58-70), so an oblique disc is cut axis-aligned and a horizontal one is never flipped head-to-foot;
    (3) the screenshot's millimetres per pixel are unknown, 0.6 mm is assumed, so the physical window
    is right only if the scan was 0.6 mm/px; (4) the crop's placement rests on one rectangle's centre,
    not on a disc's label mask centroid as crops.py's disc_frame uses. The scaling is Series.__init__'s
    (its 1st..99th percentiles of the body) and the clip is crops.py line 91's."""
    a, cx, cy = img, row["x"] * img.shape[1], row["y"] * img.shape[0]
    u = np.arange(W) - (W - 1) / 2
    v = np.arange(H) - (H - 1) / 2
    if row["h"] > row["w"]:                                    # 90 degrees: the box's long axis -> the W columns
        col, rowc = cx + np.broadcast_to(v[:, None], (H, W)), cy - np.broadcast_to(u[None, :], (H, W))
    else:
        col, rowc = cx + np.broadcast_to(u[None, :], (H, W)), cy + np.broadcast_to(v[:, None], (H, W))
    s = ndimage.map_coordinates(a, np.stack([rowc.ravel(), col.ravel()]), order=1, mode="constant", cval=0.0)
    x = np.zeros((2, PLANES, H, W), np.float32)
    x[0] = s.reshape(H, W)[None]
    return np.clip(x, -0.5, 2.0).astype(np.float16)            # crops.py line 91


def slices():
    """(patient, slice) to the screenshot that shows it, over both sub-datasets; the second copy of a
    duplicated scan is the same picture, so either file will do."""
    m = {}
    for img_dir, _ in PAIRS:
        for name in os.listdir(os.path.join(ROOT, img_dir)):
            if name.endswith(".png"):
                p = name[:-4].split("_")
                m.setdefault((int(p[2]), int(p[4][1:])), os.path.join(img_dir, name))
    return m


def load_slice(rel):
    """A screenshot as float32, scaled to its 1st..99th percentiles of the body, as crops.py's
    Series.__init__ (lines 40-41) scales a volume."""
    a = np.asarray(Image.open(os.path.join(ROOT, rel))).astype(np.float32)
    body = a[a > 0.1 * np.percentile(a, 99)]
    lo, hi = np.percentile(body if body.size > 1000 else a, [1, 99])
    return (a - lo) / max(hi - lo, 1e-6)


def prepare(with_crops=True):
    """Turn every Pfirrmann box into the grader's crop and the index grader.py reads, under
    <work>/eval/spine_mri/yolov9aid/. The cache is written once and reused: `load_crops` only reads.
    The crops are (2, PLANES, H, W) float16 like crops.py's, so the whole set is about 1.5 GiB before
    compression. With `with_crops` false, only index.csv is rewritten."""
    index = read_set()
    os.makedirs(OUT, exist_ok=True)
    index.to_csv(INDEX, index=False)
    print("yolov9aid index:", len(index), "boxes of", index.patient.nunique(), "patients,",
          len(index.groupby(['patient', 'slice'])), "slices ->", INDEX)
    if not with_crops:
        return
    rows = disc_rows(index, assignment())
    shots = slices()
    X, idx = [], []
    for r in rows.sort_values(["patient", "slice", "ivd"]).to_dict("records"):
        img = load_slice(shots[(r["patient"], r["slice"])])
        X.append(crop_disc(img, r))
        idx.append({"patient": r["patient"], "ivd": r["ivd"], "fold": r["fold"],
                    "localisation": r["localisation"], "has_t1": r["has_t1"],
                    "t_pfirrmann": r["pfirrmann"], "t_herniation": r["herniation"]})
    frame = pd.DataFrame(idx)
    for i in ITEMS:                                            # this set gives herniation only, as lsma.py's rows
        if "t_" + i not in frame:
            frame["t_" + i] = np.nan
    np.savez_compressed(os.path.join(OUT, "crops.npz"), x=np.stack(X))
    frame.to_csv(os.path.join(OUT, "crops_index.csv"), index=False)
    print(f"yolov9aid: {len(X)} graded discs of {frame.patient.nunique()} patients, {int(frame.t_herniation.sum())} "
          f"herniated, no T1; {os.path.join(OUT, 'crops.npz')}")


def load_crops(split="dev"):
    """(crops, index) for grader.py's EXTRA, as lsma.load_crops returns them: the index carries
    patient (the subject), ivd, fold, has_t1, t_pfirrmann and t_herniation and NaN for every other
    item. The collection is training-only and has no split of its own, so only dev is answered."""
    if split != "dev":
        raise SystemExit("yolov9aid is a training-only collection: it has no %s split" % split)
    if not os.path.exists(os.path.join(OUT, "crops.npz")):
        raise SystemExit("no cache: run `python yolov9aid.py index && python yolov9aid.py prepare` first")
    return np.load(os.path.join(OUT, "crops.npz"))["x"], pd.read_csv(os.path.join(OUT, "crops_index.csv"))


def selftest():
    """CPU, synthetic, no data: the overlap join and the crop geometry on a made-up slice."""
    rows = [{"patient": 900001, "slice": 1, "box": 0, "cls": 1, "x": 0.50, "y": 0.50, "w": 0.40, "h": 0.10},  # P2, wide
            {"patient": 900001, "slice": 1, "box": 1, "cls": 7, "x": 0.50, "y": 0.50, "w": 0.08, "h": 0.04},  # S2 inside it
            {"patient": 900001, "slice": 1, "box": 2, "cls": 6, "x": 0.30, "y": 0.30, "w": 0.40, "h": 0.10},  # S1 alone
            {"patient": 900001, "slice": 1, "box": 3, "cls": 3, "x": 0.30, "y": 0.75, "w": 0.10, "h": 0.40},  # P4, tall
            {"patient": 900001, "slice": 1, "box": 4, "cls": 0, "x": 0.80, "y": 0.30, "w": 0.10, "h": 0.08}]  # P1, above
    g = graded(rows, 3)
    assert [r["ivd"] for r in g] == [0, 1, 2], g            # P1 (y .30), P2 (y .50), P4 (y .75), standing order
    assert [r["pfirrmann"] for r in g] == [1, 2, 4], g      # grade = class + 1
    assert [r["herniation"] for r in g] == [0, 1, 0], g     # the S2 overlapping P2 herniates it; S1 alone does not
    d = disc_rows(pd.DataFrame(rows), {900001: 3})          # the S1 box with no Pfirrmann box is dropped
    assert len(d) == 3 and set(d.fold) == {3} and set(d.localisation) == {"yolov9aid_box"}
    assert set(d.has_t1) == {0} and list(d.herniation) == [0, 1, 0] and list(d.pfirrmann) == [1, 2, 4]
    img = np.zeros((100, 60), np.float32)
    img[30:70, 20:40] = 1.0                                 # a bright "disc" standing up the slice
    a = (img - img.min()) / max(img.max() - img.min(), 1e-6)
    for r in g:
        c = crop_disc(a, r)
        assert c.shape == (2, PLANES, H, W) and c.dtype == np.float16, c.shape
        assert not c[1].any(), "T1 is the zero channel"
        assert np.all(c[0] == c[0, 0][None]), "every plane is the same 2D slice"
    wide = crop_disc(a, {"x": 0.5, "y": 0.5, "w": 0.4, "h": 0.1})[0, 0]
    assert wide[H // 2, W // 2] > 0.5, "a wide box's centre is the box's centre, and it is on the disc"
    assert wide[H // 2].sum() > 0 and wide[0].sum() == 0 and wide[:, 0].sum() == 0, "the window left the bar's edges"
    band = np.zeros((100, 60), np.float32)
    band[40:60, 5:55] = 1.0                                 # a bar lying across the slice
    tall = crop_disc(band, {"x": 0.5, "y": 0.5, "w": 0.1, "h": 0.4})[0, 0]  # a box taller than wide turns it
    assert (tall > 0.5).sum() > 0, "the tall box still sees the bar"
    assert ((tall > 0.5).any(0)).sum() < ((tall > 0.5).any(1)).sum(), "the long axis now runs along the W columns"
    edge = np.zeros((100, 60), np.float32)
    edge[30:70, 55:60] = 1.0                                # a bar at the picture's right edge
    c = crop_disc(edge, {"x": 0.0, "y": 0.5, "w": 0.1, "h": 0.05})[0, 0]  # a window running off its left edge
    assert c[:, :W - 6].sum() == 0 and (c[:, W - 2:] > 0.5).any(), "off the picture the window is zeroed, not wrapped"
    print("yolov9aid selftest OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["index", "prepare", "selftest", "load"])
    ap.add_argument("--index-only", action="store_true", help="prepare writes index.csv alone")
    a = ap.parse_args()
    if a.mode == "index":
        os.makedirs(OUT, exist_ok=True)
        index = read_set()
        index.to_csv(INDEX, index=False)
        s = make_split(index.patient.unique())
        with open(SPLIT, "w", encoding="utf-8") as f:
            json.dump(s, f, indent=1)
        print("yolov9aid index:", len(index), "boxes of", s["n"]["patients"], "patients,", s["n"]["per_fold"],
              "->", OUT)
    elif a.mode == "prepare":
        prepare(not a.index_only)
    elif a.mode == "selftest":
        selftest()
    else:
        x, idx = load_crops()
        print(len(x), "crops of", idx.patient.nunique(), "patients;", int(idx.t_herniation.sum()), "herniated of", len(idx))
