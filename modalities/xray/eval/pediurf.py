"""PediURF: the twin-view agreement signal for the X-ray detector (idea 158).

PediURF (Pediatric Ulna and Radius Fractures, figshare doi 10.6084/m9.figshare.29998954) is 10,530
children's forearm X-rays from Shenzhen Children's Hospital (2013 to 2024): a front and a side view of
each of 5,265 cases. Its licence is CC BY 4.0, as the repository's LICENSING.md's PediURF row states
it (read at figshare's API, 2026-10-11). It is fractures only, with no normal forearms and no boxes,
from one hospital, so it cannot teach a label. It can teach one thing: two views of one arm should
agree on what the bone looks like, and the detector's trunk is trained on that agreement, never on a
score.

Verified 2026-10-13 from the set's own files, without reading any label:
- Datasets/public/pediurf/ holds train.csv (4,212 case rows, `wc -l` 4,213 with the header) and
  test.csv (1,053 rows), and PediURF/train/ and PediURF/test/, each with three category folders.
- A case is one folder, named by its id (train.csv's "Separate folders labeled" column), holding
  front.jpg and side.jpg: the pair is the two files in one case folder. Two cases checked by `file`
  are JPEG (JFIF) pictures.
- This module indexes only PediURF/train/<category>/<case>/ and never opens the test folder or the
  CSVs, so the held-out cases touch nothing here.

PediURF is not in datasets.SETS or datasets.ALL, on purpose: adding it there would change the
split file, copies.find and mae_xr's pool. Its pictures are cached here in prepare.py's way (the same
read_any door, the same letterbox at 384 px, a memory-mapped uint8 array plus a json beside it, built
under a .part name and renamed last), but in the MAIN checkout's work/ folder: work/ is not in git,
and a git worktree has its own empty work/ folder. The folder is the main checkout's work folder
(the main checkout, beside Datasets/), unless RAIDIOLOGY_WORK says otherwise, the same variable
core/paths.py reads.

Commands:
    python modalities/xray/eval/pediurf.py build [--size 384] [--rebuild]
    python modalities/xray/eval/pediurf.py selftest      (CPU, synthetic pictures, no data)
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))  # the repository root
from core import paths  # noqa: E402

import prepare  # noqa: E402

ROOT = os.environ.get("PEDIURF_ROOT", os.path.join(paths.DATASETS, "public", "pediurf", "PediURF", "train"))
MAIN_REPO = os.path.join(paths.BESIDE, "rAidiology")
WORK = os.environ.get("RAIDIOLOGY_WORK", os.path.join(MAIN_REPO, "work"))
CACHE = os.path.join(WORK, "eval", "xray", "pediurf")
VIEWS = ("front.jpg", "side.jpg")


def index(root=ROOT):
    """The case pairs under `root` (a category folder of case folders each holding front.jpg and
    side.jpg), sorted by case id: [{"case", "front", "side"}]. A case with a view missing is skipped."""
    pairs = []
    if not os.path.isdir(root):
        return pairs
    for cat in sorted(os.listdir(root)):
        cat_dir = os.path.join(root, cat)
        if not os.path.isdir(cat_dir):
            continue
        for case in sorted(os.listdir(cat_dir)):
            d = os.path.join(cat_dir, case)
            front, side = (os.path.join(d, v) for v in VIEWS)
            if os.path.isfile(front) and os.path.isfile(side):
                pairs.append({"case": case, "front": front, "side": side})
    return sorted(pairs, key=lambda p: p["case"])


def cache_paths(size=prepare.SIZE, cache=CACHE):
    base = os.path.join(cache, "pediurf_%s" % size)
    return base + ".npy", base + ".json"


def _decode(job):
    """(case index, view index, pixels or None, error or None), never raises."""
    i, k, p, size = job
    try:
        return i, k, prepare.read_any(p, size)[0], None
    except Exception as e:  # noqa: BLE001  one unreadable picture is recorded, not a failed build
        return i, k, None, "%s: %s" % (type(e).__name__, e)


def build(size=prepare.SIZE, rebuild=False, root=ROOT, cache=CACHE, jobs=None):
    """Decode every pair once into `cache`: (cases, 2, H, W) uint8, view 0 the front and 1 the side.
    Returns the json dict. Resumable: a cache whose case list matches `index(root)` is kept."""
    pairs = index(root)
    images = [p[v] for p in pairs for v in ("front", "side")]
    npy, js = cache_paths(size, cache)
    if not rebuild and _current(size, images, cache) is not None:
        print("pediurf: cache already built (%s), %d cases; --rebuild to redo" % (npy, len(pairs)), flush=True)
        return json.load(open(js, encoding="utf-8"))
    if not pairs:
        raise SystemExit("pediurf: no case pairs under %s; set PEDIURF_ROOT or unpack the set there" % root)
    os.makedirs(cache, exist_ok=True)
    h, w = prepare.canvas(size)
    part = npy + ".part"
    arr = np.lib.format.open_memmap(part, mode="w+", dtype=np.uint8, shape=(len(pairs), 2, h, w))
    arr[:] = 0
    jobs_list = [(i, k, p[v], size) for i, p in enumerate(pairs) for k, v in enumerate(("front", "side"))]
    bad = {}
    with ThreadPoolExecutor(jobs or min(8, os.cpu_count() or 1)) as pool:
        for i, k, pix, err in pool.map(_decode, jobs_list):
            if pix is None:
                bad["%s/%s" % (pairs[i]["case"], VIEWS[k])] = err
            else:
                arr[i, k] = pix
    arr.flush()
    del arr
    meta = {"dataset": "pediurf", "size": str(size), "images": images, "cases": [p["case"] for p in pairs],
            "unreadable": bad}
    os.replace(part, npy)
    with open(js + ".part", "w", encoding="utf-8") as f:
        json.dump(meta, f)
    os.replace(js + ".part", js)
    print("pediurf: cache %s, %d cases, %d unreadable" % (npy, len(pairs), len(bad)), flush=True)
    return meta


def _current(size, images, cache=CACHE):
    """The json when the cache is complete and matches this image list, else None."""
    npy, js = cache_paths(size, cache)
    if not (os.path.exists(npy) and os.path.exists(js)):
        return None
    try:
        meta = json.load(open(js, encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return meta if meta.get("images") == images and str(meta.get("size")) == str(size) else None


def load(size=prepare.SIZE, root=ROOT, cache=CACHE):
    """(memory-mapped pictures, case ids) of a current cache; SystemExit with the build command when
    it is missing or no longer matches the set's files."""
    images = [p[v] for p in index(root) for v in ("front", "side")]
    npy, _ = cache_paths(size, cache)
    meta = _current(size, images, cache)
    if meta is None:
        raise SystemExit("pediurf: no current picture cache at %s; build it with: python "
                         "modalities/xray/eval/pediurf.py build" % npy)
    return np.load(npy, mmap_mode="r"), meta["cases"]


def draw(arr, n, rng):
    """`n` pairs drawn at random (with replacement across steps, without within one): a float32
    (front, side) pair of tensors-ready arrays in [0, 1], shaped (n, 1, H, W) each."""
    rows = np.sort(rng.choice(arr.shape[0], size=min(n, arr.shape[0]), replace=False))
    pix = np.asarray(arr[rows], dtype=np.float32) / 255.0
    return pix[:, 0:1], pix[:, 1:2]


def selftest():
    """CPU, synthetic pictures written to a temp folder: the index pairs two views and skips a case
    with one missing; the build writes a (cases, 2, H, W) cache and keeps it on a second call; a set
    that changed no longer matches (load refuses it); a damaged picture is recorded, not fatal; and
    PediURF stays out of datasets.SETS. The draw returns the pairs of the rows it names."""
    rng = np.random.default_rng(0)
    tmp = tempfile.mkdtemp(prefix="pediurf_selftest_")
    try:
        root, cache = os.path.join(tmp, "train"), os.path.join(tmp, "cache")
        cases = [("Distal", "0001"), ("Distal", "0002"), ("Midshaft", "0003")]
        for cat, case in cases:
            d = os.path.join(root, cat, case)
            os.makedirs(d)
            for v in VIEWS:
                Image.fromarray(rng.integers(0, 255, (48, 40), dtype=np.uint8)).save(os.path.join(d, v))
        lone = os.path.join(root, "Proximal", "0004")          # one view only: not a pair
        os.makedirs(lone)
        Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(os.path.join(lone, "front.jpg"))

        pairs = index(root)
        assert [p["case"] for p in pairs] == ["0001", "0002", "0003"], "index: %s" % pairs
        assert pairs[0]["front"].endswith("front.jpg") and pairs[0]["side"].endswith("side.jpg"), "index views"

        meta = build(size=64, root=root, cache=cache, jobs=2)
        npy, _ = cache_paths(64, cache)
        pic = np.load(npy, mmap_mode="r")
        assert pic.shape == (3, 2, 64, 64) and pic.dtype == np.uint8, "cache shape %s" % (pic.shape,)
        assert meta["unreadable"] == {} and meta["cases"] == ["0001", "0002", "0003"], "cache meta"
        assert pic[:, :, :, :].max() > 0, "cache is all zeros"
        assert build(size=64, root=root, cache=cache, jobs=2)["cases"] == meta["cases"], "second build"

        got, cases_back = load(64, root, cache)
        assert got.shape == pic.shape and cases_back == meta["cases"], "load"
        a, b = draw(got, 2, np.random.default_rng(1))
        assert a.shape == (2, 1, 64, 64) and b.shape == (2, 1, 64, 64), "draw shapes"
        assert a.max() <= 1.0 and a.min() >= 0.0, "draw range"
        rows = np.sort(np.random.default_rng(1).choice(3, size=2, replace=False))
        for j, r in enumerate(rows):
            assert np.allclose(a[j, 0], np.asarray(got[r, 0], dtype=np.float32) / 255.0), "draw row %d" % r
            assert np.allclose(b[j, 0], np.asarray(got[r, 1], dtype=np.float32) / 255.0), "draw side %d" % r

        os.remove(os.path.join(root, "Midshaft", "0003", "side.jpg"))   # the set changed under the cache
        try:
            load(64, root, cache)
            raise AssertionError("load took a cache that no longer matches the set")
        except SystemExit as e:
            assert "pediurf.py build" in str(e), "load message: %s" % e

        with open(os.path.join(root, "Distal", "0001", "front.jpg"), "wb") as f:
            f.write(b"not a picture")
        bad = build(size=64, root=root, cache=os.path.join(tmp, "cache2"), jobs=2, rebuild=True)
        assert list(bad["unreadable"]) == ["0001/front.jpg"], "damaged picture: %s" % bad["unreadable"]

        from datasets import ALL, SETS
        assert "pediurf" not in ALL and "pediurf" not in SETS, "PediURF is in datasets.SETS"
        print("selftest: PediURF indexes 3 pairs and skips a lone view, builds and resumes a 64 px cache, "
              "refuses a changed set, records a damaged picture, and stays out of datasets.SETS: ok")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="PediURF's pair index and picture cache (idea 158).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--size", type=prepare.size_arg, default=prepare.SIZE)
    b.add_argument("--rebuild", action="store_true")
    sub.add_parser("selftest")
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        selftest()
    else:
        build(a.size, a.rebuild)


if __name__ == "__main__":
    main()
