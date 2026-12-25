"""One command from a patient disc (any folder of DICOM files) to the web app's data folder.

    python run_pipeline.py <cd_root> <site_dir> [--work <dir>] [--outliner v2|tss]

Steps: find and classify every MR series from its headers (series.py), DICOM -> NIfTI,
the spine outline of each region's sagittal T2 (outliner.py, rAidiology's own v2, the default; TotalSpineSeg only
behind --outliner tss, for a side-by-side comparison: its weights are not cleared for commercial use, and under
RAIDIOLOGY_NO_TSS=1 tss.py refuses to import), per-level measurements, smooth 3D meshes (.glb),
de-identified JPEG stacks, and the per-slice geometry used to place image marks.
The written reading (reading.json) comes from the reading step (AI readers + adversarial
verification + a checked synthesis); make_report.py merges it in. This script does not invent it.
<work>/run.json records what this run wrote; make_report.py reads only that, so a work folder used again
never gives one scan's numbers to another.
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from core import paths  # noqa: E402
paths.use("spine_mri")
from metrics import main as measure_to_json  # noqa: E402
from labels import OUTLINE_DIR, RUN_FILE, outline_path  # noqa: E402
from series import REGION_NAME  # noqa: E402


def run(*args):
    print("+", " ".join(args), flush=True)
    subprocess.run(args, check=True)


def write_run(work, record):
    with open(os.path.join(work, RUN_FILE), "w", encoding="utf-8") as f:
        json.dump(record, f, indent=1)


def clear_site(site):
    """Remove the pictures and 3D shapes an earlier run of this pipeline wrote, and nothing else, so one person's
    scan never stays beside another's report. What it wrote is what its own two index files and names say."""
    data = os.path.join(site, "data")
    old = [os.path.join(data, "stacks", "index.json")]
    old += glob.glob(os.path.join(glob.escape(data), "stacks", "[CTLX]_*", "[0-9]*.jpg"))
    for region in REGION_NAME.values():
        folder = os.path.join(data, "meshes", region)
        if os.path.exists(os.path.join(folder, "anchors.json")):
            old += glob.glob(os.path.join(glob.escape(folder), "*.glb")) + [os.path.join(folder, "anchors.json")]
    for p in old:
        if os.path.exists(p):
            os.remove(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cd_root")
    ap.add_argument("site_dir")
    ap.add_argument("--work", default=paths.WORK)
    ap.add_argument("--outliner", choices=["v2", "tss"], default="v2",
                    help="v2: outliner.py (default, no TotalSpineSeg); tss: TotalSpineSeg, side-by-side comparison only")
    a = ap.parse_args()
    nii = os.path.join(a.work, "nifti")
    os.makedirs(a.work, exist_ok=True)
    # first of all, so a run that stops half way is never taken for the one before it
    record = {"run": uuid.uuid4().hex, "complete": False, "series": [], "metrics": {}, "meshes": {}}
    write_run(a.work, record)
    run(PY, os.path.join(paths.CORE_DICOM, "to_nifti.py"), a.cd_root, nii)
    series = json.load(open(os.path.join(nii, "series.json")))
    # one sagittal T2 per region: the one with the most slices
    sag_t2 = {}
    for s in series:
        if s["plane"] == "sagittal" and s["sequence"] == "T2":
            if s["region"] not in sag_t2 or s["count"] > sag_t2[s["region"]]["count"]:
                sag_t2[s["region"]] = s
    if not sag_t2:
        sys.exit("No sagittal T2 series found; the 3D model and measurements need one per region.")
    labels = os.path.join(a.work, OUTLINE_DIR)
    shutil.rmtree(labels, ignore_errors=True)       # never a stale file from the other outliner
    os.makedirs(labels)
    if a.outliner == "tss":
        from tss import segment as tss_segment    # only here: RAIDIOLOGY_NO_TSS=1 must never reach this import
        tss_in = os.path.join(a.work, "tss_in")
        os.makedirs(tss_in, exist_ok=True)
        for s in sag_t2.values():
            shutil.copy(os.path.join(nii, s["name"] + ".nii.gz"), tss_in)
        step2 = tss_segment(tss_in, os.path.join(a.work, "tss_out"), os.path.join(a.work, "tss_data"))
        for s in sag_t2.values():
            shutil.copy(os.path.join(step2, s["name"] + ".nii.gz"), outline_path(a.work, s["name"]))
    else:
        from outliner import segment as outline
        for s in sag_t2.values():
            print(f"+ outliner v2: {s['name']}", flush=True)
            outline(os.path.join(nii, s["name"] + ".nii.gz"), outline_path(a.work, s["name"]))
    clear_site(a.site_dir)                          # only now: the outlines worked, so there is something to put there
    for code, s in sag_t2.items():
        img = os.path.join(nii, s["name"] + ".nii.gz")
        lab = outline_path(a.work, s["name"])
        metrics = f"metrics_{s['name']}.json"
        try:
            measure_to_json(img, lab, os.path.join(a.work, metrics))
            record["metrics"][REGION_NAME[code]] = metrics
        except Exception as e:  # noqa: BLE001  the report is still made and says they are missing
            print(f"WARN no measurements for {s['name']}: {type(e).__name__}: {e}", flush=True)
        run(PY, os.path.join(HERE, "build_meshes.py"), lab, REGION_NAME[code], a.site_dir)
        with open(os.path.join(a.site_dir, "data", "meshes", REGION_NAME[code], "anchors.json"), "rb") as f:
            record["meshes"][REGION_NAME[code]] = hashlib.sha256(f.read()).hexdigest()
    run(PY, os.path.join(HERE, "build_stacks.py"), nii, labels, a.site_dir)
    run(PY, os.path.join(paths.CORE_DICOM, "geometry.py"), a.cd_root, a.site_dir, os.path.join(a.work, "geometry.json"))
    record.update(complete=True, series=[s["name"] for s in series])
    write_run(a.work, record)


if __name__ == "__main__":
    main()
