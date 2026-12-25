"""A spine report holds only numbers from its own scan, and storage order does not change a grade.

Made-up volumes and DICOM files only; no model weights, no graphics card.
"""
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
SPINE = ROOT / "modalities" / "spine_mri"
os.environ.setdefault("RAIDIOLOGY_NO_TSS", "1")
sys.path[:0] = [str(SPINE / "eval"), str(SPINE), str(ROOT), str(ROOT / "core" / "dicom")]


# ---- H-35: the grader reads any axis order ----

def _pir_study(folder):
    """A made-up sagittal scan and disc labels, stored PIR."""
    from crops import LEVEL_ID
    aff = np.array([[0, 0, 3.3, -20], [-0.9, 0, 0, 60], [0, -0.9, 0, 80], [0, 0, 0, 1]], float)
    lab = np.zeros((90, 140, 13), np.uint16)
    for level, row in (("L3-L4", 30), ("L4-L5", 65), ("L5-S1", 100)):
        lab[30:60, row:row + 9, 3:10] = LEVEL_ID[level]
    i, j, k = np.indices(lab.shape)
    img = (200 + i + 2 * j + 7 * k + 300 * (lab > 0) * (i < 45)).astype(np.float32)
    paths = {}
    for name, a in (("t2", img), ("lab", lab), ("t1", img[::-1].copy())):
        paths[name] = str(folder / f"{name}.nii.gz")
        nib.save(nib.Nifti1Image(a, aff), paths[name])
    return paths


def _stored_as(path, codes, out):
    o = nib.orientations
    im = nib.load(path)
    nib.save(im.as_reoriented(o.ornt_transform(o.io_orientation(im.affine), o.axcodes2ornt(codes))), out)
    return out


def test_grader_crops_do_not_depend_on_axis_order(tmp_path, monkeypatch):
    import grader
    seen = []

    def logits(nets, x, has_t1):
        seen.append(x[0].copy())
        return x

    meta = {"temperature": 1.0, "thresholds": {b: 0.5 for b in grader.ITEMS}}
    monkeypatch.setattr(grader, "load_grader", lambda v: (None, meta))
    monkeypatch.setattr(grader, "logits", logits)
    monkeypatch.setattr(grader, "decode", lambda z, t: (np.array([1]), np.zeros((1, len(grader.ITEMS))), np.zeros((1, 5))))
    pir = _pir_study(tmp_path)
    runs = {}
    for codes in ("PIR", "RAS", "PSR", "LAS"):
        p = {k: _stored_as(v, codes, str(tmp_path / f"{codes}_{k}.nii.gz")) for k, v in pir.items()}
        seen.clear()
        grader.patient(1, p["t2"], p["lab"], p["t1"])
        runs[codes] = np.stack(seen)
    assert len(runs["PIR"]) == 3
    for codes, x in runs.items():
        assert np.allclose(x, runs["PIR"], atol=2e-3), codes


# ---- H-06: one scan's numbers never reach another's report ----

def _dicom_study(folder, description, height, study="MRI LUMBAR SPINE", number=3):
    """A made-up sagittal T2 of 9 slices whose first pixel value says how tall the fake outliner draws the disc."""
    import pydicom
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    from series import MR_STORAGE
    folder.mkdir()
    uid = generate_uid()
    for k in range(9):
        d = Dataset()
        d.SOPClassUID, d.SOPInstanceUID, d.SeriesInstanceUID = MR_STORAGE, generate_uid(), uid
        d.StudyInstanceUID, d.Modality = "1.2.3", "MR"
        d.StudyDescription, d.SeriesDescription, d.SeriesNumber = study, description, number
        d.ImageOrientationPatient, d.ImagePositionPatient = [0, 1, 0, 0, 0, -1], [-13.2 + 3.3 * k, -32, 32]
        d.PixelSpacing, d.SliceThickness = [1, 1], 3.0
        d.RepetitionTime, d.EchoTime = 3000, 100
        d.Rows = d.Columns = 64
        d.SamplesPerPixel, d.PhotometricInterpretation, d.InstanceNumber = 1, "MONOCHROME2", k + 1
        d.BitsAllocated, d.BitsStored, d.HighBit, d.PixelRepresentation = 16, 16, 15, 0
        px = (np.arange(64 * 64).reshape(64, 64) % 251 + 100).astype(np.uint16)
        px[0, 0] = height
        d.PixelData = px.tobytes()
        d.file_meta = FileMetaDataset()
        d.file_meta.MediaStorageSOPClassUID, d.file_meta.MediaStorageSOPInstanceUID = d.SOPClassUID, d.SOPInstanceUID
        d.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        d.save_as(str(folder / f"{k}.dcm"), enforce_file_format=True)
    return str(folder)


def _fake_outliner(t2, out):
    img = nib.load(t2)
    height = int(np.asarray(img.dataobj)[0, 0, 0])
    lab = np.zeros(img.shape, np.uint16)
    lab[15:40, 30:30 + height, 1:8] = 95      # disc L4-L5
    lab[42:50, 10:55, 1:8] = 2                # canal
    nib.save(nib.Nifti1Image(lab, img.affine), out)


def _pipeline(monkeypatch, cd, site, work):
    import run_pipeline
    monkeypatch.setitem(sys.modules, "outliner", types.SimpleNamespace(segment=_fake_outliner))
    monkeypatch.setattr(sys, "argv", ["run_pipeline.py", cd, str(site), "--work", str(work)])
    run_pipeline.main()


def _report(tmp_path, site, work):
    import make_report
    reading = tmp_path / "reading.json"
    reading.write_text(json.dumps({"regions": [{"id": "lumbar"}], "findings": [],
                                   "levels": [{"region": "lumbar", "level": "L4-L5", "status": "normal"}]}))
    make_report.main(str(reading), str(site), str(work / "geometry.json"))
    return json.loads((site / "data" / "report.json").read_text(encoding="utf-8"))


def test_a_work_folder_used_again_gives_each_report_its_own_numbers(tmp_path, monkeypatch):
    work, site = tmp_path / "work", tmp_path / "site"
    _pipeline(monkeypatch, _dicom_study(tmp_path / "a", "SAG T2", 8), site, work)
    first = _report(tmp_path, site, work)["levels"][0]["measure"]
    run_a = json.loads((work / "run.json").read_text()) if (work / "run.json").exists() else {}
    grades = {"L4-L5": {"pfirrmann": 5, "pfirrmann_confidence": 0.9}}
    (work / "specialist.json").write_text(json.dumps(
        {"run": run_a.get("run"), "method": "m", "not_blind": False, "levels": grades, "scorecard": {}}))
    (work / "sct_compression.json").write_text(json.dumps(
        {"run": run_a.get("run"), "levels": {"L4-L5": {"cord_compression_ratio_hc": 40}}}))
    assert _report(tmp_path, site, work)["levels"][0]["specialist"]["pfirrmann"] == 5      # its own run's: kept

    # the same series description and number as far as a lower-case export goes
    _pipeline(monkeypatch, _dicom_study(tmp_path / "b", "t2_tse_sag", 16), site, work)
    second = _report(tmp_path, site, work)
    level = second["levels"][0]
    assert level["measure"]["disc_height_mm"] > first["disc_height_mm"] + 4, (first, level)
    assert "specialist" not in level and "scorecard" not in second


def test_nothing_of_an_earlier_scan_stays_in_the_site(tmp_path):
    import run_pipeline

    def put(*parts):
        p = tmp_path.joinpath("site", "data", *parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("[]")
        return p

    old = [put("stacks", "index.json"), put("stacks", "L_SAG_T2", "00.jpg"), put("stacks", "C_AX_T2_AI", "101.jpg"),
           put("meshes", "lumbar", "anchors.json"), put("meshes", "lumbar", "L3.glb")]
    others = [put("report.sample.json"), put("models", "body.glb"), put("meshes", "chest", "rib.glb")]
    run_pipeline.clear_site(str(tmp_path / "site"))
    assert not any(p.exists() for p in old) and all(p.exists() for p in others)


def test_a_missing_measurement_is_said(tmp_path, monkeypatch):
    work, site = tmp_path / "work", tmp_path / "site"
    _pipeline(monkeypatch, _dicom_study(tmp_path / "a", "SAG T2", 8), site, work)
    (work / "run.json").write_text(json.dumps(dict(json.loads((work / "run.json").read_text()), metrics={})))
    r = _report(tmp_path, site, work)
    assert "measure" not in r["levels"][0]
    assert r["method"]["limitations"] == ["Automated measurements are missing for: lumbar L4-L5."]


def test_a_stopped_run_or_another_scans_site_is_refused(tmp_path, monkeypatch):
    work, site = tmp_path / "work", tmp_path / "site"
    _pipeline(monkeypatch, _dicom_study(tmp_path / "a", "SAG T2", 8), site, work)
    _pipeline(monkeypatch, _dicom_study(tmp_path / "b", "SAG T2", 16), site, tmp_path / "work2")
    with pytest.raises(SystemExit):
        _report(tmp_path, site, work)          # work holds scan A, the site folder now holds scan B
    (work / "run.json").write_text(json.dumps({"run": "x", "complete": False}))
    with pytest.raises(SystemExit):
        _report(tmp_path, site, work)


def test_two_series_with_one_description_keep_their_own_files(tmp_path):
    from series import plain_name, scan
    for sub in ("x", "y"):
        (tmp_path / "cd").mkdir(exist_ok=True)
        _dicom_study(tmp_path / "cd" / sub, "SAG T2", 8)
    names = [s["name"] for s in scan(str(tmp_path / "cd"))]
    assert len(set(names)) == 2 and {plain_name(n) for n in names} == {"L_S03_SAG_T2"}


@pytest.mark.parametrize("want, study, body, series_desc", [
    ("T", "MRI THORACIC SPINE", "TSPINE", "SAG T2"),
    ("T", "MRI THORACIC SPINE", "", "t2_tse_sag"),
    ("T", "", "TSPINE", "SAG T2"),
    ("L", "MRI CERVICAL AND LUMBAR SPINE", "", "t2_sag_lumbar"),
    ("L", "MRI CERVICAL AND LUMBAR SPINE", "LSPINE", "SAG T2"),
    ("C", "MRI CERVICAL AND LUMBAR SPINE", "CSPINE", "SAG T2"),
    ("L", "MRI WHOLE SPINE", "", "SAG T2 L-SPINE"),
    ("C", "MRI C SPINE", "", "SAG T2"),
    ("L", "THORACOLUMBAR", "", "SAG T2"),
    ("X", "MRI CERVICAL AND LUMBAR SPINE", "SPINE", "SAG T2"),
])
def test_region_is_read_from_whole_words(want, study, body, series_desc):
    from series import region_of
    d = types.SimpleNamespace(StudyDescription=study, BodyPartExamined=body, SeriesDescription=series_desc)
    assert region_of(d) == want


# ---- H-47: the two picture tools run ----

def test_the_grid_crop_and_label_check_run(tmp_path):
    from PIL import Image
    png = tmp_path / "png" / "SAG"
    png.mkdir(parents=True)
    Image.new("L", (64, 64), 90).save(png / "03.png")
    (tmp_path / "png" / "series_meta.json").write_text(json.dumps({"SAG": {"pixel_spacing": [0.5, 0.5]}}))
    lab = np.zeros((32, 32, 2), np.uint8)
    lab[8:20, 8:14, :] = 95
    nib.save(nib.Nifti1Image(np.arange(lab.size, dtype=np.int16).reshape(lab.shape), np.eye(4)), tmp_path / "i.nii.gz")
    nib.save(nib.Nifti1Image(lab, np.eye(4)), tmp_path / "l.nii.gz")
    env = dict(os.environ, READER_PNG=str(tmp_path / "png"))
    for script, args in ((ROOT / "core" / "reading" / "gridcrop.py", [tmp_path / "grid.png", 0, 0, 40, 40, 4, "SAG:3"]),
                         (SPINE / "qc_overlay.py", [tmp_path / "i.nii.gz", tmp_path / "l.nii.gz", tmp_path / "qc.png", 0])):
        subprocess.run([sys.executable, str(script), *map(str, args)], check=True, env=env)
    assert (tmp_path / "grid.png").exists() and (tmp_path / "qc.png").exists()


# ---- H-44: a mesh sits where its labels are, however thick the slices ----

def _box_mesh(which, step):
    """A 36 x 30 x 24 mm box on a grid with 0.7 mm pixels and `step` mm slices -> (mesh, true centre) in app mm."""
    dims = (80, 80, int(round(60 / step)))
    lo, n = (10, 14), int(round(24 / step))
    k = dims[2] // 2 - n // 2
    mask = np.zeros(dims, bool)
    mask[lo[0]:lo[0] + 51, lo[1]:lo[1] + 43, k:k + n] = True
    zooms, aff = (0.7, 0.7, step), np.diag([0.7, 0.7, step, 1.0])
    if which == "spine":
        import build_meshes
        mesh = build_meshes.surface(mask, zooms, aff, np.zeros(3), 10 ** 6)
    else:
        from core import meshes
        mesh = meshes.surface_mesh(mask, zooms, aff, np.zeros(3), iso_mm=0.7, target_faces=0)
    ras = np.array([0.7 * (lo[0] + 25), 0.7 * (lo[1] + 21), step * (k + (n - 1) / 2)])
    return mesh, np.array([-ras[0], ras[2], ras[1]])


@pytest.mark.parametrize("which", ["spine", "core"])
@pytest.mark.parametrize("step", [1.0, 3.3, 5.0])
def test_a_mesh_is_centred_on_its_box(which, step):
    mesh, centre = _box_mesh(which, step)
    assert np.abs(mesh.bounds.mean(0) - centre).max() < 0.3, mesh.bounds.mean(0) - centre
    assert abs(mesh.extents[0] - 51 * 0.7) < 1.0, mesh.extents          # front to back and side to side: the pixel axes
    assert abs(mesh.extents[2] - 43 * 0.7) < 1.0, mesh.extents


@pytest.mark.parametrize("which", ["spine", "core"])
def test_a_single_slice_still_makes_a_mesh(which):
    mask = np.zeros((20, 20, 1), bool)
    mask[5:15, 5:15] = True
    args = (mask, (0.7, 0.7, 5.0), np.eye(4), np.zeros(3))
    if which == "spine":
        import build_meshes
        mesh = build_meshes.surface(*args, 10 ** 6)
    else:
        from core import meshes
        mesh = meshes.surface_mesh(*args, iso_mm=0.7, target_faces=0)
    assert np.isfinite(mesh.vertices).all() and abs(mesh.bounds.mean(0)[1]) < 0.3     # app Y is the slice axis here


# ---- H-48: a test score belongs to the version it was measured on ----

@pytest.mark.parametrize("recorded, version, scored", [
    (None, 1, True),            # final_eval.json from before the version was recorded: version 1 was scored
    (None, 146, False),
    ([146], 146, True),
    ([146], 1, False),
    ([144, 145, 146], 146, False),
])
def test_only_the_scored_grader_version_gets_the_score(tmp_path, recorded, version, scored):
    import specialist
    (tmp_path / "eval").mkdir()
    state = {"ship": {"grader": {"ships": True}}, **({} if recorded is None else {"grader_versions": recorded})}
    (tmp_path / "eval" / "final_eval.json").write_text(json.dumps(state))
    (tmp_path / "specialist.json").write_text("{}")
    grades = {"L4-L5": {"pfirrmann": 3, "pfirrmann_probs": [0, 0, 1, 0, 0], "items": {}}}
    out = specialist.write_shipped(str(tmp_path), version, lambda *a: grades)
    assert (out is not None) is scored
    assert (tmp_path / "specialist.json").exists() is scored         # an earlier file never stays behind
