"""The MCP server must not end, and must refuse rather than answer on input it cannot read.

Made-up pictures only; no model weights and no network. The server is driven the way a client drives it.
"""
import io
import json
import os
import subprocess
import sys
import zipfile

import numpy as np
import pytest
from PIL import Image
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERVER = os.path.join(ROOT, "mcp", "server.py")
sys.path[:0] = [os.path.join(ROOT, "mcp"), ROOT]

import demo_scan  # noqa: E402
import server  # noqa: E402


def call(i, name, **arguments):
    return {"jsonrpc": "2.0", "id": i, "method": "tools/call", "params": {"name": name, "arguments": arguments}}


def run(asks, **env):
    """The server as a child process, fed UTF-8 as an MCP client sends it."""
    e = {k: v for k, v in os.environ.items() if k not in ("PYTHONIOENCODING", "PYTHONUTF8")}
    e.update(env, CUDA_VISIBLE_DEVICES="")
    text = "".join((a if isinstance(a, str) else json.dumps(a, ensure_ascii=False)) + "\n" for a in asks)
    r = subprocess.run([sys.executable, SERVER], input=text.encode("utf-8"), capture_output=True, env=e, timeout=60)
    return r.returncode, [json.loads(line) for line in r.stdout.decode("utf-8").splitlines()]


def said(reply):
    return json.loads(reply["result"]["content"][0]["text"])


# ---- H-03 ------------------------------------------------------------------------------------------------

def test_missing_model_is_an_answer_not_an_exit(tmp_path):
    demo_scan.write(str(tmp_path / "scan"))
    models = str(tmp_path / "Models")
    code, out = run([call(1, "read_xray", path=str(tmp_path / "scan"), series_id=demo_scan.SERIES_UID),
                     call(2, "write_findings", path=str(tmp_path / "scan"), series_id=demo_scan.SERIES_UID),
                     {"jsonrpc": "2.0", "id": 3, "method": "tools/list"}], RAIDIOLOGY_MODELS=models)
    assert code == 0 and [r["id"] for r in out] == [1, 2, 3], (code, out)
    for r in out[:2]:
        message = r["error"]["message"]
        assert "licensed" in message and os.path.join(models, "xray-fracture-detector-v1") in message, message


def test_no_reader_can_end_the_server(monkeypatch):
    def leave(_args):
        raise SystemExit("leaving")
    monkeypatch.setitem(server.BY_NAME["about"], "fn", leave)
    out = io.StringIO()
    asks = [call(1, "about"), "5", "[1]", {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}]
    server.serve(io.StringIO("".join((a if isinstance(a, str) else json.dumps(a)) + "\n" for a in asks)), out)
    replies = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [r["id"] for r in replies] == [1, 2]
    assert "leaving" in replies[0]["error"]["message"]


# ---- H-05 ------------------------------------------------------------------------------------------------

def dicom(path, modality, frames=1, preamble=True):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.7"
    meta.MediaStorageSOPInstanceUID = "1.2.826.0.1.3680043.8.498.55"
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID, ds.SOPInstanceUID = meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID
    ds.SeriesInstanceUID = "1.2.826.0.1.3680043.8.498.56"
    if modality:
        ds.Modality = modality
    if frames > 1:
        ds.NumberOfFrames = frames
    ds.Rows = ds.Columns = 32
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 8, 8, 7, 0
    ds.PixelData = np.arange(32 * 32 * frames, dtype=np.uint8).tobytes()
    if preamble:
        ds.save_as(path, enforce_file_format=True)
    else:                                       # as old equipment writes it: a bare data set
        del ds.file_meta
        ds.save_as(path, implicit_vr=True, little_endian=True)
    return path


class Reader:
    """Stands in for the detector: says "fracture" about anything it is shown."""
    def __init__(self):
        self.shown = []

    def score_images(self, paths, version, profile):
        self.shown += paths
        rows = [{"path": p, "score": 0.9, "fracture": True, "map": [0.0] * 36, "map_size": [6, 6]} for p in paths]
        return rows, {"thresholds": {"grazpedwri": 0.5, "fracatlas": 0.5}}

    score_images_with_maps = score_images


@pytest.fixture
def reader(monkeypatch):
    r = Reader()
    monkeypatch.setattr(server, "_lazy", lambda: r)
    return r


@pytest.mark.parametrize("tool", ["read_xray", "write_findings"])
@pytest.mark.parametrize("modality, frames, preamble, why", [
    ("CT", 1, True, "CT"), ("MR", 1, True, "MR"), ("MG", 1, True, "MG"), ("US", 1, False, "US"),
    ("", 1, True, "does not say"), ("DX", 3, True, "frames")])
def test_only_plain_radiographs_are_scored(tmp_path, reader, tool, modality, frames, preamble, why):
    f = dicom(str(tmp_path / "x.dcm"), modality, frames, preamble)
    with pytest.raises(ValueError, match=why):
        server.BY_NAME[tool]["fn"]({"file": f, "out": str(tmp_path / "out")})
    assert not reader.shown


@pytest.mark.parametrize("tool", ["read_xray", "write_findings"])
def test_radiographs_and_pictures_still_read(tmp_path, reader, tool):
    for modality in ("CR", "DX", "RG"):
        a = server.BY_NAME[tool]["fn"]({"file": dicom(str(tmp_path / (modality + ".dcm")), modality),
                                        "out": str(tmp_path / "out")})
        assert "could not be checked" not in a.get("note", "")
    picture = str(tmp_path / "x.png")
    Image.fromarray(np.arange(1024, dtype=np.uint8).reshape(32, 32)).save(picture)
    a = server.BY_NAME[tool]["fn"]({"file": picture, "out": str(tmp_path / "out")})
    assert "could not be checked" in a["note"]


# ---- H-20 ------------------------------------------------------------------------------------------------

def test_accented_folder_name(tmp_path):
    folder = tmp_path / "M\u00fcller_scan"
    demo_scan.write(str(folder))
    code, out = run([call(1, "find_scans", path=str(folder))])
    assert code == 0 and "result" in out[0], out
    assert said(out[0])["folder"] == str(folder) and len(said(out[0])["series"]) == 1


# ---- H-23 ------------------------------------------------------------------------------------------------

def test_no_temporary_folder_is_left(tmp_path):
    temp = tmp_path / "temp"
    temp.mkdir()
    picture = str(tmp_path / "x.png")
    Image.fromarray(np.zeros((32, 32), np.uint8)).save(picture)
    bad = str(tmp_path / "bad.zip")
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("a.dcm", b"A" * 100)
        z.writestr("b.dcm", b"B" * 100)
    raw = open(bad, "rb").read().replace(b"B" * 100, b"C" * 100)      # b.dcm no longer matches its checksum
    with open(bad, "wb") as f:
        f.write(raw)
    code, out = run([call(1, "render_slice", file=picture), call(2, "find_scans", path=bad)],
                    TEMP=str(temp), TMP=str(temp), TMPDIR=str(temp))
    assert code == 0 and "result" in out[0] and "error" in out[1], out
    assert os.listdir(temp) == []


def test_writing_beside_the_scan_makes_no_temporary_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(server.tempfile, "mkdtemp", lambda **k: pytest.fail("a folder was made for nothing"))
    assert server._destination(str(tmp_path), None) == str(tmp_path)


# ---- H-31, H-45 ------------------------------------------------------------------------------------------

UNBUILT = ("read_chest_xray", "read_mammo", "read_spine_xray", "read_lung_nodules")


def test_readers_that_cannot_read_a_scan_are_not_suggested(tmp_path):
    demo_scan.write(str(tmp_path))
    suggested = server.tool_find_scans({"path": str(tmp_path)})["next"]
    for name in UNBUILT + ("read_spine_mri",):
        assert name not in suggested, suggested
    about = server.tool_about({})["scan_types"]
    for key in ("chest_xray", "mammography", "spine_xray", "spine_mri", "lung_nodules"):
        assert "not available yet" in about[key], about[key]
    for name in UNBUILT:
        assert server.BY_NAME[name]["description"].startswith("Not available yet")
        answer = server.BY_NAME[name]["fn"]({"onnx_path": str(tmp_path / "none.onnx")})
        assert "not available yet" in answer["detail"].lower() and "export_all_onnx" not in answer["detail"]


# ---- H-26 ------------------------------------------------------------------------------------------------

def test_requirement_files_name_what_each_feature_imports():
    assert {"onnxruntime", "numpy", "pandas", "pillow", "pydicom"} <= set(server._requirements("requirements.txt"))
    assert {"torch", "nibabel", "psutil", "SimpleITK", "scipy", "pydicom"} <= set(server._requirements("requirements-ct.txt"))
    assert "scikit-image" in server._requirements("requirements-ct-outlines.txt")
    assert {"nibabel", "scipy", "scikit-image", "trimesh"} <= set(server._requirements("requirements-3d.txt"))


@pytest.mark.parametrize("module, tool, args, need", [
    ("scipy", "read_ct", {}, "requirements-ct.txt"),
    ("skimage", "read_ct", {"findings": True}, "requirements-ct-outlines.txt"),
    ("trimesh", "build_3d_meshes", {"labels_path": __file__, "out_dir": "unused"}, "requirements-3d.txt")])
def test_missing_packages_are_named_before_any_work(monkeypatch, module, tool, args, need):
    real = server.importlib.util.find_spec
    monkeypatch.setattr(server.importlib.util, "find_spec", lambda m, *a: None if m == module else real(m, *a))
    with pytest.raises(ValueError, match=need):
        server.BY_NAME[tool]["fn"](dict(args, path="nowhere", series_id="x"))


# ---- H-28 ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("args", [{}, {"prior_nodules": []}, {"current_nodules": []}, {"prior_spine": {}},
                                  {"prior_nodules": [], "current_nodules": [], "current_spine": {}}])
def test_compare_scans_refuses_half_a_comparison(args):
    with pytest.raises(ValueError, match="both"):
        server.tool_compare_scans(args)
