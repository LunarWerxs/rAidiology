"""One rule for where the model weights are (H-15): the launcher, the two X-ray readers and the MCP server.

Empty stand-in files in a made-up project folder; no weights and no model is loaded.
"""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "mcp"), os.path.join(ROOT, "reading", "local"),
                os.path.join(ROOT, "reading", "xray"), os.path.join(ROOT, "modalities", "xray", "eval")]
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import fracture_reader  # noqa: E402
import launcher  # noqa: E402
import onnx_reader  # noqa: E402
import server  # noqa: E402
from core import paths, weights  # noqa: E402


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A made-up project folder with a Models folder beside it."""
    for module in (weights, launcher, fracture_reader, server):
        monkeypatch.setattr(module, "ROOT", str(tmp_path / "project"))
    monkeypatch.setattr(paths, "MODELS", str(tmp_path / "Models"))
    return tmp_path


def put(folder, version=None, names=None):
    """A model folder as it is downloaded: meta.json and the five folds."""
    os.makedirs(folder, exist_ok=True)
    for name in names or ["fold%d.safetensors" % k for k in range(5)]:
        open(os.path.join(folder, name), "w").close()
    with open(os.path.join(folder, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({} if version is None else {"version": version}, f)


def reads(capsys):
    """Whether the pair reader finds both versions."""
    try:
        fracture_reader.weight_folders(None)
    except SystemExit:
        capsys.readouterr()
        return False
    return True


PAIR = (140, 141)
LAYOUTS = {
    "flat, one version alone": ([("project/models/fracture-detector", 140)], False),
    "key folder with v140 and v141": ([("project/models/fracture-detector/v%d" % v, v) for v in PAIR], True),
    "old name with v140 and v141": ([("project/models/xray-fracture-detector/v%d" % v, v) for v in PAIR], True),
    "beside the project": ([("Models/xray-fracture-detector-v%d" % v, v) for v in PAIR], True),
    "beside, key name": ([("Models/fracture-detector-v%d" % v, v) for v in PAIR], True),
    "flat v140 and v141 beside": ([("project/models/fracture-detector", 140),
                                   ("Models/xray-fracture-detector-v141", 141)], True),
    "only v140": ([("Models/xray-fracture-detector-v140", 140)], False),
    "only version 1": ([("Models/xray-fracture-detector-v1", 1)], False),
    "nothing": ([], False),
}


@pytest.mark.parametrize("name", LAYOUTS)
def test_launcher_and_reader_agree(home, capsys, name):
    folders, want = LAYOUTS[name]
    for folder, version in folders:
        put(str(home / folder), version)
    assert (launcher.installed("fracture-detector"), reads(capsys)) == (want, want)


def test_a_folder_missing_its_folds_is_not_installed(home):
    for v in PAIR:
        put(str(home / "Models" / ("xray-fracture-detector-v%d" % v)), v, names=["fold0.onnx"])
    assert not launcher.installed("fracture-detector")


def test_the_reader_says_what_a_flat_folder_lacks(home, capsys):
    put(str(home / "project/models/fracture-detector"), 140)
    with pytest.raises(SystemExit):
        fracture_reader.weight_folders(None)
    assert "v140/ and v141/" in capsys.readouterr().out


@pytest.mark.parametrize("key, folder", [
    ("mammography", "project/models/mammography"), ("mammography", "Models/mammo-v211"),
    ("mammography", "Models/mammography-v3"), ("chest-xray", "project/models/chest-xray/v2"),
    ("lung-nodules", "Models/nodule-det-v4")])
def test_launcher_finds_the_other_models(home, key, folder):
    assert not launcher.installed(key)
    put(str(home / folder))
    assert launcher.installed(key)


@pytest.mark.parametrize("folder", ["project/models/fracture-detector", "project/models/fracture-detector/v1",
                                    "project/models/xray-fracture-detector/v1", "Models/xray-fracture-detector-v1"])
def test_server_reader_finds_version_1(home, folder):
    put(str(home / folder), 1, names=["ensemble.onnx"])
    assert os.path.samefile(onnx_reader.model_dir(1), home / folder)


def test_server_reader_does_not_take_another_version_for_1(home):
    for v in PAIR:
        put(str(home / "Models" / ("xray-fracture-detector-v%d" % v)), v)
    with pytest.raises(RuntimeError) as e:
        onnx_reader.session(1)
    said = str(e.value)
    assert "140 and 141" in said and "version 1" in said and "nothing was read" in said, said


@pytest.mark.parametrize("names", [("mammography-v99", "mammo-v216"), ("mammo-v99", "mammography-v216")])
def test_server_takes_the_highest_number(home, names):
    for name in names:
        put(str(home / "Models" / name), names=["ensemble.onnx"])
    found = server._find_model_onnx("mammography")
    assert os.path.basename(os.path.dirname(found)).endswith("v216"), found
