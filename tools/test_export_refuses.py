"""tools/export_all_onnx.py builds small stand-in networks, so it must refuse real checkpoints (H-45)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import export_all_onnx  # noqa: E402


@pytest.mark.parametrize("family", export_all_onnx.MODELS)
def test_refuses_with_a_clear_message(tmp_path, family):
    out = tmp_path / "x.onnx"
    with pytest.raises(SystemExit) as e:
        export_all_onnx.export_checkpoint(family, str(tmp_path / "none.pt"), str(out))
    assert "cannot export" in str(e.value) and family in str(e.value)
    assert ("export_detector_onnx.py" in str(e.value)) == (family == "fracture-detector")
    assert not out.exists()
