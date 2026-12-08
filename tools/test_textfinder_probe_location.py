"""The text-finder probe loads the page code from its own checkout, not from one machine's path.

Run from a folder outside the checkout with no scan folders: it must load its modules and exit 0.
Before the fix it looked for a fixed D: path and failed at import on any other machine.
"""
import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def test_probe_loads_page_code_from_its_own_checkout(tmp_path):
    result = subprocess.run(
        ["node", str(REPO / "tools" / "textfinder_probe.mjs"), str(tmp_path / "out")],
        cwd=str(tmp_path), capture_output=True, text=True, timeout=120,
        env=dict(os.environ),
    )
    assert result.returncode == 0, result.stderr[-800:]
    assert "ERR_MODULE_NOT_FOUND" not in result.stderr
