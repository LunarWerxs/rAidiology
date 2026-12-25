"""A doc too long for the CrAInium goes up in parts and comes back whole, or not at all.

The CrAInium is a folder here; nothing leaves this computer.

    python -m pytest tools/test_crainium_parts.py
"""
import json
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from core import crainium  # noqa: E402

DOC = "docs/efficiency/README.md"


@pytest.fixture
def cloud(monkeypatch, tmp_path):
    def cli(verb, *args):
        if verb == "base":
            return json.dumps({"home": "cloud", "base": str(tmp_path / "cloud")})
        a = dict(zip(args[::2], args[1::2]))
        to = tmp_path / "cloud" / a["--path"]
        to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(a["--file"], to)
        return "{}"
    monkeypatch.setattr(crainium, "_run_cli", cli)
    monkeypatch.setattr(crainium, "_base_cache", [])
    monkeypatch.setattr(crainium, "_SCRATCH", tmp_path / "w")
    monkeypatch.setattr(crainium, "_JOINED", tmp_path / "r")
    monkeypatch.setattr(crainium, "PART_BYTES", 1000)
    return tmp_path / "cloud" / "docs" / "efficiency"


def test_long_doc_comes_back_whole(cloud):
    text = "".join("row %d \u00e9\n" % n for n in range(500)) + "no newline at the end"
    crainium.write_doc(DOC, text)
    assert len(list(cloud.glob("README.part-*.md"))) > 3
    assert all(p.stat().st_size <= 1000 for p in cloud.glob("README.part-*.md"))
    assert crainium.read_doc(DOC) == text
    crainium.write_doc(DOC, text[:3000])          # fewer parts: the leftover ones are not read
    assert crainium.read_doc(DOC) == text[:3000]
    crainium.write_doc(DOC, "short\n")            # and one page again
    assert crainium.read_doc(DOC) == "short\n"


def test_missing_or_changed_part_is_an_error(cloud):
    crainium.write_doc(DOC, "a line of text\n" * 200)
    part = cloud / "README.part-02.md"
    kept = part.read_bytes()
    part.write_bytes(kept[15:])
    with pytest.raises(RuntimeError):
        crainium.read_doc(DOC)
    part.unlink()
    with pytest.raises(FileNotFoundError):
        crainium.read_doc(DOC)
