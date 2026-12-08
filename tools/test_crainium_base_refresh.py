"""base_dir() asks the CrAInium once per process, and asks again only when refresh=True.

Before the fix the docstring promised a fresh answer but a cached one was returned on every later call, with no
way to ask again. Only the CrAInium CLI is replaced here; nothing is read or written on disk.

    python -m pytest tools/test_crainium_base_refresh.py
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from core import crainium  # noqa: E402


def test_base_dir_asks_the_cli_again_only_when_refresh_is_set(monkeypatch):
    calls = []

    def fake_cli(*args):
        calls.append(args)
        return json.dumps({"home": "cloud", "base": "/docs/%d" % len(calls)})

    monkeypatch.setattr(crainium, "_run_cli", fake_cli)
    monkeypatch.setattr(crainium, "_base_cache", [])
    assert crainium.base_dir() == "/docs/1"
    assert crainium.base_dir() == "/docs/1"
    assert len(calls) == 1
    assert crainium.base_dir(refresh=True) == "/docs/2"
    assert len(calls) == 2
