"""require_card stops a CUDA device that torch cannot actually use.

Before the fix a device of type cuda passed unconditionally, so a CPU-only torch build asked for
"cuda" started training on the processor. The check now asks torch.cuda.is_available() too.
"""
import os
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import card  # noqa: E402


def _torch(available):
    cuda = types.SimpleNamespace(is_available=lambda: available)
    return types.SimpleNamespace(__version__="2.0.0+cpu", version=types.SimpleNamespace(cuda=None), cuda=cuda)


def test_cuda_device_without_a_usable_card_is_refused(monkeypatch):
    monkeypatch.delenv("RAIDIOLOGY_DEVICE", raising=False)
    device = types.SimpleNamespace(type="cuda")
    with pytest.raises(SystemExit) as stop:
        card.require_card(device, _torch(available=False))
    assert "No graphics card is in use" in str(stop.value)


def test_cuda_device_with_a_usable_card_passes(monkeypatch):
    monkeypatch.delenv("RAIDIOLOGY_DEVICE", raising=False)
    card.require_card(types.SimpleNamespace(type="cuda"), _torch(available=True))


def test_cpu_device_still_refused_without_the_cpu_setting(monkeypatch):
    monkeypatch.delenv("RAIDIOLOGY_DEVICE", raising=False)
    with pytest.raises(SystemExit):
        card.require_card(types.SimpleNamespace(type="cpu"), _torch(available=True))
