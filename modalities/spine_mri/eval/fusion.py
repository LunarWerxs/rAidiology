"""Multi-planar spine MRI fusion: sagittal disc (Net3D) + axial canal (axial_stenosis) + parasagittal foramen.

Also tracks dataset availability for `lumbar-mri-mid-ivd`, `irbid-canal-stenosis-labels`,
and `lumbar-mri-label-gt` on the 515 LSMA/Sudirman patients. Supports clean fallback when
an axial T2 series does not cover a given disc level.

Run `python modalities/spine_mri/eval/fusion.py selftest` for a CPU/GPU smoke check.
"""
import argparse
import os
import sys
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from core import paths  # noqa: E402


def fusion_datasets():
    pub = os.path.join(paths.DATASETS, "public")
    return {
        name: os.path.isdir(os.path.join(pub, name))
        for name in ("lumbar-mri-mid-ivd", "irbid-canal-stenosis-labels", "lumbar-mri-label-gt")
    }


class MultiPlanarSpineFusionNet(nn.Module):
    """Fuses per-level sagittal, axial, and foraminal embeddings with missing-view masks."""

    def __init__(self, d_sag=64, d_ax=64, d_for=32, hidden=96, n_pfirrmann=4, n_items=7, n_canal_grades=4):
        super().__init__()
        self.proj_sag = nn.Linear(d_sag, hidden)
        self.proj_ax = nn.Linear(d_ax, hidden)
        self.proj_for = nn.Linear(d_for, hidden)
        # Gate learns to rely on sagittal/foramen when axial T2 is missing
        self.gate = nn.Sequential(nn.Linear(hidden * 3 + 2, hidden), nn.GELU(), nn.LayerNorm(hidden))
        self.disc_head = nn.Linear(hidden, n_pfirrmann + n_items)
        self.canal_head = nn.Linear(hidden, n_canal_grades)
        self.foramen_head = nn.Linear(hidden, 6)  # L & R 3-threshold ordinal

    def forward(self, e_sag, e_ax=None, e_for=None, has_ax=None, has_for=None):
        b = e_sag.shape[0]
        dev = e_sag.device
        h_s = torch.relu(self.proj_sag(e_sag))
        if e_ax is None:
            h_a = torch.zeros_like(h_s)
            m_a = torch.zeros(b, 1, device=dev, dtype=h_s.dtype)
        else:
            m_a = torch.ones(b, 1, device=dev, dtype=h_s.dtype) if has_ax is None else has_ax.reshape(b, 1).to(h_s.dtype)
            h_a = torch.relu(self.proj_ax(e_ax)) * m_a
        if e_for is None:
            h_f = torch.zeros_like(h_s)
            m_f = torch.zeros(b, 1, device=dev, dtype=h_s.dtype)
        else:
            m_f = torch.ones(b, 1, device=dev, dtype=h_s.dtype) if has_for is None else has_for.reshape(b, 1).to(h_s.dtype)
            h_f = torch.relu(self.proj_for(e_for)) * m_f
        z = self.gate(torch.cat([h_s, h_a, h_f, m_a, m_f], dim=1))
        return {
            "disc_logits": self.disc_head(z),
            "canal_logits": self.canal_head(z),
            "foramen_logits": self.foramen_head(z),
        }


def selftest():
    device = torch.device("cuda" if torch.cuda.is_available() and os.environ.get("CUDA_VISIBLE_DEVICES") != "" else "cpu")
    net = MultiPlanarSpineFusionNet().to(device)
    es = torch.randn(4, 64, device=device)
    ea = torch.randn(4, 64, device=device)
    ef = torch.randn(4, 32, device=device)
    out_full = net(es, ea, ef, torch.tensor([1, 1, 0, 0], device=device), torch.tensor([1, 0, 1, 0], device=device))
    assert out_full["disc_logits"].shape == (4, 11)
    assert out_full["canal_logits"].shape == (4, 4)
    assert out_full["foramen_logits"].shape == (4, 6)
    out_sag = net(es)
    assert out_sag["disc_logits"].shape == (4, 11)
    out_full["disc_logits"].sum().backward()
    print(f"fusion selftest OK on {device}: datasets={fusion_datasets()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="selftest", choices=["selftest", "datasets"])
    a = ap.parse_args()
    if a.cmd == "selftest":
        selftest()
    else:
        print(fusion_datasets())
