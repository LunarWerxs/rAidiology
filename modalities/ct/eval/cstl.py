"""Longitudinal lung CT nodule pair loader & VDT computation (CSTL / NLST new-lesion).

Provides volume doubling time (VDT), delta-diameter, and a Siamese 3D growth
model (`LongitudinalMalignancyNet`) that fuses baseline t0, follow-up t1, and
exact delta features so malignancy prediction does not rely on snapshot size alone.

Run `python modalities/ct/eval/cstl.py selftest` for a CPU smoke check.
"""
import argparse
import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F


def volume_doubling_time_days(d0_mm, d1_mm, days_between):
    """Spherical-assumption volume doubling time in days (Schwartz formula).

    Returns None when days_between <= 0, diameters invalid, or nodule shrank/unchanged.
    """
    if d0_mm <= 0 or d1_mm <= 0 or days_between <= 0:
        return None
    if d1_mm <= d0_mm * 1.001:
        return None
    ratio_v = (d1_mm / d0_mm) ** 3
    return float(days_between * math.log(2.0) / math.log(ratio_v))


def growth_features(d0_mm, d1_mm, days_between):
    """Normalized scalar growth vector: [log(d0), delta_d_mm, inv_vdt_per_year]."""
    log_d0 = math.log(max(float(d0_mm), 0.5))
    delta_d = float(d1_mm) - float(d0_mm)
    vdt = volume_doubling_time_days(float(d0_mm), float(d1_mm), float(days_between))
    growth_rate = 0.0 if vdt is None else min(365.0 / max(vdt, 1.0), 10.0)
    return [log_d0, delta_d, growth_rate]


class LongitudinalMalignancyNet(nn.Module):
    """Siamese 3D encoder + delta feature fusion for paired (t0, t1) 48^3 nodule crops."""

    def __init__(self, widths=(16, 32, 64, 128), n_meta=3):
        super().__init__()
        layers = []
        c = 1
        for w in widths:
            layers.extend([
                nn.Conv3d(c, w, 3, stride=2, padding=1, bias=False),
                nn.GroupNorm(min(8, w), w),
                nn.LeakyReLU(0.01, inplace=True),
            ])
            c = w
        self.encoder = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Linear(c * 2 + n_meta, 64),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def _encode(self, x):
        f = self.encoder(x)
        return F.adaptive_avg_pool3d(f, 1).flatten(1)

    def forward(self, x0, x1, meta):
        f0 = self._encode(x0)
        f1 = self._encode(x1)
        return self.head(torch.cat([f1, f1 - f0, meta], dim=1)).squeeze(-1)


def selftest():
    vdt = volume_doubling_time_days(6.0, 6.0 * (2.0 ** (1.0 / 3.0)), 180.0)
    assert vdt is not None and abs(vdt - 180.0) < 0.5, f"expected VDT ~180d, got {vdt}"
    assert volume_doubling_time_days(8.0, 7.5, 120.0) is None
    device = torch.device("cuda" if torch.cuda.is_available() and os.environ.get("CUDA_VISIBLE_DEVICES") != "" else "cpu")
    net = LongitudinalMalignancyNet(widths=(8, 16, 32, 48)).to(device)
    x0 = torch.randn(2, 1, 32, 32, 32, device=device)
    x1 = torch.randn(2, 1, 32, 32, 32, device=device)
    meta = torch.tensor([growth_features(6.0, 8.0, 180.0), growth_features(8.0, 8.0, 365.0)],
                        dtype=torch.float32, device=device)
    out = net(x0, x1, meta)
    assert out.shape == (2,)
    out.sum().backward()
    print(f"cstl selftest OK on {device}: VDT={vdt:.1f}d, out={out.detach().cpu().tolist()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="selftest", choices=["selftest"])
    ap.parse_args()
    selftest()
