"""Stage-2 ROI-cropped 3D pathology/implant specialist heads for CT.

Instead of bloating TotalSegmentator's 118-class taxonomy, this module trains
and runs compact ROI-conditioned 3D U-Nets around coarse organ masks (e.g.
kidney cysts/masses, liver lesions, pleural/pericardial effusions, hip implants)
using commercial-clean CC BY 4.0 datasets.

Supported dataset specs (resolved from Datasets/public/ or env overrides):
- radboud-kidney-abnormality (kidney_cyst / kidney_mass)
- ts-liver-lesions (liver_lesion)
- ts-pleural-pericard-effusion (pleural_effusion / pericardial_effusion)
- ts-hip-implant (hip_implant)
- pediatric-ct-seg, hvm-liver-vessels, amos

Run `python modalities/ct/eval/pathology_head.py selftest` for a CPU smoke check.
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from core import paths  # noqa: E402

SPECIALISTS = {
    "kidney_lesion": {
        "datasets": ["radboud-kidney-abnormality"],
        "coarse_organs": ["kidney_left", "kidney_right"],
        "classes": ["background", "kidney_cyst", "kidney_mass"],
        "margin_vox": 12,
    },
    "liver_lesion": {
        "datasets": ["ts-liver-lesions", "hvm-liver-vessels"],
        "coarse_organs": ["liver"],
        "classes": ["background", "liver_lesion"],
        "margin_vox": 16,
    },
    "effusion": {
        "datasets": ["ts-pleural-pericard-effusion"],
        "coarse_organs": ["lung_left", "lung_right", "heart"],
        "classes": ["background", "pleural_effusion", "pericardial_effusion"],
        "margin_vox": 16,
    },
    "hip_implant": {
        "datasets": ["ts-hip-implant"],
        "coarse_organs": ["hip_left", "hip_right", "femur_left", "femur_right"],
        "classes": ["background", "hip_implant"],
        "margin_vox": 16,
    },
}


def discover_datasets(public_root=None):
    base = public_root or os.path.join(paths.DATASETS, "public")
    found = {}
    for name, spec in SPECIALISTS.items():
        found[name] = {
            ds: os.path.isdir(os.path.join(base, ds))
            for ds in spec["datasets"]
        }
    return found


def roi_bbox(mask, margin=12):
    """Return padded (slice_z, slice_y, slice_x) around a binary 3D mask, or None if empty."""
    nz = np.argwhere(mask > 0)
    if nz.size == 0:
        return None
    lo = np.maximum(nz.min(axis=0) - margin, 0)
    hi = np.minimum(nz.max(axis=0) + margin + 1, mask.shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


class _ConvBlock3D(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(c_in, c_out, 3, padding=1, bias=False),
            nn.InstanceNorm3d(c_out, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(c_out, c_out, 3, padding=1, bias=False),
            nn.InstanceNorm3d(c_out, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class PathologyROIUNet(nn.Module):
    """Compact 3D U-Net conditioned on [normalized_ct, coarse_organ_mask]."""

    def __init__(self, n_classes=2, widths=(24, 48, 96, 160), in_ch=2):
        super().__init__()
        self.enc = nn.ModuleList()
        self.pools = nn.ModuleList()
        c = in_ch
        for w in widths[:-1]:
            self.enc.append(_ConvBlock3D(c, w))
            self.pools.append(nn.MaxPool3d(2))
            c = w
        self.bot = _ConvBlock3D(c, widths[-1])
        self.ups = nn.ModuleList()
        self.dec = nn.ModuleList()
        c = widths[-1]
        for w in reversed(widths[:-1]):
            self.ups.append(nn.ConvTranspose3d(c, w, 2, stride=2))
            self.dec.append(_ConvBlock3D(w * 2, w))
            c = w
        self.head = nn.Conv3d(c, n_classes, 1)

    def forward(self, ct, organ_mask):
        x = torch.cat([ct, organ_mask], dim=1)
        skips = []
        for enc, pool in zip(self.enc, self.pools):
            x = enc(x)
            skips.append(x)
            x = pool(x)
        x = self.bot(x)
        for up, dec, sk in zip(self.ups, self.dec, reversed(skips)):
            x = up(x)
            if x.shape[2:] != sk.shape[2:]:
                x = F.interpolate(x, size=sk.shape[2:], mode="trilinear", align_corners=False)
            x = dec(torch.cat([x, sk], dim=1))
        return self.head(x)


def dice_ce_loss(logits, target):
    ce = F.cross_entropy(logits, target)
    probs = torch.softmax(logits, dim=1)
    n_cls = logits.shape[1]
    loss_d = 0.0
    valid = 0
    for c in range(1, n_cls):
        t = (target == c).float()
        if t.sum() > 0:
            p = probs[:, c]
            inter = (p * t).sum()
            loss_d = loss_d + (1.0 - (2.0 * inter + 1.0) / (p.sum() + t.sum() + 1.0))
            valid += 1
    return ce + (loss_d / valid if valid else 0.0)


def selftest():
    device = torch.device("cuda" if torch.cuda.is_available() and os.environ.get("CUDA_VISIBLE_DEVICES") != "" else "cpu")
    net = PathologyROIUNet(n_classes=3, widths=(8, 16, 32, 48)).to(device)
    ct = torch.randn(1, 1, 32, 32, 32, device=device)
    mask = (torch.rand(1, 1, 32, 32, 32, device=device) > 0.7).float()
    y = torch.randint(0, 3, (1, 32, 32, 32), device=device)
    logits = net(ct, mask)
    assert logits.shape == (1, 3, 32, 32, 32)
    loss = dice_ce_loss(logits, y)
    loss.backward()
    bb = roi_bbox(np.zeros((10, 10, 10), dtype=np.uint8))
    assert bb is None
    m = np.zeros((20, 20, 20), dtype=np.uint8)
    m[5:8, 6:9, 7:10] = 1
    bb2 = roi_bbox(m, margin=2)
    assert bb2 == (slice(3, 10), slice(4, 11), slice(5, 12))
    print(f"pathology_head selftest OK on {device}: loss={float(loss):.4f}, specialists={list(SPECIALISTS)}")


def main():
    ap = argparse.ArgumentParser(description="CT specialist ROI pathology heads.")
    ap.add_argument("cmd", choices=["selftest", "datasets"])
    a = ap.parse_args()
    if a.cmd == "selftest":
        selftest()
    else:
        for k, v in discover_datasets().items():
            print(k, v)


if __name__ == "__main__":
    main()
