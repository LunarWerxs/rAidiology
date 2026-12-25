"""Phase 3 scaffold: Whole-body MRI outliner (TotalSegmentator MRI v3, CC BY 4.0, 1,296 MRIs).

Reuses a compact 3D U-Net + core/meshes.py for multi-organ/vertebra/disc 3D MRI modeling.
"""
import argparse
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from core import paths  # noqa: E402


class TotalSegMRI3D(nn.Module):
    """Whole-body 3D MRI U-Net supporting multi-sequence (T1/T2/Dixon) input channels."""

    def __init__(self, in_ch=1, n_classes=51, widths=(24, 48, 96, 192)):
        super().__init__()
        self.enc = nn.ModuleList()
        self.pools = nn.ModuleList()
        c = in_ch
        for w in widths[:-1]:
            self.enc.append(nn.Sequential(
                nn.Conv3d(c, w, 3, padding=1, bias=False), nn.InstanceNorm3d(w, affine=True), nn.LeakyReLU(0.01, True),
                nn.Conv3d(w, w, 3, padding=1, bias=False), nn.InstanceNorm3d(w, affine=True), nn.LeakyReLU(0.01, True),
            ))
            self.pools.append(nn.MaxPool3d(2))
            c = w
        self.bot = nn.Sequential(
            nn.Conv3d(c, widths[-1], 3, padding=1, bias=False), nn.InstanceNorm3d(widths[-1], affine=True), nn.LeakyReLU(0.01, True),
        )
        self.ups = nn.ModuleList()
        self.dec = nn.ModuleList()
        c = widths[-1]
        for w in reversed(widths[:-1]):
            self.ups.append(nn.ConvTranspose3d(c, w, 2, stride=2))
            self.dec.append(nn.Sequential(
                nn.Conv3d(w * 2, w, 3, padding=1, bias=False), nn.InstanceNorm3d(w, affine=True), nn.LeakyReLU(0.01, True),
            ))
            c = w
        self.head = nn.Conv3d(c, n_classes, 1)

    def forward(self, x):
        skips = []
        for e, p in zip(self.enc, self.pools):
            x = e(x)
            skips.append(x)
            x = p(x)
        x = self.bot(x)
        for u, d, sk in zip(self.ups, self.dec, reversed(skips)):
            x = u(x)
            if x.shape[2:] != sk.shape[2:]:
                x = F.interpolate(x, size=sk.shape[2:], mode="trilinear", align_corners=False)
            x = d(torch.cat([x, sk], dim=1))
        return self.head(x)


def selftest():
    device = torch.device("cuda" if torch.cuda.is_available() and os.environ.get("CUDA_VISIBLE_DEVICES") != "" else "cpu")
    net = TotalSegMRI3D(n_classes=12, widths=(8, 16, 32, 48)).to(device)
    x = torch.randn(1, 1, 32, 32, 32, device=device)
    y = net(x)
    assert y.shape == (1, 12, 32, 32, 32)
    y.sum().backward()
    avail = os.path.isdir(os.path.join(paths.DATASETS, "public", "totalsegmentator-mri-v3"))
    print(f"totalseg_mri selftest OK on {device}: dataset_local={avail}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="selftest", choices=["selftest"])
    ap.parse_args()
    selftest()
