"""Idea 194: Full-resolution 1 mm 3D multi-scale anchor-free nodule detector (Det2).

Upgrades nodule_det.py's 96^3 stride-2 (2 mm grid) Det to a RetinaNet/nnDetection-style
3-level FPN (1 mm / 2 mm / 4 mm) with deep supervision, supporting 96^3 patches on 12 GB
cards and 192^3 patches on 96 GB Blackwell cards. Masks LUNA16 annotations_excluded.csv
from focal loss and adds an auxiliary excluded-vs-confirmed ranking margin loss so real
>=3 mm nodules outrank sub-3 mm/single-reader marks.

Run `python modalities/ct/eval/nodule_det2.py selftest` for a CPU/GPU smoke check.
"""
import argparse
import os
import torch
import torch.nn as nn
import torch.nn.functional as F


class _ResBlock3D(nn.Module):
    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.conv1 = nn.Conv3d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(min(8, c_out), c_out)
        self.conv2 = nn.Conv3d(c_out, c_out, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(min(8, c_out), c_out)
        self.skip = nn.Identity() if (stride == 1 and c_in == c_out) else nn.Sequential(
            nn.Conv3d(c_in, c_out, 1, stride=stride, bias=False),
            nn.GroupNorm(min(8, c_out), c_out),
        )

    def forward(self, x):
        h = F.leaky_relu(self.norm1(self.conv1(x)), 0.01, inplace=True)
        h = self.norm2(self.conv2(h))
        return F.leaky_relu(h + self.skip(x), 0.01, inplace=True)


class Det2(nn.Module):
    """3-level 3D FPN anchor-free detector outputting (heat, size, offset) at 1 mm, 2 mm, 4 mm."""

    def __init__(self, widths=(24, 48, 96, 160), fpn=32, in_ch=1):
        super().__init__()
        self.stem = _ResBlock3D(in_ch, widths[0], stride=1)     # 1 mm
        self.s2 = _ResBlock3D(widths[0], widths[1], stride=2)   # 2 mm
        self.s3 = _ResBlock3D(widths[1], widths[2], stride=2)   # 4 mm
        self.s4 = _ResBlock3D(widths[2], widths[3], stride=2)   # 8 mm

        self.lat4 = nn.Conv3d(widths[3], fpn, 1)
        self.lat3 = nn.Conv3d(widths[2], fpn, 1)
        self.lat2 = nn.Conv3d(widths[1], fpn, 1)
        self.lat1 = nn.Conv3d(widths[0], fpn, 1)

        self.smooth3 = nn.Conv3d(fpn, fpn, 3, padding=1)
        self.smooth2 = nn.Conv3d(fpn, fpn, 3, padding=1)
        self.smooth1 = nn.Conv3d(fpn, fpn, 3, padding=1)

        self.heat_heads = nn.ModuleList([nn.Conv3d(fpn, 1, 1) for _ in range(3)])
        self.size_heads = nn.ModuleList([nn.Conv3d(fpn, 3, 1) for _ in range(3)])
        self.off_heads = nn.ModuleList([nn.Conv3d(fpn, 3, 1) for _ in range(3)])

    def forward(self, x):
        c1 = self.stem(x)
        c2 = self.s2(c1)
        c3 = self.s3(c2)
        c4 = self.s4(c3)

        p4 = self.lat4(c4)
        p3 = self.smooth3(self.lat3(c3) + F.interpolate(p4, size=c3.shape[2:], mode="nearest"))
        p2 = self.smooth2(self.lat2(c2) + F.interpolate(p3, size=c2.shape[2:], mode="nearest"))
        p1 = self.smooth1(self.lat1(c1) + F.interpolate(p2, size=c1.shape[2:], mode="nearest"))

        # Returns primary 1 mm head + deep-supervision 2 mm and 4 mm heads
        outs = []
        for feat, hh, sh, oh in zip((p1, p2, p3), self.heat_heads, self.size_heads, self.off_heads):
            with torch.autocast(device_type=feat.device.type, enabled=False):
                f = feat.float()
                outs.append((hh(f), F.softplus(sh(f)), oh(f)))
        return outs


def excluded_aware_focal_loss(heat_logit, target, excluded_mask=None, excl_margin=1.0, alpha=2.0, beta=4.0):
    """CornerNet/CenterNet focal loss with excluded findings masked from negative penalty
    plus a gentle ranking term pushing confirmed positives above excluded regions."""
    prob = torch.sigmoid(heat_logit).clamp(1e-5, 1.0 - 1e-5)
    pos = target.eq(1.0)
    neg = ~pos
    if excluded_mask is not None:
        neg = neg & (excluded_mask < 0.5)

    pos_loss = -torch.log(prob) * torch.pow(1.0 - prob, alpha) * pos.float()
    neg_loss = -torch.log(1.0 - prob) * torch.pow(prob, alpha) * torch.pow(1.0 - target, beta) * neg.float()
    denom = pos.float().sum().clamp(min=1.0)
    loss = (pos_loss.sum() + neg_loss.sum()) / denom

    if excluded_mask is not None and pos.any() and (excluded_mask > 0.5).any():
        pos_mean = heat_logit[pos].mean()
        excl_mean = heat_logit[excluded_mask > 0.5].mean()
        rank_loss = F.relu(excl_margin - (pos_mean - excl_mean))
        loss = loss + 0.1 * rank_loss
    return loss


def selftest():
    device = torch.device("cuda" if torch.cuda.is_available() and os.environ.get("CUDA_VISIBLE_DEVICES") != "" else "cpu")
    net = Det2(widths=(8, 16, 32, 48), fpn=16).to(device)
    patch = 64 if device.type == "cuda" else 32
    x = torch.randn(1, 1, patch, patch, patch, device=device)
    outs = net(x)
    assert len(outs) == 3
    h1, s1, o1 = outs[0]
    assert h1.shape == (1, 1, patch, patch, patch)
    assert s1.shape == (1, 3, patch, patch, patch)
    assert outs[1][0].shape == (1, 1, patch // 2, patch // 2, patch // 2)
    assert outs[2][0].shape == (1, 1, patch // 4, patch // 4, patch // 4)

    tgt = torch.zeros_like(h1)
    tgt[0, 0, patch // 2, patch // 2, patch // 2] = 1.0
    excl = torch.zeros_like(h1)
    excl[0, 0, 2:5, 2:5, 2:5] = 1.0
    loss = excluded_aware_focal_loss(h1, tgt, excl)
    loss.backward()
    print(f"nodule_det2 selftest OK on {device} (patch={patch}): loss={float(loss):.4f}")


def main():
    ap = argparse.ArgumentParser(description="Idea 194: 1 mm 3D FPN lung nodule detector.")
    ap.add_argument("cmd", choices=["selftest"])
    a = ap.parse_args()
    if a.cmd == "selftest":
        selftest()


if __name__ == "__main__":
    main()
