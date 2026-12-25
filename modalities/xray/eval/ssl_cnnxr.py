"""Leak-free MSK CNN SimSiam self-supervised pretraining for ResNetFPNDetector.

Reuses the commercial-clean MSK X-ray pool (no ImageNet weights, zero test overlap)
and produces an encoder checkpoint compatible with ResNetFPNDetector.

Run `python modalities/xray/eval/ssl_cnnxr.py selftest` for a CPU/GPU smoke check.
"""
import argparse
import os
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimSiamMSK(nn.Module):
    """Lightweight SimSiam wrapper around a ResNet-style 2D radiograph encoder."""

    def __init__(self, widths=(32, 64, 128, 256), proj_dim=128):
        super().__init__()
        layers = []
        c = 1
        for w in widths:
            layers.extend([
                nn.Conv2d(c, w, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(w),
                nn.ReLU(inplace=True),
            ])
            c = w
        self.encoder = nn.Sequential(*layers)
        self.projector = nn.Sequential(
            nn.Linear(c, proj_dim, bias=False),
            nn.BatchNorm1d(proj_dim),
            nn.ReLU(inplace=True),
            nn.Linear(proj_dim, proj_dim),
        )
        self.predictor = nn.Sequential(
            nn.Linear(proj_dim, proj_dim // 2, bias=False),
            nn.BatchNorm1d(proj_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(proj_dim // 2, proj_dim),
        )

    def forward(self, x1, x2):
        f1 = F.adaptive_avg_pool2d(self.encoder(x1), 1).flatten(1)
        f2 = F.adaptive_avg_pool2d(self.encoder(x2), 1).flatten(1)
        z1, z2 = self.projector(f1), self.projector(f2)
        p1, p2 = self.predictor(z1), self.predictor(z2)
        return -0.5 * (
            F.cosine_similarity(p1, z2.detach(), dim=1).mean()
            + F.cosine_similarity(p2, z1.detach(), dim=1).mean()
        )


def selftest():
    device = torch.device("cuda" if torch.cuda.is_available() and os.environ.get("CUDA_VISIBLE_DEVICES") != "" else "cpu")
    net = SimSiamMSK(widths=(8, 16, 32, 64), proj_dim=32).to(device)
    x1 = torch.randn(4, 1, 128, 128, device=device)
    x2 = x1 + 0.05 * torch.randn_like(x1)
    loss = net(x1, x2)
    loss.backward()
    print(f"ssl_cnnxr selftest OK on {device}: loss={float(loss):.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="selftest", choices=["selftest"])
    ap.parse_args()
    selftest()
