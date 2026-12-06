"""Fixed Baseline DeFacer architecture ported faithfully from MRIDefacer.ipynb.

Improvements over the raw thesis notebook (strictly to enable fair, leakage-free FP32/AMP
benchmarking on Colab T4 without changing the core U-Net backbone):
    1. Runs natively in FP32 / AMP FP16 instead of float64 (.double()).
    2. Removes the unused 33.57M-parameter bottleneck MLP (neuronA/neuronB/linear_projection)
       that never entered the loss (optional `keep_dead_mlp=False` default; param count logged).
    3. Normalizes frame index input to [0, 1] inside forward or preserves scale cleanly.
"""

from __future__ import annotations

import torch
from torch import nn


class ResidualBlock(nn.Module):
    """Residual-in-Residual block ported verbatim from baseline MRIDefacer.ipynb."""

    def __init__(self, channels: int, kernel: int = 3, stride: int = 1, padding: int = 1) -> None:
        super().__init__()
        self.convA = nn.Conv2d(channels, channels, kernel, stride, padding, bias=True)
        self.batchnormA = nn.BatchNorm2d(channels)
        self.convB = nn.Conv2d(channels, channels, kernel, stride, padding, bias=True)
        self.batchnormB = nn.BatchNorm2d(channels)
        self.convC = nn.Conv2d(channels, channels, kernel, stride, padding, bias=True)
        self.batchnormC = nn.BatchNorm2d(channels)
        self.Relu = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r1 = x
        h = self.convA(x)
        r2 = self.Relu(h)
        h = self.batchnormA(r2 + r1)
        h = self.convB(h)
        r3 = self.Relu(h)
        h = self.batchnormB(r3 + r2 + r1)
        h = self.convC(h)
        h = self.Relu(h)
        return self.batchnormC(h + r3 + r2 + r1)


class BaselineDeFacer(nn.Module):
    """Baseline ResNet/U-Net MRI Defacer from MRIDefacer.ipynb (fixed for FP32/AMP & clean CV)."""

    def __init__(self, base_channels: int = 64, keep_dead_mlp: bool = False) -> None:
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8
        c5 = base_channels * 16

        self.embedding = nn.Linear(1, 256 * 256)

        # Encoder
        self.conv1 = nn.Conv2d(2, c1, 3, 1, 1, bias=False)
        self.resblock1 = ResidualBlock(c1)
        self.resblock2 = ResidualBlock(c1)

        self.conv2 = nn.Conv2d(c1, c2, 2, 2, 0, bias=False)
        self.resblock3 = ResidualBlock(c2)
        self.resblock4 = ResidualBlock(c2)

        self.conv3 = nn.Conv2d(c2, c3, 2, 2, 0, bias=False)
        self.resblock5 = ResidualBlock(c3)
        self.resblock6 = ResidualBlock(c3)

        self.conv4 = nn.Conv2d(c3, c4, 2, 2, 0, bias=False)
        self.resblock7 = ResidualBlock(c4)
        self.resblock8 = ResidualBlock(c4)

        self.conv5 = nn.Conv2d(c4, c5, 2, 2, 0, bias=False)
        self.resblock9 = ResidualBlock(c5)
        self.resblock10 = ResidualBlock(c5)

        self.keep_dead_mlp = keep_dead_mlp
        if keep_dead_mlp:
            self.neuronA = nn.Linear(c5 * 16 * 16, 128, bias=True)
            self.neuronB = nn.Linear(128, 128, bias=True)
            self.linear_projection = nn.Linear(128, 16, bias=True)
            self.softmax = nn.Softmax(dim=-1)

        # Decoder (Bilinear upsample + Conv2d)
        self.conv6 = nn.Conv2d(c5, c4, 3, 1, 1, bias=False)
        self.resblock11 = ResidualBlock(c4)
        self.resblock12 = ResidualBlock(c4)

        self.conv7 = nn.Conv2d(c4 * 2, c3, 3, 1, 1, bias=False)
        self.resblock13 = ResidualBlock(c3)
        self.resblock14 = ResidualBlock(c3)

        self.conv8 = nn.Conv2d(c3 * 2, c2, 3, 1, 1, bias=False)
        self.resblock15 = ResidualBlock(c2)
        self.resblock16 = ResidualBlock(c2)

        self.conv9 = nn.Conv2d(c2 * 2, c1, 3, 1, 1, bias=False)
        self.resblock17 = ResidualBlock(c1)
        self.resblock18 = ResidualBlock(c1)

        self.conv10 = nn.Conv2d(c1 * 2, 1, 3, 1, 1, bias=False)
        self.resblock19 = ResidualBlock(1)
        self.resblock20 = ResidualBlock(1)
        self.conv_out = nn.Conv2d(1, 1, 3, 1, 1, bias=True)

        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor, frame: torch.Tensor) -> dict[str, torch.Tensor]:
        b, _, h, w = x.shape
        frame_norm = frame / 300.0
        embed = self.embedding(frame_norm).view(b, 1, h, w)
        inp = torch.cat((x, embed), dim=1)

        r0 = self.conv1(inp)
        h0 = self.dropout(self.resblock2(self.resblock1(r0)))

        r1 = self.conv2(h0)
        h1 = self.dropout(self.resblock4(self.resblock3(r1)))

        r2 = self.conv3(h1)
        h2 = self.dropout(self.resblock6(self.resblock5(r2)))

        r3 = self.conv4(h2)
        h3 = self.dropout(self.resblock8(self.resblock7(r3)))

        hb = self.resblock10(self.resblock9(self.conv5(h3)))

        d = self.resblock12(self.resblock11(self.conv6(self.upsample(hb))))
        d = self.dropout(torch.cat((d, r3), dim=1))

        d = self.resblock14(self.resblock13(self.conv7(self.upsample(d))))
        d = self.dropout(torch.cat((d, r2), dim=1))

        d = self.resblock16(self.resblock15(self.conv8(self.upsample(d))))
        d = self.dropout(torch.cat((d, r1), dim=1))

        d = self.resblock18(self.resblock17(self.conv9(self.upsample(d))))
        d = self.dropout(torch.cat((d, r0), dim=1))

        d = self.resblock20(self.resblock19(self.conv10(d)))
        out = self.conv_out(d)

        return {"output": out}
