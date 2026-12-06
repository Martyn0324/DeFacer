"""Modernized Lightweight Depthwise-Separable + Self-Attention Discriminator (DeFacer-v2.2).

Replaces the 2017 full-convolution PatchGAN (which created a training bottleneck) with a modern,
compute-efficient conditional discriminator combining:
    1. 2x downsampled strided entry (128x128) — 4x fewer spatial FLOPs from layer 1.
    2. Depthwise-Separable Inverted Bottleneck Blocks (MedNeXt / ConvNeXt / MobileNetV3-style):
       5x5 depthwise conv + GroupNorm + 1x1 pointwise expansion/projection + GELU (~6-8x fewer MACs).
    3. Multi-Head Self-Attention (MHSA via PyTorch Flash/SDPA `scaled_dot_product_attention`) at 16x16
       (256 spatial tokens, 4 heads) — captures global craniofacial coherence (forehead-nose-lips-chin)
       at sub-millisecond GPU cost.
    4. Hinge GAN loss weighted 4x on patches overlapping the anatomical facial mask.
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class DWSepBlock(nn.Module):
    """Fast Depthwise-Separable residual block with GroupNorm and GELU."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, kernel_size: int = 5) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size=kernel_size, stride=stride, padding=pad, groups=in_ch, bias=False)
        self.norm = nn.GroupNorm(num_groups=min(8, in_ch), num_channels=in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.act = nn.GELU()
        self.use_res = (in_ch == out_ch and stride == 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.pw(self.norm(self.dw(x))))
        return x + h if self.use_res else h


class SpatialSelfAttention2D(nn.Module):
    """Multi-Head Self-Attention over 2D feature tokens using PyTorch native SDPA (FlashAttention)."""

    def __init__(self, dim: int, num_heads: int = 4) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)  # (B, N, C), N = H*W
        t_norm = self.norm(tokens)
        qkv = self.qkv(t_norm).reshape(b, h * w, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(dim=0)  # each (B, heads, N, head_dim)
        attn_out = F.scaled_dot_product_attention(q, k, v)
        attn_out = attn_out.transpose(1, 2).reshape(b, h * w, c)
        out = tokens + self.gamma * self.proj(attn_out)
        return out.transpose(1, 2).reshape(b, c, h, w)


class FacePatchDiscriminator(nn.Module):
    """Modernized Patchify + Depthwise-Separable + SDPA Self-Attention Discriminator (~48K params).

    Uses a ConvNeXt/ViT-style 4x4 stride-4 patchify stem (256->64 directly, eliminating the costly
    128x128 feature map and cutting activation VRAM 4x), followed by 5x5 Depthwise-Separable stages
    (64->32->16) and Flash/SDPA Multi-Head Self-Attention at 16x16 (256 tokens, 4 heads) for global
    forehead-nose-lips-chin structural coherence.
    """

    def __init__(self, in_channels: int = 3, base_channels: int = 24) -> None:
        super().__init__()
        c1 = base_channels        # 24 (64x64)
        c2 = base_channels * 2    # 48 (32x32)
        c3 = base_channels * 4    # 96 (16x16)

        # ConvNeXt-style 4x4 stride-4 patchify stem (256 -> 64 directly; 4x less VRAM & FLOPs)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=4, stride=4, padding=0, bias=False),  # 64x64
            nn.GroupNorm(num_groups=4, num_channels=c1),
            nn.GELU(),
        )
        self.stage1 = DWSepBlock(c1, c2, stride=2, kernel_size=5)   # 32x32
        self.stage2 = DWSepBlock(c2, c3, stride=2, kernel_size=5)   # 16x16
        self.self_attn = SpatialSelfAttention2D(dim=c3, num_heads=4)  # Global facial coherence at 16x16
        self.head = nn.Conv2d(c3, 1, kernel_size=1, bias=True)

    def forward(
        self,
        candidate: torch.Tensor,
        orig_masked: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([candidate, orig_masked, mask], dim=1)
        h = self.stem(x)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.self_attn(h)
        return self.head(h)


def hinge_d_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """ROI-focused Hinge Discriminator loss (weights patches overlapping the facial mask 4x higher)."""
    m_down = F.interpolate(mask.float(), size=real_logits.shape[2:], mode="area")
    w = 1.0 + 3.0 * (m_down > 0.01).float()
    loss_real = F.relu(1.0 - real_logits.float())
    loss_fake = F.relu(1.0 + fake_logits.float())
    return (0.5 * (loss_real + loss_fake) * w).mean()


def hinge_g_loss(fake_logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """ROI-focused Hinge Generator adversarial loss."""
    m_down = F.interpolate(mask.float(), size=fake_logits.shape[2:], mode="area")
    w = 1.0 + 3.0 * (m_down > 0.01).float()
    return (-fake_logits.float() * w).mean()
