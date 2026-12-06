"""Flexible Evidential Deep Learning (F-EDL) for Pixel-Wise Medical Segmentation.

Faithful implementation of:
    Taeseong Yoon & Heeyoung Kim, "Uncertainty Estimation by Flexible Evidential Deep Learning",
    NeurIPS 2025 (arXiv:2510.18322v2).

Mathematical Formulation (K=2 classes: 0 = Non-Face / Intracranial, 1 = Face / Ear Anonymization ROI):
    Given pixel feature vector z(h, w):
        alpha = exp(clamp(g_phi1(z), -8, 8))   in R_+^K  (spectral-normalized feature & alpha head)
        p     = softmax(g_phi2(z))             in Delta^{K-1}
        tau   = softplus(g_phi3(z)) + eps      in R_+

    Under Flexible Dirichlet distribution pi ~ FD(alpha, p, tau):
        alpha_0 = sum_k alpha_k,  S = alpha_0 + tau
        E[pi_k] = mu_k = (alpha_k + tau * p_k) / S
        Var(pi_k) = EU_k = mu_k * (1 - mu_k) / (S + 1) + tau^2 * p_k * (1 - p_k) / (S * (S + 1))

    Closed-form Single-Pass Uncertainty Decomposition (Law of Total Variance):
        EU(x) = sum_k Var(pi_k)                  (Epistemic Uncertainty — spikes on OOD/anesthesia masks)
        TU(x) = 1 - sum_k mu_k^2                 (Total Predictive Uncertainty)
        AU(x) = max(TU(x) - EU(x), 0)            (Aleatoric Uncertainty — boundary/data ambiguity)

    Analytic Objective (Yoon & Kim 2025, Section 3.2):
        L_FEDL = sum_k [(y_k - mu_k)^2 + Var(pi_k)] + sum_k (y_k - p_k)^2

Numerical Safety:
    All F-EDL parameter activations (exp, softmax, softplus) and moments are forced to execute in
    float32 (`torch.amp.autocast(..., enabled=False)`) even when training with FP16 AMP on T4 GPUs.
"""

from __future__ import annotations

from typing import Dict

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm


class FEDLMaskHead(nn.Module):
    """Pixel-wise Flexible Evidential Deep Learning (F-EDL) segmentation head (K=2 default)."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 32,
        num_classes: int = 2,
        log_alpha_clamp: float = 8.0,
        tau_eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.log_alpha_clamp = float(log_alpha_clamp)
        self.tau_eps = float(tau_eps)

        # Spectral-normalized projection for evidence branch (Yoon & Kim 2025, Section 3.1)
        self.sn_proj = nn.Sequential(
            spectral_norm(nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1)),
            nn.GroupNorm(num_groups=min(8, hidden_channels), num_channels=hidden_channels),
            nn.GELU(),
        )
        self.head_alpha = spectral_norm(nn.Conv2d(hidden_channels, num_classes, kernel_size=1))

        # Lightweight heads for allocation probabilities p and dispersion tau
        self.head_p = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels // 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels // 2, num_classes, kernel_size=1),
        )
        self.head_tau = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels // 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels // 2, 1, kernel_size=1),
        )

    def forward(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        # Force FP32 for exact evidential moments & exp stability under FP16 AMP
        device_type = "cuda" if features.is_cuda else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=False):
            f = features.float()
            f_sn = self.sn_proj(f)

            log_alpha = torch.clamp(self.head_alpha(f_sn), min=-self.log_alpha_clamp, max=self.log_alpha_clamp)
            alpha = torch.exp(log_alpha)                       # (B, K, H, W) > 0
            p = F.softmax(self.head_p(f), dim=1)               # (B, K, H, W), simplex
            tau = F.softplus(self.head_tau(f)) + self.tau_eps  # (B, 1, H, W) > 0

            alpha_0 = alpha.sum(dim=1, keepdim=True)           # (B, 1, H, W)
            strength = alpha_0 + tau                           # S = alpha_0 + tau

            # Expected class probabilities E[pi_k]
            mu = (alpha + tau * p) / strength                  # (B, K, H, W)

            # Per-class variance Var(pi_k) = EU_k
            term1 = mu * (1.0 - mu) / (strength + 1.0)
            term2 = (tau * tau) * p * (1.0 - p) / (strength * (strength + 1.0))
            var_pi = term1 + term2                             # (B, K, H, W)

            # Label-wise variance-based uncertainty decomposition
            epistemic = var_pi.sum(dim=1, keepdim=True)                          # (B, 1, H, W)
            total_unc = 1.0 - (mu * mu).sum(dim=1, keepdim=True)                 # (B, 1, H, W)
            aleatoric = torch.clamp(total_unc - epistemic, min=0.0)              # (B, 1, H, W)

            # Input-dependent mixture weights (Theorem 4.5): w_EDL vs w_SM
            w_edl = alpha_0 / strength
            w_sm = tau / strength

        return {
            "alpha": alpha,
            "p": p,
            "tau": tau,
            "mu": mu,
            "var_pi": var_pi,
            "mask_prob": mu[:, 1:2],   # Class 1 = Face / Ear Anonymization ROI
            "epistemic": epistemic,
            "aleatoric": aleatoric,
            "total_unc": total_unc,
            "w_edl": w_edl,
            "w_sm": w_sm,
        }


def fedl_loss(
    fedl_out: Dict[str, torch.Tensor],
    target_mask: torch.Tensor,
    brier_p_weight: float = 1.0,
    pos_weight: float = 1.0,
) -> torch.Tensor:
    """Compute exact analytic F-EDL loss (Yoon & Kim 2025, Section 3.2) in FP32.

    Args:
        fedl_out: Output dict from FEDLMaskHead.
        target_mask: Binary ground-truth mask (B, 1, H, W) in {0, 1}.
        brier_p_weight: Weight on the Brier-score regularization term ||y - p||^2 (default 1.0).
        pos_weight: Optional spatial multiplier for positive (face) pixels (default 1.0 preserves
                    unbiased evidential calibration; pair with Dice loss for minority-class recall).
    """
    device_type = "cuda" if target_mask.is_cuda else "cpu"
    with torch.amp.autocast(device_type=device_type, enabled=False):
        y1 = target_mask.float()
        y_onehot = torch.cat([1.0 - y1, y1], dim=1)  # (B, 2, H, W)

        mu = fedl_out["mu"].float()
        var_pi = fedl_out["var_pi"].float()
        p = fedl_out["p"].float()

        # E_{pi ~ FD}[||y - pi||_2^2] = sum_k ((y_k - mu_k)^2 + Var(pi_k))
        expected_mse = ((y_onehot - mu).pow(2) + var_pi).sum(dim=1, keepdim=True)
        # Brier-score regularization for allocation probabilities p
        reg_p = (y_onehot - p).pow(2).sum(dim=1, keepdim=True)

        pixel_loss = expected_mse + brier_p_weight * reg_p

        if pos_weight != 1.0:
            weights = 1.0 + (pos_weight - 1.0) * y1
            return (pixel_loss * weights).mean()

        return pixel_loss.mean()
