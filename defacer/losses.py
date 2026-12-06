"""Loss functions for DeFacer-v2.1 (Masked Convex Refacing + F-EDL + High-Frequency Laplacian)."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from .models.fedl import fedl_loss


def _gaussian_window(window_size: int, sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window = g.unsqueeze(1) @ g.unsqueeze(0)
    return window.unsqueeze(0).unsqueeze(0)


class DifferentiableSSIMLoss(nn.Module):
    """FP32-safe differentiable 1 - SSIM loss with per-sample dynamic data range."""

    def __init__(self, window_size: int = 7, sigma: float = 1.5) -> None:
        super().__init__()
        self.window_size = window_size
        self.sigma = sigma
        self.register_buffer("_window", _gaussian_window(window_size, sigma, torch.device("cpu"), torch.float32))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        device_type = "cuda" if pred.is_cuda else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=False):
            x = pred.float()
            y = target.float()
            w = self._window.to(device=x.device, dtype=torch.float32)
            pad = self.window_size // 2

            b = x.shape[0]
            vmax = torch.maximum(x.view(b, -1).max(dim=1).values, y.view(b, -1).max(dim=1).values)
            vmin = torch.minimum(x.view(b, -1).min(dim=1).values, y.view(b, -1).min(dim=1).values)
            dr = torch.clamp(vmax - vmin, min=1e-3).view(b, 1, 1, 1)

            c1 = (0.01 * dr) ** 2
            c2 = (0.03 * dr) ** 2

            mu_x = F.conv2d(x, w, padding=pad)
            mu_y = F.conv2d(y, w, padding=pad)
            mu_x2 = mu_x * mu_x
            mu_y2 = mu_y * mu_y
            mu_xy = mu_x * mu_y

            sigma_x2 = torch.clamp(F.conv2d(x * x, w, padding=pad) - mu_x2, min=0.0)
            sigma_y2 = torch.clamp(F.conv2d(y * y, w, padding=pad) - mu_y2, min=0.0)
            sigma_xy = F.conv2d(x * y, w, padding=pad) - mu_xy

            num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
            den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
            ssim_map = num / torch.clamp(den, min=1e-8)
            return 1.0 - ssim_map.mean()


def soft_dice_loss(prob: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    """Batch-level Soft Dice loss computed in FP32."""
    device_type = "cuda" if prob.is_cuda else "cpu"
    with torch.amp.autocast(device_type=device_type, enabled=False):
        p = prob.float().reshape(-1)
        t = target.float().reshape(-1)
        inter = (p * t).sum()
        denom = p.sum() + t.sum()
        return 1.0 - (2.0 * inter + smooth) / (denom + smooth)


def charbonnier_loss(diff: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    return torch.sqrt(diff * diff + eps * eps)


def sobel_laplacian_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    roi_mask: torch.Tensor,
    lap_kernel: torch.Tensor | None = None,
) -> torch.Tensor:
    """Combined 1st-order Sobel + 2nd-order Laplacian edge/texture loss inside dilated face ROI."""
    device_type = "cuda" if pred.is_cuda else "cpu"
    with torch.amp.autocast(device_type=device_type, enabled=False):
        x = pred.float()
        y = target.float()
        m = F.max_pool2d(roi_mask.float(), kernel_size=5, stride=1, padding=2)

        dx_p = x[:, :, :, 1:] - x[:, :, :, :-1]
        dx_t = y[:, :, :, 1:] - y[:, :, :, :-1]
        dy_p = x[:, :, 1:, :] - x[:, :, :-1, :]
        dy_t = y[:, :, 1:, :] - y[:, :, :-1, :]

        mx = m[:, :, :, 1:]
        my = m[:, :, 1:, :]
        l_sobel = 0.5 * (
            (torch.abs(dx_p - dx_t) * mx).sum() / torch.clamp(mx.sum(), min=1.0)
            + (torch.abs(dy_p - dy_t) * my).sum() / torch.clamp(my.sum(), min=1.0)
        )

        # High-frequency 3x3 Laplacian kernel penalizes over-smoothed/blurry facial textures
        if lap_kernel is None:
            lap_k = torch.tensor(
                [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
                device=x.device,
                dtype=torch.float32,
            ).view(1, 1, 3, 3)
        else:
            lap_k = lap_kernel.to(device=x.device, dtype=torch.float32)
        lap_p = F.conv2d(x, lap_k, padding=1)
        lap_t = F.conv2d(y, lap_k, padding=1)
        l_lap = (torch.abs(lap_p - lap_t) * m).sum() / torch.clamp(m.sum(), min=1.0)
        return l_sobel + 0.35 * l_lap


class DeFacerV2Loss(nn.Module):
    """Multi-task composite loss for DeFacer-v2.2 (F-EDL + Dice + Convex ROI L1 + SSIM + Edge/Laplacian)."""

    def __init__(
        self,
        w_fedl: float = 1.5,
        w_dice: float = 1.0,
        w_rec_roi: float = 2.5,
        w_aux_replace: float = 1.5,
        w_nonface: float = 1.0,
        w_ssim: float = 0.5,
        w_grad: float = 0.4,
    ) -> None:
        super().__init__()
        self.w_fedl = w_fedl
        self.w_dice = w_dice
        self.w_rec_roi = w_rec_roi
        self.w_aux_replace = w_aux_replace
        self.w_nonface = w_nonface
        self.w_ssim = w_ssim
        self.w_grad = w_grad
        self.ssim_loss = DifferentiableSSIMLoss(window_size=7)
        self.register_buffer(
            "_lap_kernel",
            torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32).view(1, 1, 3, 3),
        )

    def forward(
        self,
        model_out: Dict[str, torch.Tensor],
        orig: torch.Tensor,
        target: torch.Tensor,
        target_mask: torch.Tensor,
        return_components: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        device_type = "cuda" if orig.is_cuda else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=False):
            target_f = target.float()
            mask_f = target_mask.float()
            nonface_f = 1.0 - mask_f

            output = model_out["output"].float()
            face_rep = model_out["face_replacement"].float()
            mask_prob = model_out["mask_prob"].float()

            # 1. Exact NeurIPS 2025 F-EDL loss (unbiased evidential calibration for AU/EU)
            l_fedl = fedl_loss(model_out, mask_f, brier_p_weight=1.0, pos_weight=1.0)

            # 2. Soft Dice loss on calibrated anatomical face mask M_cal
            l_dice = soft_dice_loss(mask_prob, mask_f)

            # 3. ROI-focused Charbonnier loss on convex-composed output
            diff_out = charbonnier_loss(output - target_f)
            roi_denom = torch.clamp(mask_f.sum(), min=1.0)
            nonface_denom = torch.clamp(nonface_f.sum(), min=1.0)
            l_rec_roi = (diff_out * mask_f).sum() / roi_denom
            l_nonface = (diff_out * nonface_f).sum() / nonface_denom

            # 4. Direct auxiliary supervision on masked-input refacing head inside M_cal
            l_aux_rep = (charbonnier_loss(face_rep - target_f) * mask_f).sum() / roi_denom

            # 5. Structural SSIM + high-frequency Sobel/Laplacian sharpness inside ROI
            l_ssim = self.ssim_loss(output, target_f)
            l_grad = sobel_laplacian_loss(output, target_f, mask_f, lap_kernel=self._lap_kernel)

            total = (
                self.w_fedl * l_fedl
                + self.w_dice * l_dice
                + self.w_rec_roi * l_rec_roi
                + self.w_aux_replace * l_aux_rep
                + self.w_nonface * l_nonface
                + self.w_ssim * l_ssim
                + self.w_grad * l_grad
            )

        if not return_components:
            return total, {}

        logs = {
            "loss_total": float(total.detach().item()),
            "loss_fedl": float(l_fedl.detach().item()),
            "loss_dice": float(l_dice.detach().item()),
            "loss_rec_roi": float(l_rec_roi.detach().item()),
            "loss_aux_rep": float(l_aux_rep.detach().item()),
            "loss_nonface": float(l_nonface.detach().item()),
            "loss_ssim": float(l_ssim.detach().item()),
        }
        return total, logs
