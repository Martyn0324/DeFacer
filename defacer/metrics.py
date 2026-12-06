"""Region-stratified 3D volumetric evaluation metrics for neurosurgical MRI anonymization.

Evaluates four clinically distinct axes:
    1. Intracranial / Non-Face Safety (Type II failure audit):
       - Non-face SSIM, MAE, MSE, Non-Face Invasion Rate (% non-face voxels altered > 1e-3),
       - Intracranial Vault Core Invasion Rate (posterior-superior cranium y<110, x>120).
    2. Face Localization Quality (Type I privacy audit):
       - Volumetric 3D Dice (DSC), IoU, Sensitivity (Recall), Precision, Specificity, HD95 (px).
    3. Anonymization Fidelity vs. MiDeFace v2:
       - Global SSIM (win_size=3 matching graduation thesis + win_size=7 standard),
       - Tight Face-Bounding-Box SSIM, Face-ROI MAE / MSE / PSNR.
    4. F-EDL Uncertainty Calibration (when evidential maps are available):
       - Epistemic & Aleatoric uncertainty stratified by True-Positive Face, Brain/Non-Face, and Error pixels,
       - Pixel-wise Misclassification/Error Detection AUROC and AUPR (using F-EDL uncertainty).
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
from skimage.metrics import structural_similarity


def _safe_psnr(mse: float, data_range: float) -> float:
    if mse <= 1e-12:
        return 100.0
    return float(20.0 * np.log10(max(data_range, 1e-6)) - 10.0 * np.log10(mse))


def compute_hd95_3d(pred_mask: np.ndarray, gt_mask: np.ndarray, stride: int = 2) -> float:
    """Compute fast 95th-percentile 3D Hausdorff Distance (in voxels) between binary masks.

    Uses optional stride downsampling along spatial axes for speed while preserving exact scale.
    """
    p = (pred_mask[::stride, ::stride, ::stride] > 0)
    g = (gt_mask[::stride, ::stride, ::stride] > 0)
    if not p.any() and not g.any():
        return 0.0
    if not p.any() or not g.any():
        return float(np.sqrt(sum(s * s for s in pred_mask.shape)))

    # Surface voxels via morphological erosion
    p_surf = p ^ binary_erosion(p)
    g_surf = g ^ binary_erosion(g)
    if not p_surf.any():
        p_surf = p
    if not g_surf.any():
        g_surf = g

    dt_g = distance_transform_edt(~g_surf)
    dt_p = distance_transform_edt(~p_surf)
    d_pg = dt_g[p_surf] * stride
    d_gp = dt_p[g_surf] * stride
    all_d = np.concatenate([d_pg, d_gp])
    return float(np.percentile(all_d, 95))


def _fast_binary_auroc_aupr(scores: np.ndarray, labels: np.ndarray, max_samples: int = 200_000, seed: int = 42) -> tuple[float, float]:
    """Compute binary AUROC and AUPR (Average Precision) with deterministic subsampling for huge 3D volumes."""
    y = labels.ravel().astype(np.uint8)
    s = scores.ravel().astype(np.float64)
    n = len(y)
    if n > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=max_samples, replace=False)
        y = y[idx]
        s = s[idx]

    pos = int(y.sum())
    neg = len(y) - pos
    if pos == 0 or neg == 0:
        return float("nan"), float("nan")

    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)

    tpr = tp / pos
    fpr = fp / neg
    auroc = float(np.trapezoid(tpr, fpr))

    prec = tp / np.maximum(tp + fp, 1)
    # Average precision at positive positions
    aupr = float(prec[y_sorted == 1].mean())
    return auroc, aupr


def evaluate_volume_predictions(
    orig: np.ndarray,
    target: np.ndarray,
    gt_mask: np.ndarray,
    pred: np.ndarray,
    pred_mask_prob: Optional[np.ndarray] = None,
    epistemic: Optional[np.ndarray] = None,
    aleatoric: Optional[np.ndarray] = None,
    total_unc: Optional[np.ndarray] = None,
    mask_threshold: float = 0.5,
    invasion_eps: float = 1e-3,
    compute_hd95: bool = True,
) -> Dict[str, float]:
    """Evaluate a full 3D patient volume prediction against MiDeFace v2 ground truth.

    Args:
        orig: (Z, H, W) original MRI volume (float32).
        target: (Z, H, W) affine-aligned MiDeFace v2 target volume (float32).
        gt_mask: (Z, H, W) exact MiDeFace v2 binary mask {0, 1}.
        pred: (Z, H, W) model output volume (float32).
        pred_mask_prob: Optional (Z, H, W) predicted face probability map in [0, 1].
                        For baseline models without an explicit mask head, derived from |pred - orig| > 0.05.
        epistemic, aleatoric, total_unc: Optional (Z, H, W) F-EDL uncertainty volumes.
    """
    orig = orig.astype(np.float64, copy=False)
    target = target.astype(np.float64, copy=False)
    pred = pred.astype(np.float64, copy=False)
    gt_b = (gt_mask > 0)
    nonface_b = ~gt_b

    z_cnt, h, w = orig.shape
    vol_range = float(max(orig.max(), target.max()) - min(orig.min(), target.min()))

    # --- 1. Global Slice-Averaged SSIM (win_size=3 matching graduation thesis, plus win_size=7) ---
    ssim3_target_list = []
    ssim7_target_list = []
    ssim3_orig_list = []
    ssim7_nonface_list = []
    ssim_face_bbox_list = []

    for s in range(z_cnt):
        os_ = orig[s]
        ts_ = target[s]
        ps_ = pred[s]
        ms_ = gt_b[s]

        dr_t = max(float(max(ps_.max(), ts_.max()) - min(ps_.min(), ts_.min())), 1e-3)
        dr_o = max(float(max(ps_.max(), os_.max()) - min(ps_.min(), os_.min())), 1e-3)

        ssim3_target_list.append(float(structural_similarity(ps_, ts_, win_size=3, data_range=dr_t)))
        ssim7_target_list.append(float(structural_similarity(ps_, ts_, win_size=7, data_range=dr_t)))
        ssim3_orig_list.append(float(structural_similarity(ps_, os_, win_size=3, data_range=dr_o)))

        # Non-face SSIM: replace face pixels with orig in pred to isolate non-face structural fidelity
        ps_nonface = np.where(ms_, os_, ps_)
        ssim7_nonface_list.append(float(structural_similarity(ps_nonface, os_, win_size=7, data_range=dr_o)))

        # Tight Face Bounding-Box SSIM (only on slices where MiDeFace actually acts, >= 64 face px)
        if ms_.sum() >= 64:
            ys, xs = np.where(ms_)
            y0, y1 = max(int(ys.min()) - 4, 0), min(int(ys.max()) + 5, h)
            x0, x1 = max(int(xs.min()) - 4, 0), min(int(xs.max()) + 5, w)
            if (y1 - y0) >= 7 and (x1 - x0) >= 7:
                crop_p = ps_[y0:y1, x0:x1]
                crop_t = ts_[y0:y1, x0:x1]
                dr_c = max(float(max(crop_p.max(), crop_t.max()) - min(crop_p.min(), crop_t.min())), 1e-3)
                ssim_face_bbox_list.append(float(structural_similarity(crop_p, crop_t, win_size=7, data_range=dr_c)))

    # --- 2. Global & Regional Pixel Errors ---
    err_target = np.abs(pred - target)
    err_orig = np.abs(pred - orig)

    mse_global = float(np.mean((pred - target) ** 2))
    mae_global = float(np.mean(err_target))
    psnr_global = _safe_psnr(mse_global, vol_range)

    # Face ROI fidelity
    if gt_b.any():
        mse_face = float(np.mean((pred[gt_b] - target[gt_b]) ** 2))
        mae_face = float(np.mean(err_target[gt_b]))
        psnr_face = _safe_psnr(mse_face, vol_range)
    else:
        mse_face = mae_face = 0.0
        psnr_face = 100.0

    # Non-Face / Brain Safety (Type II failure)
    mse_nonface = float(np.mean((pred[nonface_b] - orig[nonface_b]) ** 2))
    mae_nonface = float(np.mean(err_orig[nonface_b]))
    psnr_nonface = _safe_psnr(mse_nonface, vol_range)
    nonface_invasion_pct = float((err_orig[nonface_b] > invasion_eps).mean() * 100.0)

    # Intracranial Vault Core (posterior-superior cranium y < 110, x > 120 — strictly cerebral compartment)
    z0, z1 = z_cnt // 6, (5 * z_cnt) // 6
    brain_core_err = err_orig[z0:z1, :110, 120:]
    brain_core_mae = float(np.mean(brain_core_err))
    brain_core_invasion_pct = float((brain_core_err > invasion_eps).mean() * 100.0)

    # --- 3. Volumetric Face Mask Accuracy (Type I privacy audit) ---
    if pred_mask_prob is not None:
        pred_b = (pred_mask_prob >= mask_threshold)
    else:
        # Baseline implicit modification mask (|pred - orig| > 0.05 z-score units)
        pred_b = (err_orig > 0.05)

    tp = int(np.logical_and(pred_b, gt_b).sum())
    fp = int(np.logical_and(pred_b, nonface_b).sum())
    fn = int(np.logical_and(~pred_b, gt_b).sum())
    tn = int(np.logical_and(~pred_b, nonface_b).sum())

    dice = float((2.0 * tp) / max(2 * tp + fp + fn, 1))
    iou = float(tp / max(tp + fp + fn, 1))
    recall = float(tp / max(tp + fn, 1))       # Privacy sensitivity: fraction of facial voxels caught
    precision = float(tp / max(tp + fp, 1))
    specificity = float(tn / max(tn + fp, 1))
    hd95 = compute_hd95_3d(pred_b, gt_b, stride=2) if compute_hd95 else float("nan")

    metrics: Dict[str, float] = {
        # Global Fidelity vs. MiDeFace v2
        "ssim_vs_target_win3": float(np.mean(ssim3_target_list)),
        "ssim_vs_target_win3_std": float(np.std(ssim3_target_list)),
        "ssim_vs_target_win7": float(np.mean(ssim7_target_list)),
        "ssim_vs_orig_win3": float(np.mean(ssim3_orig_list)),
        "psnr_vs_target": psnr_global,
        "mae_vs_target": mae_global,
        "mse_vs_target": mse_global,
        # Face-ROI Fidelity
        "ssim_face_bbox": float(np.mean(ssim_face_bbox_list)) if ssim_face_bbox_list else float("nan"),
        "psnr_face_roi": psnr_face,
        "mae_face_roi": mae_face,
        "mse_face_roi": mse_face,
        # Intracranial / Non-Face Preservation (Safety)
        "ssim_nonface_vs_orig": float(np.mean(ssim7_nonface_list)),
        "psnr_nonface": psnr_nonface,
        "mae_nonface": mae_nonface,
        "mse_nonface": mse_nonface,
        "nonface_invasion_pct": nonface_invasion_pct,
        "brain_core_mae": brain_core_mae,
        "brain_core_invasion_pct": brain_core_invasion_pct,
        # Volumetric Mask Accuracy
        "dice_3d": dice,
        "iou_3d": iou,
        "recall_privacy": recall,
        "precision_mask": precision,
        "specificity_mask": specificity,
        "hd95_px": hd95,
    }

    # --- 4. F-EDL Uncertainty Calibration Diagnostics ---
    if epistemic is not None and aleatoric is not None:
        eu = epistemic.astype(np.float64, copy=False)
        au = aleatoric.astype(np.float64, copy=False)
        tu = total_unc.astype(np.float64, copy=False) if total_unc is not None else (eu + au)
        miscls = (pred_b != gt_b)

        metrics["fedl_eu_mean_all"] = float(eu.mean())
        metrics["fedl_eu_mean_face"] = float(eu[gt_b].mean()) if gt_b.any() else 0.0
        metrics["fedl_eu_mean_brain_core"] = float(eu[z0:z1, :110, 120:].mean())
        metrics["fedl_eu_mean_errors"] = float(eu[miscls].mean()) if miscls.any() else 0.0

        metrics["fedl_au_mean_all"] = float(au.mean())
        metrics["fedl_au_mean_face"] = float(au[gt_b].mean()) if gt_b.any() else 0.0
        metrics["fedl_au_mean_brain_core"] = float(au[z0:z1, :110, 120:].mean())
        metrics["fedl_au_mean_errors"] = float(au[miscls].mean()) if miscls.any() else 0.0

        auroc_eu, aupr_eu = _fast_binary_auroc_aupr(eu, miscls)
        auroc_au, aupr_au = _fast_binary_auroc_aupr(au, miscls)
        auroc_tu, aupr_tu = _fast_binary_auroc_aupr(tu, miscls)
        metrics["fedl_error_auroc_eu"] = auroc_eu
        metrics["fedl_error_aupr_eu"] = aupr_eu
        metrics["fedl_error_auroc_au"] = auroc_au
        metrics["fedl_error_aupr_au"] = aupr_au
        metrics["fedl_error_auroc_tu"] = auroc_tu
        metrics["fedl_error_aupr_tu"] = aupr_tu

    return metrics
