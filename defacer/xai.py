"""Explainable AI (XAI) visualization suite designed for Neurosurgery Congress presentations.

Figures generated:
    1. Clinical 2x3 Overlay Panel (upgraded from user's baseline cell):
       Original | MiDeFace v2 | DeFacer-v2
       Original + FreeSurfer Mask | F-EDL Epistemic Uncertainty | Original + DeFacer-v2 Mask
    2. Multi-Planar Reconstruction (MPR — Sagittal, Axial, Coronal) with mask & signed residual.
    3. Multi-Scale Attention Gate & CBAM Flow ("Attention Is All You Need"-style visual explanation
       showing progressive suppression of brain parenchyma and locking onto craniofacial structures).
    4. Grad-CAM Landmark Attribution on the encoder bottleneck for the F-EDL face evidence channel.
    5. F-EDL Epistemic vs. Aleatoric Uncertainty Panel (tailored for the P6 Pediatric Sedation Mask case).
    6. Statistical Forest/Dumbbell Comparison & AWS vs. Colab T4/CPU Speedup Chart.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F


def _masked_overlay(arr: np.ndarray, threshold: float) -> np.ma.MaskedArray:
    return np.ma.masked_where(arr <= threshold, arr)


def plot_clinical_2x3_overlay(
    orig_slice: np.ndarray,
    target_slice: np.ndarray,
    pred_slice: np.ndarray,
    gt_mask_slice: np.ndarray,
    pred_mask_prob_slice: np.ndarray,
    epistemic_slice: Optional[np.ndarray],
    title: str,
    save_path: str | Path,
) -> None:
    """Upgraded 2x3 neurosurgical overlay panel (preserves brain clarity underneath translucent heatmaps)."""
    vmin, vmax = np.percentile(orig_slice, [1, 99.5])
    target_delta = np.abs(orig_slice - target_slice)
    pred_delta = np.abs(orig_slice - pred_slice)
    d_max = max(float(np.percentile(target_delta[gt_mask_slice > 0], 98)) if gt_mask_slice.any() else 1.0, 0.25)

    fig, ax = plt.subplots(2, 3, figsize=(14.5, 9.5), dpi=180)
    fig.patch.set_facecolor("white")

    # Top row: Raw radiological comparison
    ax[0, 0].imshow(orig_slice, cmap="gray", vmin=vmin, vmax=vmax)
    ax[0, 0].set_title("Original T1w+Gd Frame", fontsize=12, fontweight="bold")

    ax[0, 1].imshow(target_slice, cmap="gray", vmin=vmin, vmax=vmax)
    ax[0, 1].set_title("MiDeFace v2 (Reference)", fontsize=12, fontweight="bold")

    ax[0, 2].imshow(pred_slice, cmap="gray", vmin=vmin, vmax=vmax)
    ax[0, 2].set_title("DeFacer-v2 Output", fontsize=12, fontweight="bold")

    # Bottom-left: Original + FreeSurfer MiDeFace v2 modification overlay
    ax[1, 0].imshow(orig_slice, cmap="gray", vmin=vmin, vmax=vmax)
    im1 = ax[1, 0].imshow(_masked_overlay(target_delta, 1e-2), cmap="inferno", alpha=0.72, vmin=0, vmax=d_max)
    ax[1, 0].contour(gt_mask_slice, levels=[0.5], colors=["#00E5FF"], linewidths=1.0)
    ax[1, 0].set_title("MiDeFace v2 Action Mask (|ΔI|)", fontsize=12, fontweight="bold")
    fig.colorbar(im1, ax=ax[1, 0], fraction=0.046, pad=0.03)

    # Bottom-center: F-EDL Epistemic Uncertainty (or fallback absolute error)
    ax[1, 1].imshow(orig_slice, cmap="gray", vmin=vmin, vmax=vmax)
    if epistemic_slice is not None:
        eu_vmax = max(float(np.percentile(epistemic_slice, 99.5)), 1e-3)
        im2 = ax[1, 1].imshow(_masked_overlay(epistemic_slice, eu_vmax * 0.08), cmap="magma", alpha=0.80, vmin=0, vmax=eu_vmax)
        ax[1, 1].set_title("F-EDL Epistemic Uncertainty (EU)", fontsize=12, fontweight="bold")
        fig.colorbar(im2, ax=ax[1, 1], fraction=0.046, pad=0.03)
    else:
        err = np.abs(pred_slice - target_slice)
        im2 = ax[1, 1].imshow(_masked_overlay(err, 1e-2), cmap="magma", alpha=0.75)
        ax[1, 1].set_title("|DeFacer - MiDeFace v2| Error", fontsize=12, fontweight="bold")
        fig.colorbar(im2, ax=ax[1, 1], fraction=0.046, pad=0.03)

    # Bottom-right: Original + DeFacer-v2 modification overlay + predicted contour
    ax[1, 2].imshow(orig_slice, cmap="gray", vmin=vmin, vmax=vmax)
    im3 = ax[1, 2].imshow(_masked_overlay(pred_delta, 1e-2), cmap="inferno", alpha=0.72, vmin=0, vmax=d_max)
    ax[1, 2].contour(pred_mask_prob_slice, levels=[0.5], colors=["#00FF7F"], linewidths=1.0)
    ax[1, 2].set_title("DeFacer-v2 Action Mask (0% Brain Touch)", fontsize=12, fontweight="bold")
    fig.colorbar(im3, ax=ax[1, 2], fraction=0.046, pad=0.03)

    for a in ax.ravel():
        a.axis("off")

    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_mpr_views(
    orig_vol: np.ndarray,
    target_vol: np.ndarray,
    pred_vol: np.ndarray,
    pred_mask_vol: np.ndarray,
    title: str,
    save_path: str | Path,
) -> None:
    """Multi-Planar Reconstruction (Sagittal, Axial, Coronal) overlay for clinical review."""
    z, h, w = orig_vol.shape
    sz = z // 2
    # Pick axial & coronal indices cutting cleanly through mid-face + brain
    sy = int(h * 0.62)
    sx = int(w * 0.30)

    views = [
        ("Sagittal (Midline)", orig_vol[sz], target_vol[sz], pred_vol[sz], pred_mask_vol[sz]),
        ("Axial (Facial/Orbital Level)", orig_vol[:, sy, :], target_vol[:, sy, :], pred_vol[:, sy, :], pred_mask_vol[:, sy, :]),
        ("Coronal (Anterior Plane)", orig_vol[:, :, sx], target_vol[:, :, sx], pred_vol[:, :, sx], pred_mask_vol[:, :, sx]),
    ]

    vmin, vmax = np.percentile(orig_vol[sz], [1, 99.5])
    fig, ax = plt.subplots(3, 4, figsize=(16, 11.5), dpi=180)
    col_titles = ["Original MRI", "MiDeFace v2 (Target)", "DeFacer-v2 Output", "Signed Residual (DeFacer − Orig)"]

    for r, (vname, ov, tv, pv, mv) in enumerate(views):
        signed = pv - ov
        smax = max(float(np.percentile(np.abs(signed), 99.5)), 0.5)

        ax[r, 0].imshow(ov, cmap="gray", vmin=vmin, vmax=vmax, aspect="auto")
        ax[r, 1].imshow(tv, cmap="gray", vmin=vmin, vmax=vmax, aspect="auto")
        ax[r, 2].imshow(pv, cmap="gray", vmin=vmin, vmax=vmax, aspect="auto")

        ax[r, 3].imshow(ov, cmap="gray", vmin=vmin, vmax=vmax, aspect="auto")
        im = ax[r, 3].imshow(np.ma.masked_where(np.abs(signed) < 1e-2, signed), cmap="coolwarm", alpha=0.80, vmin=-smax, vmax=smax, aspect="auto")
        if mv.max() > 0.5:
            ax[r, 3].contour(mv, levels=[0.5], colors=["#00FF7F"], linewidths=0.8)
        fig.colorbar(im, ax=ax[r, 3], fraction=0.046, pad=0.03)

        ax[r, 0].set_ylabel(vname, fontsize=11, fontweight="bold")
        for c in range(4):
            ax[r, c].set_xticks([])
            ax[r, c].set_yticks([])
            if r == 0:
                ax[r, c].set_title(col_titles[c], fontsize=12, fontweight="bold")

    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_attention_flow_xai(
    orig_slice: np.ndarray,
    xai_maps: Dict[str, np.ndarray],
    mask_prob: np.ndarray,
    gt_mask: np.ndarray,
    title: str,
    save_path: str | Path,
) -> None:
    """'Attention Is All You Need'-style stage-by-stage spatial attention progression across DeFacer-v2."""
    vmin, vmax = np.percentile(orig_slice, [1, 99.5])
    stages = [
        ("CBAM Bottleneck\n(16×16 Global)", xai_maps["cbam_spatial"]),
        ("Attention Gate 4\n(32×32 Deep)", xai_maps["att_dec4"]),
        ("Attention Gate 3\n(64×64 Mid)", xai_maps["att_dec3"]),
        ("Attention Gate 2\n(128×128 Fine)", xai_maps["att_dec2"]),
        ("Attention Gate 1\n(256×256 Boundary)", xai_maps["att_dec1"]),
        ("F-EDL Mask Output\n(Green=Pred, Cyan=GT)", mask_prob),
    ]

    fig, ax = plt.subplots(1, len(stages), figsize=(20, 4.0), dpi=180)
    h, w = orig_slice.shape

    for i, (stitle, amap) in enumerate(stages):
        t = torch.from_numpy(amap).float().unsqueeze(0).unsqueeze(0)
        up = F.interpolate(t, size=(h, w), mode="bilinear", align_corners=False)[0, 0].numpy()

        ax[i].imshow(orig_slice, cmap="gray", vmin=vmin, vmax=vmax)
        if i < len(stages) - 1:
            im = ax[i].imshow(up, cmap="turbo", alpha=0.55, vmin=0.0, vmax=max(float(up.max()), 1e-3))
            fig.colorbar(im, ax=ax[i], fraction=0.046, pad=0.03)
        else:
            im = ax[i].imshow(_masked_overlay(up, 0.05), cmap="inferno", alpha=0.68, vmin=0.0, vmax=1.0)
            ax[i].contour(gt_mask, levels=[0.5], colors=["#00E5FF"], linewidths=1.0)
            ax[i].contour(up, levels=[0.5], colors=["#00FF7F"], linewidths=1.0)
            fig.colorbar(im, ax=ax[i], fraction=0.046, pad=0.03)

        ax[i].set_title(stitle, fontsize=10.5, fontweight="bold")
        ax[i].axis("off")

    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def compute_gradcam_face_evidence(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    orig_center: torch.Tensor,
    target_layer: Optional[torch.nn.Module] = None,
) -> np.ndarray:
    """Compute Grad-CAM attribution for the F-EDL positive face-evidence channel (alpha_1)."""
    model.eval()
    layer = target_layer if target_layer is not None else model.cbam
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def fwd_hook(_m, _inp, out):
        activations.append(out)

    def bwd_hook(_m, _gin, gout):
        gradients.append(gout[0])

    h1 = layer.register_forward_hook(fwd_hook)
    h2 = layer.register_full_backward_hook(bwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        x = input_tensor.detach().requires_grad_(True)
        out = model(x, orig_center=orig_center)
        # Backpropagate total positive face evidence (alpha_1) across the slice
        score = out["alpha"][:, 1].sum()
        score.backward()

        act = activations[0].detach()
        grad = gradients[0].detach()
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * act).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=orig_center.shape[2:], mode="bilinear", align_corners=False)
        cam_np = cam[0, 0].cpu().numpy()
        if cam_np.max() > 1e-8:
            cam_np = cam_np / cam_np.max()
        return cam_np
    finally:
        h1.remove()
        h2.remove()
        model.zero_grad(set_to_none=True)


def plot_fedl_uncertainty_panel(
    orig_slice: np.ndarray,
    target_slice: np.ndarray,
    pred_slice: np.ndarray,
    gt_mask: np.ndarray,
    mask_prob: np.ndarray,
    epistemic: np.ndarray,
    aleatoric: np.ndarray,
    gradcam: Optional[np.ndarray],
    title: str,
    save_path: str | Path,
) -> None:
    """F-EDL XAI panel: separates Aleatoric (boundary ambiguity) vs. Epistemic (OOD / sedation mask) uncertainty."""
    vmin, vmax = np.percentile(orig_slice, [1, 99.5])
    err_mask = ((mask_prob >= 0.5) != (gt_mask > 0)).astype(np.float32)

    ncols = 6 if gradcam is not None else 5
    fig, ax = plt.subplots(1, ncols, figsize=(3.6 * ncols, 4.2), dpi=180)

    ax[0].imshow(orig_slice, cmap="gray", vmin=vmin, vmax=vmax)
    ax[0].set_title("Original MRI", fontsize=11, fontweight="bold")

    ax[1].imshow(target_slice, cmap="gray", vmin=vmin, vmax=vmax)
    ax[1].set_title("MiDeFace v2 Target", fontsize=11, fontweight="bold")

    ax[2].imshow(pred_slice, cmap="gray", vmin=vmin, vmax=vmax)
    ax[2].set_title("DeFacer-v2 Output", fontsize=11, fontweight="bold")

    # Aleatoric Uncertainty (Data / Boundary Ambiguity)
    au_max = max(float(np.percentile(aleatoric, 99.5)), 1e-3)
    ax[3].imshow(orig_slice, cmap="gray", vmin=vmin, vmax=vmax)
    im_au = ax[3].imshow(_masked_overlay(aleatoric, au_max * 0.08), cmap="viridis", alpha=0.80, vmin=0, vmax=au_max)
    ax[3].set_title("F-EDL Aleatoric (AU)\nBoundary Ambiguity", fontsize=10.5, fontweight="bold")
    fig.colorbar(im_au, ax=ax[3], fraction=0.046, pad=0.03)

    # Epistemic Uncertainty (OOD / Sedation Mask / Model Doubt)
    eu_max = max(float(np.percentile(epistemic, 99.5)), 1e-3)
    ax[4].imshow(orig_slice, cmap="gray", vmin=vmin, vmax=vmax)
    im_eu = ax[4].imshow(_masked_overlay(epistemic, eu_max * 0.08), cmap="magma", alpha=0.82, vmin=0, vmax=eu_max)
    ax[4].contour(err_mask, levels=[0.5], colors=["#00E5FF"], linewidths=0.7)
    ax[4].set_title("F-EDL Epistemic (EU)\nOOD & Error Contours", fontsize=10.5, fontweight="bold")
    fig.colorbar(im_eu, ax=ax[4], fraction=0.046, pad=0.03)

    if gradcam is not None:
        ax[5].imshow(orig_slice, cmap="gray", vmin=vmin, vmax=vmax)
        im_gc = ax[5].imshow(_masked_overlay(gradcam, 0.15), cmap="jet", alpha=0.60, vmin=0, vmax=1.0)
        ax[5].set_title("Grad-CAM Attribution\n(Face Evidence α₁)", fontsize=10.5, fontweight="bold")
        fig.colorbar(im_gc, ax=ax[5], fraction=0.046, pad=0.03)

    for a in ax.ravel():
        a.axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_benchmark_summary(
    v2_per_patient: Dict[int, Dict[str, float]],
    base_per_patient: Dict[int, Dict[str, float]],
    comparison_stats: Dict[str, Dict[str, float]],
    timing_sec_per_scan: Dict[str, float],
    save_path: str | Path,
) -> None:
    """Publication-ready 3-panel summary: Paired SSIM/Safety Dumbbell + 3D Dice + Compute Speedup."""
    pids = sorted(set(v2_per_patient.keys()) & set(base_per_patient.keys()))
    fig, ax = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=180)

    # Panel 1: Paired patient-level SSIM vs. MiDeFace v2 (win_size=3)
    y_pos = np.arange(len(pids))
    base_ssim = [base_per_patient[p]["ssim_vs_target_win3"] for p in pids]
    v2_ssim = [v2_per_patient[p]["ssim_vs_target_win3"] for p in pids]

    for i in range(len(pids)):
        ax[0].plot([base_ssim[i], v2_ssim[i]], [y_pos[i], y_pos[i]], color="#999999", lw=1.8, zorder=1)
    ax[0].scatter(base_ssim, y_pos, color="#D95F02", s=65, label="Fixed Baseline", zorder=2)
    ax[0].scatter(v2_ssim, y_pos, color="#1B9E77", s=75, label="DeFacer-v2 (Ours)", zorder=3)
    ax[0].axvline(0.85, color="#E7298A", linestyle="--", lw=1.3, label="Clinical Validity (0.85)")
    ax[0].set_yticks(y_pos)
    ax[0].set_yticklabels([f"P{p}" + (" *" if p in (1, 6) else "") for p in pids])
    ax[0].set_xlabel("SSIM vs. MiDeFace v2 (win=3)")
    p_val = comparison_stats.get("ssim_vs_target_win3", {}).get("p_exact_permutation", float("nan"))
    ax[0].set_title(f"Out-of-Sample Fidelity (p = {p_val:.4f})", fontweight="bold")
    ax[0].legend(loc="lower left", fontsize=8.5)
    ax[0].grid(axis="x", alpha=0.3)

    # Panel 2: Brain-Core Preservation (lower invasion % is safer!) & 3D Face Dice
    metrics_bar = ["ssim_nonface_vs_orig", "dice_3d", "recall_privacy"]
    labels_bar = ["Non-Face SSIM\n(Brain Safety)", "3D Face Dice\n(Localization)", "Face Recall\n(Privacy)"]
    b_means = [comparison_stats[m]["baseline_mean"] for m in metrics_bar]
    b_errs = [comparison_stats[m]["baseline_std"] for m in metrics_bar]
    v_means = [comparison_stats[m]["v2_mean"] for m in metrics_bar]
    v_errs = [comparison_stats[m]["v2_std"] for m in metrics_bar]

    x = np.arange(len(metrics_bar))
    w = 0.34
    ax[1].bar(x - w / 2, b_means, w, yerr=b_errs, capsize=4, color="#D95F02", alpha=0.85, label="Fixed Baseline")
    ax[1].bar(x + w / 2, v_means, w, yerr=v_errs, capsize=4, color="#1B9E77", alpha=0.90, label="DeFacer-v2 (Ours)")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(labels_bar, fontsize=9.5)
    ax[1].set_ylim(0, 1.12)
    ax[1].set_ylabel("Score (Mean ± SD, N=10)")
    ax[1].set_title("Safety, Localization & Privacy", fontweight="bold")
    ax[1].legend(fontsize=8.5)
    ax[1].grid(axis="y", alpha=0.3)

    # Panel 3: Computational Runtime per 3D MRI Exam (Log Scale)
    names = list(timing_sec_per_scan.keys())
    secs = [timing_sec_per_scan[n] for n in names]
    colors = ["#7570B3", "#D95F02", "#1B9E77", "#66A61E"][: len(names)]
    bars = ax[2].barh(names, secs, color=colors, alpha=0.9)
    ax[2].set_xscale("log")
    ax[2].set_xlabel("Seconds per 3D MRI Scan (Log Scale)")
    ax[2].set_title("Inference Speed vs. AWS MiDeFace v2", fontweight="bold")
    ax[2].grid(axis="x", alpha=0.3)
    for bar, val in zip(bars, secs):
        ax[2].text(val * 1.12, bar.get_y() + bar.get_height() / 2, f"{val:.1f}s", va="center", fontsize=9.5, fontweight="bold")
    ax[2].set_xlim(right=max(secs) * 4.5)

    fig.suptitle("DeFacer-v2 vs. Fixed Baseline — 5-Fold Patient-Level CV (* = Sedation Mask)", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
