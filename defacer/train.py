"""Resumable 5-Fold Stratified CV & Multi-Seed Monte-Carlo Training Engine for DeFacer-v2.1.

v2.1 Improvements:
    - Trains on anatomically calibrated MiDeFace targets (M_cal & D_cal) to eliminate empty-air
      noise and extracorporeal sedation-mask vapor bias.
    - Uses Masked-Input Zero-Leakage Convex Replacement + optional lightweight Spectral-Normalized
      PatchGAN Discriminator (activated after warmup) + Sobel/Laplacian sharpness loss to eliminate
      blurry facial fade-out while keeping pure end-to-end learned MiDeFace-style refacing.
    - Longer training schedule (default 55 epochs, EMA decay 0.99) with FP16 AMP + GradScaler and
      strict FP32 guards inside F-EDL, Soft Dice, SSIM, and convex composition.
"""

from __future__ import annotations

import copy
import gc
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .data import (
    AlignedPatientVolume,
    MRISliceDataset,
    PatientRecord,
    STRATIFIED_5FOLDS,
    apply_rigid_se2_batch,
)
from .losses import DeFacerV2Loss
from .metrics import evaluate_volume_predictions
from .models import BaselineDeFacer, DeFacerV2, FacePatchDiscriminator, hinge_d_loss, hinge_g_loss
from .stats import (
    aggregate_multiseed_patient_metrics,
    paired_model_comparison,
    subgroup_audit,
)
from .xai import (
    compute_gradcam_face_evidence,
    plot_attention_flow_xai,
    plot_benchmark_summary,
    plot_clinical_2x3_overlay,
    plot_fedl_uncertainty_panel,
    plot_mpr_views,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class TrainConfig:
    epochs: int = 35
    baseline_epochs: int = 25
    batch_size: int = 12  # Keeps T4 VRAM safely at ~10.8/15.6 GB (bs=16 crosses the T4 allocator cliff!)
    lr: float = 3.5e-4
    disc_lr: float = 1.5e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 3
    grad_clip: float = 1.0
    ema_decay: float = 0.99
    ema_every_n_steps: int = 4
    use_amp: bool = True
    num_workers: int = 2
    hard_gate_threshold: float = 0.5
    # Modernized Patchify + Depthwise-Separable + SDPA Self-Attention Discriminator (lazy cadence)
    use_patchgan: bool = True
    gan_warmup_epochs: int = 4
    disc_every_n_steps: int = 2
    disc_base_channels: int = 24
    w_adv: float = 0.015
    # Model widths
    v2_base_channels: int = 32
    baseline_base_channels: int = 32
    # Augmentation (strictly rigid SE(2) vectorized on GPU + L-R sagittal mirror only)
    max_angle: float = 8.0
    max_shift_px: int = 12
    # Runtime safety cap for smoke tests (None = full epoch)
    max_steps_per_epoch: Optional[int] = None


class ModelEMA:
    """Exponential Moving Average of model weights in FP32 for smoother out-of-sample generalization."""

    def __init__(self, model: nn.Module, decay: float = 0.99) -> None:
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module, decay_override: Optional[float] = None) -> None:
        d = self.decay if decay_override is None else decay_override
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            mv = msd[k].detach()
            if v.dtype.is_floating_point:
                v.mul_(d).add_(mv, alpha=1.0 - d)
            else:
                v.copy_(mv)


def build_model(model_name: str, cfg: TrainConfig) -> nn.Module:
    if model_name == "defacer_v2":
        return DeFacerV2(in_channels=8, base_channels=cfg.v2_base_channels, kernel_size=7, dropout=0.1)
    if model_name == "baseline":
        return BaselineDeFacer(base_channels=cfg.baseline_base_channels, keep_dead_mlp=False)
    raise ValueError(f"Unknown model_name: {model_name}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_single_fold(
    model_name: str,
    volumes: Sequence[AlignedPatientVolume],
    train_ids: Sequence[int],
    val_ids: Sequence[int],
    seed: int,
    fold_idx: int,
    cfg: TrainConfig,
    device: torch.device,
    checkpoint_dir: Path,
) -> Tuple[nn.Module, Dict[str, List[float]]]:
    """Train one (model_name, seed, fold_idx) model with fast GPU rigid aug, AMP & DWConv+Attention D."""
    seed_everything(seed * 100 + fold_idx)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.cuda.reset_peak_memory_stats(device)

    mode = "2.5d" if model_name == "defacer_v2" else "baseline"
    n_epochs = cfg.epochs if model_name == "defacer_v2" else cfg.baseline_epochs

    train_ds = MRISliceDataset(
        volumes=volumes,
        patient_ids=train_ids,
        mode=mode,
        augment=True,
        cpu_rigid_aug=False,  # Vectorized on GPU below — eliminates 2-core Colab CPU bottleneck!
        max_angle=cfg.max_angle,
        max_shift_px=cfg.max_shift_px,
        seed=seed * 1000 + fold_idx,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(cfg.num_workers > 0),
        drop_last=(len(train_ds) >= cfg.batch_size),
    )

    model = build_model(model_name, cfg).to(device)
    ema_eff_decay = cfg.ema_decay ** max(cfg.ema_every_n_steps, 1)
    ema = ModelEMA(model, decay=ema_eff_decay) if cfg.ema_decay > 0 else None

    criterion = DeFacerV2Loss().to(device) if model_name == "defacer_v2" else nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    use_gan = bool(model_name == "defacer_v2" and cfg.use_patchgan)
    disc = FacePatchDiscriminator(in_channels=3, base_channels=cfg.disc_base_channels).to(device) if use_gan else None
    opt_d = (
        torch.optim.AdamW(disc.parameters(), lr=cfg.disc_lr, betas=(0.0, 0.99), weight_decay=cfg.weight_decay)
        if disc is not None
        else None
    )

    steps_per_epoch = min(len(train_loader), cfg.max_steps_per_epoch) if cfg.max_steps_per_epoch else len(train_loader)
    total_steps = max(n_epochs * steps_per_epoch, 1)
    warmup_steps = min(cfg.warmup_epochs * steps_per_epoch, total_steps // 3)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(warmup_steps, 1))
        progress = (step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    amp_enabled = bool(cfg.use_amp and device.type == "cuda")
    scaler_g = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    scaler_d = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    history: Dict[str, List[float]] = {"train_loss": [], "disc_loss": [], "lr": [], "epoch_sec": []}
    global_step = 0

    for epoch in range(n_epochs):
        t_ep0 = time.perf_counter()
        model.train()
        if disc is not None:
            disc.train()
        running_loss_t = torch.zeros((), device=device, dtype=torch.float32)
        running_d_loss_t = torch.zeros((), device=device, dtype=torch.float32)
        n_steps = 0
        n_d_steps = 0
        gan_active = bool(use_gan and epoch >= cfg.gan_warmup_epochs)

        pbar = tqdm(
            train_loader,
            total=steps_per_epoch,
            desc=f"[{model_name} | s{seed} | f{fold_idx}] Ep {epoch + 1}/{n_epochs}",
            leave=False,
        )
        for batch in pbar:
            if cfg.max_steps_per_epoch is not None and n_steps >= cfg.max_steps_per_epoch:
                break

            x = batch["input"].to(device, non_blocking=True)
            orig = batch["orig"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            bg_val = batch["bg_val"].to(device, non_blocking=True)
            head_med = batch["head_med"].to(device, non_blocking=True)
            frame_code = batch["frame_code"].to(device, non_blocking=True)

            # Fast GPU-vectorized strictly rigid SE(2) head-coil pose augmentation
            x, orig, target, mask = apply_rigid_se2_batch(
                x, orig, target, mask, bg_val,
                mode=mode, max_angle_deg=cfg.max_angle, max_shift_px=cfg.max_shift_px, prob=0.7,
            )

            # --- 1. Generator Forward ---
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                if model_name == "defacer_v2":
                    out = model(x, orig_center=orig, bg_val=bg_val, head_med=head_med, hard_gate_threshold=None)
                    loss_g, _ = criterion(out, orig, target, mask, return_components=False)
                else:
                    out = model(x, frame_code)
                    loss_g = criterion(out["output"].float(), target.float())

            # --- 2. Modernized Patchify+DWConv+SDPA Self-Attention Discriminator (lazy cadence) ---
            if gan_active and disc is not None and opt_d is not None:
                if (global_step % max(cfg.disc_every_n_steps, 1)) == 0:
                    opt_d.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                        om_det = out["orig_masked"].detach()
                        real_logits = disc(target, om_det, mask)
                        fake_logits_d = disc(out["output"].detach(), om_det, mask)
                        loss_d = hinge_d_loss(real_logits, fake_logits_d, mask)
                    scaler_d.scale(loss_d).backward()
                    scaler_d.unscale_(opt_d)
                    torch.nn.utils.clip_grad_norm_(disc.parameters(), max_norm=cfg.grad_clip)
                    scaler_d.step(opt_d)
                    scaler_d.update()
                    running_d_loss_t += loss_d.detach().float()
                    n_d_steps += 1
                    del real_logits, fake_logits_d, loss_d

                # Generator adversarial term
                for p in disc.parameters():
                    p.requires_grad_(False)
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                    fake_logits_g = disc(out["output"], out["orig_masked"].detach(), mask)
                    loss_adv = hinge_g_loss(fake_logits_g, mask)
                loss_g = loss_g + cfg.w_adv * loss_adv
                for p in disc.parameters():
                    p.requires_grad_(True)

            # --- 3. Generator Step with Exact AMP GradScaler + LR Scheduler Guard ---
            scale_before = scaler_g.get_scale() if amp_enabled else 1.0
            scaler_g.scale(loss_g).backward()
            scaler_g.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip)
            scaler_g.step(optimizer)
            scaler_g.update()
            # Only advance LR scheduler when optimizer.step() was not skipped by GradScaler overflow
            if (not amp_enabled) or (scaler_g.get_scale() >= scale_before):
                scheduler.step()

            global_step += 1
            if ema is not None and (global_step % max(cfg.ema_every_n_steps, 1) == 0):
                ema.update(model)

            running_loss_t += loss_g.detach().float()
            n_steps += 1
            if (n_steps % 15 == 0) or (n_steps == steps_per_epoch):
                pbar.set_postfix(loss=f"{float(running_loss_t.item()) / n_steps:.4f}")

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ep_sec = time.perf_counter() - t_ep0
        ep_loss = float(running_loss_t.item()) / max(n_steps, 1)
        ep_d_loss = float(running_d_loss_t.item()) / max(n_d_steps, 1) if n_d_steps > 0 else 0.0
        history["train_loss"].append(ep_loss)
        history["disc_loss"].append(ep_d_loss)
        history["lr"].append(float(optimizer.param_groups[0]["lr"]))
        history["epoch_sec"].append(ep_sec)

        # Print live speed + peak VRAM telemetry right after Epoch 1 and first GAN-active epoch
        if epoch == 0 or (use_gan and epoch == cfg.gan_warmup_epochs):
            vram_msg = ""
            if device.type == "cuda":
                peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
                tot_gb = torch.cuda.get_device_properties(device).total_memory / 1e9
                vram_msg = f" | Peak VRAM: {peak_gb:.2f}/{tot_gb:.2f} GB"
            est_min = ep_sec * n_epochs / 60.0
            phase = "GAN ON" if gan_active else "Warmup"
            print(
                f"  [TIMING | {model_name} s{seed} f{fold_idx} | Ep {epoch + 1}/{n_epochs} ({phase})] "
                f"{ep_sec:.1f}s ({n_steps / max(ep_sec, 1e-6):.2f} it/s){vram_msg} | "
                f"Est. fold: ~{est_min:.1f} min | loss={ep_loss:.4f}"
            )

    if ema is not None:
        ema.update(model, decay_override=0.5)
    eval_model = ema.ema if ema is not None else model
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = checkpoint_dir / f"{model_name}_seed{seed}_fold{fold_idx}.pt"
    torch.save(
        {
            "version": "2.2",
            "model_name": model_name,
            "seed": seed,
            "fold_idx": fold_idx,
            "train_ids": list(train_ids),
            "val_ids": list(val_ids),
            "config": asdict(cfg),
            "state_dict": eval_model.state_dict(),
            "history": history,
            "num_params": count_parameters(eval_model),
        },
        ckpt_path,
    )
    if disc is not None:
        del disc, opt_d
    return eval_model, history


@torch.no_grad()
def predict_patient_volume(
    model: nn.Module,
    model_name: str,
    vol: AlignedPatientVolume,
    device: torch.device,
    batch_size: int = 16,
    hard_gate_threshold: Optional[float] = 0.5,
    use_amp: bool = True,
) -> Dict[str, np.ndarray | float]:
    """Run full 3D slice-batched inference on an unseen patient and measure exact wall-clock runtime."""
    model.eval()
    mode = "2.5d" if model_name == "defacer_v2" else "baseline"
    ds = MRISliceDataset(volumes=[vol], patient_ids=[vol.patient_id], mode=mode, augment=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    z, h, w = vol.orig.shape
    pred_vol = np.zeros((z, h, w), dtype=np.float32)
    mask_prob_vol = np.zeros((z, h, w), dtype=np.float32) if model_name == "defacer_v2" else None
    epistemic_vol = np.zeros((z, h, w), dtype=np.float32) if model_name == "defacer_v2" else None
    aleatoric_vol = np.zeros((z, h, w), dtype=np.float32) if model_name == "defacer_v2" else None
    total_unc_vol = np.zeros((z, h, w), dtype=np.float32) if model_name == "defacer_v2" else None

    amp_enabled = bool(use_amp and device.type == "cuda")
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    cursor = 0
    for batch in loader:
        x = batch["input"].to(device)
        orig = batch["orig"].to(device)
        bg_val = batch["bg_val"].to(device)
        head_med = batch["head_med"].to(device)
        frame_code = batch["frame_code"].to(device)
        b = x.shape[0]

        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            if model_name == "defacer_v2":
                out = model(
                    x,
                    orig_center=orig,
                    bg_val=bg_val,
                    head_med=head_med,
                    hard_gate_threshold=hard_gate_threshold,
                )
                pred_vol[cursor : cursor + b] = out["output"][:, 0].float().cpu().numpy()
                mask_prob_vol[cursor : cursor + b] = out["mask_prob"][:, 0].float().cpu().numpy()
                epistemic_vol[cursor : cursor + b] = out["epistemic"][:, 0].float().cpu().numpy()
                aleatoric_vol[cursor : cursor + b] = out["aleatoric"][:, 0].float().cpu().numpy()
                total_unc_vol[cursor : cursor + b] = out["total_unc"][:, 0].float().cpu().numpy()
            else:
                out = model(x, frame_code)
                pred_vol[cursor : cursor + b] = out["output"][:, 0].float().cpu().numpy()
        cursor += b

    if device.type == "cuda":
        torch.cuda.synchronize()
    infer_sec = float(time.perf_counter() - t0)

    return {
        "pred": pred_vol,
        "mask_prob": mask_prob_vol,
        "epistemic": epistemic_vol,
        "aleatoric": aleatoric_vol,
        "total_unc": total_unc_vol,
        "infer_sec": infer_sec,
    }


def generate_patient_xai_figures(
    model: DeFacerV2,
    vol: AlignedPatientVolume,
    preds: Dict[str, np.ndarray | float],
    metrics: Dict[str, float],
    record: Optional[PatientRecord],
    device: torch.device,
    fig_dir: Path,
    slice_idx: Optional[int] = None,
) -> None:
    """Generate the complete neurosurgical XAI visual suite for one held-out patient."""
    pid = vol.patient_id
    s = slice_idx if slice_idx is not None else vol.valid_slices // 2

    tag = (
        f"P{pid} ({record.diagnosis}, {record.age_group}, {record.sex}"
        + (", Sedation Mask" if record.sedation_mask else "")
        + ")"
        if record is not None
        else f"Patient P{pid}"
    )

    title_2x3 = (
        f"{tag} — Slice {s}/{vol.valid_slices} | "
        f"SSIM={metrics['ssim_vs_target_win3']:.4f}, Brain SSIM={metrics['ssim_nonface_vs_orig']:.4f}, "
        f"Cal. 3D Dice={metrics['dice_3d']:.3f}, Brain Core Invasion={metrics['brain_core_invasion_pct']:.3f}%"
    )
    plot_clinical_2x3_overlay(
        orig_slice=vol.orig[s],
        target_slice=vol.defaced_aligned[s],
        pred_slice=preds["pred"][s],
        gt_mask_slice=vol.mask[s],
        pred_mask_prob_slice=preds["mask_prob"][s],
        epistemic_slice=preds["epistemic"][s],
        title=title_2x3,
        save_path=fig_dir / f"P{pid}_01_clinical_2x3_overlay.png",
    )

    plot_mpr_views(
        orig_vol=vol.orig,
        target_vol=vol.defaced_aligned,
        pred_vol=preds["pred"],
        pred_mask_vol=preds["mask_prob"],
        title=f"{tag} — Multi-Planar Reconstruction (MPR) & Signed Anonymization Delta",
        save_path=fig_dir / f"P{pid}_02_mpr_views.png",
    )

    ds = MRISliceDataset(volumes=[vol], patient_ids=[pid], mode="2.5d", augment=False)
    sample = ds[s]
    x = sample["input"].unsqueeze(0).to(device)
    orig_c = sample["orig"].unsqueeze(0).to(device)
    bg_v = sample["bg_val"].unsqueeze(0).to(device)
    hm_v = sample["head_med"].unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        out_xai = model(x, orig_center=orig_c, bg_val=bg_v, head_med=hm_v, hard_gate_threshold=0.5, return_xai=True)
    xai_maps = {
        k: out_xai[k][0, 0].float().cpu().numpy()
        for k in ("cbam_spatial", "att_dec4", "att_dec3", "att_dec2", "att_dec1")
    }
    plot_attention_flow_xai(
        orig_slice=vol.orig[s],
        xai_maps=xai_maps,
        mask_prob=preds["mask_prob"][s],
        gt_mask=vol.mask[s],
        title=f"{tag} — Multi-Scale Attention Gate & CBAM Spatial Progression",
        save_path=fig_dir / f"P{pid}_03_attention_flow.png",
    )

    gradcam = compute_gradcam_face_evidence(model, x, orig_c)
    plot_fedl_uncertainty_panel(
        orig_slice=vol.orig[s],
        target_slice=vol.defaced_aligned[s],
        pred_slice=preds["pred"][s],
        gt_mask=vol.mask[s],
        mask_prob=preds["mask_prob"][s],
        epistemic=preds["epistemic"][s],
        aleatoric=preds["aleatoric"][s],
        gradcam=gradcam,
        title=f"{tag} — NeurIPS 2025 F-EDL Uncertainty Decomposition & Grad-CAM",
        save_path=fig_dir / f"P{pid}_04_fedl_uncertainty_gradcam.png",
    )


def run_benchmark_experiment(
    volumes: Sequence[AlignedPatientVolume],
    records: Sequence[PatientRecord],
    output_dir: str | Path,
    seeds: Sequence[int] = (42, 137, 2026),
    seeds_per_model: Optional[Dict[str, Sequence[int]]] = None,
    models: Sequence[str] = ("defacer_v2", "baseline"),
    folds: Sequence[Sequence[int]] = STRATIFIED_5FOLDS,
    cfg: Optional[TrainConfig] = None,
    device: Optional[torch.device] = None,
    xai_patient_ids: Sequence[int] = (0, 1, 5, 6, 8),
    aws_mideface_sec_per_scan: float = 360.0,
) -> Dict:
    """Run full resumable multi-seed 5-fold patient-level CV benchmark + stats + XAI generation."""
    cfg = cfg or TrainConfig()
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_root = Path(output_dir)
    ckpt_dir = out_root / "checkpoints"
    metrics_dir = out_root / "fold_metrics"
    fig_dir = out_root / "figures"
    for d in (ckpt_dir, metrics_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)

    vol_map = {v.patient_id: v for v in volumes}
    rec_map = {r.patient_id: r for r in records}
    all_pids = sorted(vol_map.keys())

    all_seed_results: Dict[str, Dict[int, Dict[int, Dict[str, float]]]] = {m: {} for m in models}
    timings: Dict[str, List[float]] = {m: [] for m in models}
    param_counts: Dict[str, int] = {}

    for model_name in models:
        tmp_m = build_model(model_name, cfg)
        param_counts[model_name] = count_parameters(tmp_m)
        del tmp_m

        model_seeds = (
            list(seeds_per_model[model_name])
            if (seeds_per_model and model_name in seeds_per_model)
            else list(seeds)
        )

        for seed in model_seeds:
            all_seed_results[model_name][seed] = {}
            for fold_idx, val_ids in enumerate(folds):
                val_ids_present = [p for p in val_ids if p in vol_map]
                train_ids = [p for p in all_pids if p not in val_ids_present]
                if not val_ids_present or not train_ids:
                    continue

                metric_file = metrics_dir / f"{model_name}_seed{seed}_fold{fold_idx}.json"
                ckpt_file = ckpt_dir / f"{model_name}_seed{seed}_fold{fold_idx}.pt"

                if metric_file.exists() and ckpt_file.exists():
                    saved = json.loads(metric_file.read_text())
                    for pid_str, mdict in saved["patients"].items():
                        all_seed_results[model_name][seed][int(pid_str)] = mdict
                        if "infer_sec" in mdict:
                            timings[model_name].append(mdict["infer_sec"])
                    print(f"[RESUME] Loaded existing results: {metric_file.name}")
                    if model_name == "defacer_v2" and seed == model_seeds[0]:
                        missing_xai = [
                            p for p in val_ids_present
                            if p in xai_patient_ids and not (fig_dir / f"P{p}_04_fedl_uncertainty_gradcam.png").exists()
                        ]
                        if missing_xai:
                            model = build_model(model_name, cfg).to(device)
                            ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)
                            model.load_state_dict(ckpt["state_dict"])
                            for pid in missing_xai:
                                preds = predict_patient_volume(
                                    model, model_name, vol_map[pid], device,
                                    hard_gate_threshold=cfg.hard_gate_threshold, use_amp=cfg.use_amp,
                                )
                                generate_patient_xai_figures(
                                    model, vol_map[pid], preds,
                                    all_seed_results[model_name][seed][pid],
                                    rec_map.get(pid), device, fig_dir,
                                )
                            del model
                            gc.collect()
                            if device.type == "cuda":
                                torch.cuda.empty_cache()
                    continue

                eval_model, history = train_single_fold(
                    model_name=model_name,
                    volumes=volumes,
                    train_ids=train_ids,
                    val_ids=val_ids_present,
                    seed=seed,
                    fold_idx=fold_idx,
                    cfg=cfg,
                    device=device,
                    checkpoint_dir=ckpt_dir,
                )

                fold_patient_metrics: Dict[str, Dict[str, float]] = {}
                for pid in val_ids_present:
                    vol = vol_map[pid]
                    preds = predict_patient_volume(
                        eval_model,
                        model_name=model_name,
                        vol=vol,
                        device=device,
                        batch_size=max(cfg.batch_size, 16) if device.type == "cuda" else 4,
                        hard_gate_threshold=cfg.hard_gate_threshold if model_name == "defacer_v2" else None,
                        use_amp=cfg.use_amp,
                    )
                    mdict = evaluate_volume_predictions(
                        orig=vol.orig,
                        target=vol.defaced_aligned,
                        gt_mask=vol.mask,
                        pred=preds["pred"],
                        pred_mask_prob=preds["mask_prob"],
                        epistemic=preds["epistemic"],
                        aleatoric=preds["aleatoric"],
                        total_unc=preds["total_unc"],
                        mask_threshold=cfg.hard_gate_threshold,
                        compute_hd95=True,
                    )
                    mdict["infer_sec"] = float(preds["infer_sec"])
                    all_seed_results[model_name][seed][pid] = mdict
                    fold_patient_metrics[str(pid)] = mdict
                    timings[model_name].append(float(preds["infer_sec"]))

                    if model_name == "defacer_v2" and seed == model_seeds[0] and pid in xai_patient_ids:
                        generate_patient_xai_figures(
                            eval_model, vol, preds, mdict, rec_map.get(pid), device, fig_dir
                        )

                metric_file.write_text(
                    json.dumps(
                        {
                            "version": "2.2",
                            "model_name": model_name,
                            "seed": seed,
                            "fold_idx": fold_idx,
                            "patients": fold_patient_metrics,
                            "final_train_loss": history["train_loss"][-1] if history["train_loss"] else None,
                            "fold_train_sec": float(sum(history.get("epoch_sec", []))),
                        },
                        indent=2,
                    )
                )

                del eval_model
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    summary: Dict = {
        "version": "2.2",
        "mask_calibration": "anatomical_tissue_plus_6px_cutaneous_envelope",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "seeds": list(seeds),
        "seeds_per_model": {k: list(v) for k, v in seeds_per_model.items()} if seeds_per_model else None,
        "config": asdict(cfg),
        "param_counts": param_counts,
        "aws_mideface_sec_per_scan": aws_mideface_sec_per_scan,
        "models": {},
    }

    per_patient_agg: Dict[str, Dict[int, Dict[str, float]]] = {}
    for m in models:
        p_mean, s_stab = aggregate_multiseed_patient_metrics(all_seed_results[m])
        per_patient_agg[m] = p_mean
        mean_sec = float(np.mean(timings[m])) if timings[m] else float("nan")
        summary["models"][m] = {
            "num_params": param_counts[m],
            "mean_infer_sec_per_scan": mean_sec,
            "speedup_vs_aws_mideface": float(aws_mideface_sec_per_scan / max(mean_sec, 1e-6)),
            "per_patient": {str(k): v for k, v in p_mean.items()},
            "multiseed_mc_stability": s_stab,
            "subgroup_audit": subgroup_audit(p_mean, records),
        }

    if "defacer_v2" in per_patient_agg and "baseline" in per_patient_agg:
        key_metrics = [
            "ssim_vs_target_win3",
            "ssim_vs_target_win7",
            "ssim_face_bbox",
            "ssim_nonface_vs_orig",
            "psnr_vs_target",
            "mae_vs_target",
            "mae_face_roi",
            "mae_nonface",
            "nonface_invasion_pct",
            "brain_core_mae",
            "brain_core_invasion_pct",
            "dice_3d",
            "iou_3d",
            "recall_privacy",
            "precision_mask",
            "hd95_px",
            "infer_sec",
        ]
        comp = paired_model_comparison(
            v2_per_patient=per_patient_agg["defacer_v2"],
            base_per_patient=per_patient_agg["baseline"],
            metric_keys=key_metrics,
            n_mc=1000,
            seed=2026,
        )
        summary["paired_comparison_v2_vs_baseline"] = comp

        timing_chart = {
            "AWS c6a.8xlarge\n(MiDeFace v2)": aws_mideface_sec_per_scan,
            f"Fixed Baseline\n({summary['gpu_name'][:14]})": summary["models"]["baseline"]["mean_infer_sec_per_scan"],
            f"DeFacer-v2.2\n({summary['gpu_name'][:14]})": summary["models"]["defacer_v2"]["mean_infer_sec_per_scan"],
        }
        plot_benchmark_summary(
            v2_per_patient=per_patient_agg["defacer_v2"],
            base_per_patient=per_patient_agg["baseline"],
            comparison_stats=comp,
            timing_sec_per_scan=timing_chart,
            save_path=fig_dir / "summary_benchmark_abnc2027.png",
        )

    summary_path = out_root / "summary_report.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"Saved full statistical summary to: {summary_path}")
    return summary


def benchmark_cpu_latency(
    ckpt_path: str | Path,
    vol: AlignedPatientVolume,
    cfg: TrainConfig,
    model_name: str = "defacer_v2",
    batch_size: int = 8,
) -> float:
    """Measure full 3D MRI scan inference runtime on standard CPU."""
    cpu_device = torch.device("cpu")
    model = build_model(model_name, cfg).to(cpu_device)
    ckpt = torch.load(ckpt_path, map_location=cpu_device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    res = predict_patient_volume(
        model,
        model_name=model_name,
        vol=vol,
        device=cpu_device,
        batch_size=batch_size,
        hard_gate_threshold=cfg.hard_gate_threshold if model_name == "defacer_v2" else None,
        use_amp=False,
    )
    del model
    gc.collect()
    return float(res["infer_sec"])
