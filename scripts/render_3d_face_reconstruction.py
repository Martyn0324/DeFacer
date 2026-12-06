#!/usr/bin/env python3
"""Render radiology-grade 3D front-view skin-surface facial reconstructions (ABNC 2027 XAI).

Generates two clinical comparison figures (matching standard PACS/OsiriX/3D Slicer 3D skin presets):
    1. Adult patient (default P8 or P5): 3-panel Original vs. MiDeFace v2 vs. DeFacer-v2.2.
    2. Pediatric patient with sedation mask (P6): 2-panel MiDeFace v2 vs. DeFacer-v2.2 ONLY
       (strictly omits the pediatric Original face to protect patient privacy).

Usage:
    python3 scripts/render_3d_face_reconstruction.py \
        --data-dir /home/antigravity/DeFacer/data \
        --labels /home/antigravity/DeFacer/docs/LABELS.txt \
        --results-dir /home/antigravity/DeFacer/results_v2_2 \
        --adult-id 8 --pediatric-id 6 --seed 42
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from defacer.data import STRATIFIED_5FOLDS, load_aligned_cohort, parse_labels_file
from defacer.train import TrainConfig, build_model, predict_patient_volume
from defacer.xai import plot_3d_skin_face_comparison


def _find_fold_for_patient(pid: int) -> int:
    for fold_idx, val_ids in enumerate(STRATIFIED_5FOLDS):
        if pid in val_ids:
            return fold_idx
    raise ValueError(f"Patient P{pid} not found in STRATIFIED_5FOLDS")


def _load_or_predict_patient(
    pid: int,
    volumes_map: dict,
    results_dir: Path,
    seed: int,
    device: torch.device,
) -> tuple | None:
    fold_idx = _find_fold_for_patient(pid)
    ckpt_path = results_dir / "checkpoints" / f"defacer_v2_seed{seed}_fold{fold_idx}.pt"
    metric_path = results_dir / "fold_metrics" / f"defacer_v2_seed{seed}_fold{fold_idx}.json"
    if not ckpt_path.exists():
        print(f"[SKIP] Checkpoint for unseen test patient P{pid} (Fold {fold_idx}) not found yet: {ckpt_path}")
        return None

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg_dict = ckpt.get("config", {})
    cfg = TrainConfig(**{k: v for k, v in cfg_dict.items() if hasattr(TrainConfig, k)})
    model = build_model("defacer_v2", cfg).to(device).eval()
    model.load_state_dict(ckpt["state_dict"])

    vol = volumes_map[pid]
    preds = predict_patient_volume(
        model,
        model_name="defacer_v2",
        vol=vol,
        device=device,
        batch_size=16 if device.type == "cuda" else 8,
        hard_gate_threshold=cfg.hard_gate_threshold,
        use_amp=(device.type == "cuda"),
    )
    metrics = None
    if metric_path.exists():
        mjson = json.loads(metric_path.read_text())
        metrics = mjson.get("patients", {}).get(str(pid))
    return preds["pred"], metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 3D front-view skin reconstructions for ABNC 2027 XAI.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory containing Original.npy & Defaced.npy")
    parser.add_argument("--labels", type=Path, required=True, help="Path to LABELS.txt")
    parser.add_argument("--results-dir", type=Path, required=True, help="Directory with checkpoints/ & figures/")
    parser.add_argument("--adult-id", type=int, default=8, help="Adult patient ID (e.g., 8, 5, or 0)")
    parser.add_argument("--pediatric-id", type=int, default=6, help="Pediatric sedation-mask patient ID (default: 6)")
    parser.add_argument("--seed", type=int, default=42, help="Seed to load unseen test-fold checkpoints from")
    parser.add_argument("--dz-ratio", type=float, default=0.65, help="Physical slice-to-inplane voxel ratio dz/dy")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (defaults to results-dir/figures)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = args.out_dir or (args.results_dir / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    records = {r.patient_id: r for r in parse_labels_file(args.labels)}
    target_ids = sorted({args.adult_id, args.pediatric_id})
    vols = load_aligned_cohort(args.data_dir / "Original.npy", args.data_dir / "Defaced.npy", patient_ids=target_ids)
    vmap = {v.patient_id: v for v in vols}

    # 1. Adult Patient (3-panel: Original vs. MiDeFace v2 vs. DeFacer-v2.2)
    adult_res = _load_or_predict_patient(args.adult_id, vmap, args.results_dir, args.seed, device)
    if adult_res is not None:
        pred_vol, metrics = adult_res
        vol = vmap[args.adult_id]
        rec = records[args.adult_id]
        tau_skin = vol.bg_value + 0.22 * (vol.head_tissue_med - vol.bg_value)
        metric_str = (
            f"SSIM={metrics['ssim_vs_target_win3']:.4f} | Cal. 3D Dice={metrics['dice_3d']:.3f} | "
            f"Brain Core Invasion={metrics['brain_core_invasion_pct']:.3f}%"
            if metrics
            else ""
        )
        out_adult = out_dir / f"P{args.adult_id}_05_3d_skin_face_reconstruction.png"
        plot_3d_skin_face_comparison(
            orig_vol=vol.orig,
            mideface_vol=vol.defaced_raw,
            defacer_vol=pred_vol,
            tau_skin=tau_skin,
            title=f"3D Skin-Surface Reconstruction — Adult P{args.adult_id} ({rec.diagnosis}, {rec.age_group}, {rec.sex})",
            subtitle=metric_str,
            save_path=out_adult,
            include_original=True,
            dz_ratio=args.dz_ratio,
        )
        print(f"Saved Adult 3D skin reconstruction: {out_adult}")

    # 2. Pediatric Patient with Sedation Mask (2-panel ONLY: MiDeFace v2 vs. DeFacer-v2.2; NO Original!)
    ped_res = _load_or_predict_patient(args.pediatric_id, vmap, args.results_dir, args.seed, device)
    if ped_res is not None:
        pred_vol, metrics = ped_res
        vol = vmap[args.pediatric_id]
        rec = records[args.pediatric_id]
        tau_skin = vol.bg_value + 0.22 * (vol.head_tissue_med - vol.bg_value)
        metric_str = (
            f"SSIM={metrics['ssim_vs_target_win3']:.4f} | Cal. 3D Dice={metrics['dice_3d']:.3f} | "
            f"Brain Core Invasion={metrics['brain_core_invasion_pct']:.3f}%  [Original omitted for pediatric privacy]"
            if metrics
            else "[Original omitted for pediatric privacy]"
        )
        out_ped = out_dir / f"P{args.pediatric_id}_05_3d_skin_face_reconstruction_anonymized_only.png"
        plot_3d_skin_face_comparison(
            orig_vol=None,
            mideface_vol=vol.defaced_raw,
            defacer_vol=pred_vol,
            tau_skin=tau_skin,
            title=f"3D Skin-Surface Reconstruction — Pediatric P{args.pediatric_id} ({rec.diagnosis}, Sedation Mask)",
            subtitle=metric_str,
            save_path=out_ped,
            include_original=False,
            dz_ratio=args.dz_ratio,
        )
        print(f"Saved Pediatric 3D skin reconstruction (anonymized only): {out_ped}")


if __name__ == "__main__":
    main()
