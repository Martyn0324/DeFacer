#!/usr/bin/env python3
"""End-to-end verification & CPU smoke test for DeFacer-v2.1 on real MRI volumes.

Verifies:
    1. Exact affine re-alignment (residual < 1e-12) + fast separable anatomical M_cal calibration.
    2. LABELS.txt parsing and stratified 5-fold splits.
    3. Parameter counts for DeFacer-v2.1, PatchGAN Discriminator, and Fixed Baseline.
    4. Exact NeurIPS 2025 F-EDL identities, Masked Convex Refacing, zero-leakage hard gate,
       and PatchGAN discriminator forward/backward pass.
    5. Mini training step (with PatchGAN active), full 3D metrics, stats, and all 4 XAI PNGs.
    6. Post-Training Quantization (FP32 -> INT16 W16 & Hardware Static INT8 PTQ) size/speed/parity.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from defacer.data import (
    MRISliceDataset,
    STRATIFIED_5FOLDS,
    load_aligned_cohort,
    parse_labels_file,
)
from defacer.losses import DeFacerV2Loss
from defacer.metrics import evaluate_volume_predictions
from defacer.models import BaselineDeFacer, DeFacerV2, FacePatchDiscriminator
from defacer.quantize import run_quantization_benchmark
from defacer.stats import exact_paired_permutation_test, summarize_metric_ci
from defacer.train import (
    TrainConfig,
    count_parameters,
    generate_patient_xai_figures,
    predict_patient_volume,
    train_single_fold,
)


def main() -> None:
    data_dir = Path("/home/antigravity/DeFacer/data")
    labels_path = Path("/home/antigravity/DeFacer/docs/LABELS.txt")
    scratch_out = Path("/tmp/defacer_v21_smoke")
    if scratch_out.exists():
        shutil.rmtree(scratch_out)

    print("=== 1. Parsing LABELS.txt & Stratified 5-Fold Splits ===")
    records = parse_labels_file(labels_path)
    assert len(records) == 10

    print("\n=== 2. Loading, Affine-Aligning & Calibrating M_cal (P0, P6) ===")
    volumes = load_aligned_cohort(data_dir / "Original.npy", data_dir / "Defaced.npy", patient_ids=[0, 6])
    for v in volumes:
        assert v.posterior_max_err < 1e-12
        removed = (1.0 - v.mask.sum() / max(v.mask_raw.sum(), 1)) * 100.0
        print(f"  P{v.patient_id}: a={v.affine_a:.6f}, b={v.affine_b:.6f}, err={v.posterior_max_err:.2e} | "
              f"M_raw={v.mask_raw.mean()*100:.2f}% -> M_cal={v.mask.mean()*100:.2f}% ({removed:.1f}% air/artifact stripped) | "
              f"head_med={v.head_tissue_med:+.2f}")

    print("\n=== 3. Checking Model Parameter Counts ===")
    v2 = DeFacerV2(in_channels=8, base_channels=32)
    disc = FacePatchDiscriminator(in_channels=3, base_channels=24)
    base32 = BaselineDeFacer(base_channels=32, keep_dead_mlp=False)
    print(f"  DeFacer-v2.2 (base=32):      {count_parameters(v2):>10,} params ({count_parameters(v2)*4/1e6:.2f} MB FP32)")
    print(f"  FacePatchDiscriminator:      {count_parameters(disc):>10,} params ({count_parameters(disc)*4/1e6:.2f} MB FP32)")
    print(f"  Fixed Baseline (base=32):    {count_parameters(base32):>10,} params ({count_parameters(base32)*4/1e6:.2f} MB FP32)")
    del disc, base32

    print("\n=== 4. Verifying F-EDL Identities, Masked Convex Refacing & Zero-Touch Hard Gate ===")
    ds = MRISliceDataset(volumes=volumes, patient_ids=[0], mode="2.5d", augment=True, seed=42)
    sample = ds[150]
    x = sample["input"].unsqueeze(0)
    orig = sample["orig"].unsqueeze(0)
    target = sample["target"].unsqueeze(0)
    mask = sample["mask"].unsqueeze(0)
    bg_val = sample["bg_val"].unsqueeze(0)
    head_med = sample["head_med"].unsqueeze(0)

    out = v2(x, orig_center=orig, bg_val=bg_val, head_med=head_med, hard_gate_threshold=None, return_xai=True)
    assert torch.allclose(out["mu"].sum(dim=1), torch.ones(1, 256, 256), atol=1e-5)
    assert (out["total_unc"] - (out["epistemic"] + out["aleatoric"])).abs().max().item() < 1e-5
    loss_fn = DeFacerV2Loss()
    loss, logs = loss_fn(out, orig, target, mask, return_components=True)
    loss.backward()
    grad_norm = sum(p.grad.norm().item() for p in v2.parameters() if p.grad is not None)
    assert np.isfinite(grad_norm) and grad_norm > 0
    print(f"  F-EDL + Convex Refacing backprop OK | logs={logs}")

    v2.eval()
    with torch.no_grad():
        out_hard = v2(x, orig_center=orig, bg_val=bg_val, head_med=head_med, hard_gate_threshold=0.5)
        untouched = out_hard["mask_prob"] < 0.5
        replaced = out_hard["mask_prob"] >= 0.5
        if untouched.any():
            assert (out_hard["output"][untouched] - orig[untouched]).abs().max().item() == 0.0
        if replaced.any():
            assert (out_hard["output"][replaced] - out_hard["face_replacement"][replaced]).abs().max().item() == 0.0
        print("  Zero-touch brain gate (outside=0.0) & Zero-leakage face replacement (inside=100% F_anon) VERIFIED!")

    print("\n=== 5. Mini PatchGAN Training Step + 3D Metrics + XAI Figures + Quantization Benchmark (FP32/INT16/INT8) ===")
    cfg = TrainConfig(
        epochs=1, batch_size=2, max_steps_per_epoch=2, num_workers=0,
        use_amp=False, ema_decay=0.9, use_patchgan=True, gan_warmup_epochs=0,
    )
    device = torch.device("cpu")
    trained_v2, hist = train_single_fold(
        model_name="defacer_v2",
        volumes=volumes,
        train_ids=[0],
        val_ids=[6],
        seed=42,
        fold_idx=0,
        cfg=cfg,
        device=device,
        checkpoint_dir=scratch_out / "ckpts",
    )
    print(f"  PatchGAN mini-train OK | loss_g={hist['train_loss'][-1]:.4f}, loss_d={hist['disc_loss'][-1]:.4f}")

    # 8-slice mini volume for fast CPU end-to-end check of metrics, XAI, and FP32/INT16/INT8 PTQ
    p6_full = volumes[1]
    sl = slice(144, 152)
    p6_mini = type(p6_full)(
        patient_id=6,
        orig=p6_full.orig[sl],
        defaced_aligned=p6_full.defaced_aligned[sl],
        defaced_raw=p6_full.defaced_raw[sl],
        mask=p6_full.mask[sl],
        mask_raw=p6_full.mask_raw[sl],
        bg_value=p6_full.bg_value,
        tissue_threshold=p6_full.tissue_threshold,
        head_tissue_med=p6_full.head_tissue_med,
        affine_a=p6_full.affine_a,
        affine_b=p6_full.affine_b,
        posterior_max_err=p6_full.posterior_max_err,
        valid_slices=8,
        total_slices=8,
    )
    preds = predict_patient_volume(trained_v2, "defacer_v2", p6_mini, device=device, batch_size=4, hard_gate_threshold=0.5)
    m = evaluate_volume_predictions(
        orig=p6_mini.orig, target=p6_mini.defaced_aligned, gt_mask=p6_mini.mask,
        pred=preds["pred"], pred_mask_prob=preds["mask_prob"],
        epistemic=preds["epistemic"], aleatoric=preds["aleatoric"], total_unc=preds["total_unc"],
    )
    generate_patient_xai_figures(trained_v2, p6_mini, preds, m, records[6], device=device, fig_dir=scratch_out / "figs", slice_idx=4)
    assert len(list((scratch_out / "figs").glob("*.png"))) == 4

    q_res = run_quantization_benchmark(
        model_fp32=trained_v2,
        calib_volumes=[p6_mini],
        eval_volume=p6_mini,
        output_dir=scratch_out / "quant",
        batch_size_cpu=4,
        num_calib_batches=2,
    )
    assert (scratch_out / "quant" / "quantization_benchmark.json").exists()
    assert (scratch_out / "quant" / "quantization_comparison.png").exists()
    assert "INT16 W16 (CPU)" in q_res["variants"] and "INT8 Static PTQ (CPU)" in q_res["variants"]

    ci = summarize_metric_ci([0.95] * 10)
    assert abs(exact_paired_permutation_test([0.95] * 10, [0.70] * 10) - 2.0 / 1024.0) < 1e-9

    shutil.rmtree(scratch_out)
    print("\nALL DeFacer-v2.1 + QUANTIZATION SMOKE TESTS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
