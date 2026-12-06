#!/usr/bin/env python3
"""Standalone CLI script to run Post-Training Quantization (FP32 -> FP16 / INT16 / INT8) benchmark.

Example:
    python3 scripts/benchmark_quantization.py \
        --ckpt /path/to/defacer_v2_seed42_fold1.pt \
        --data-dir /path/to/DeFacer/data \
        --eval-patient 8 \
        --out-dir /path/to/results_v2_1/quantization
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch

from defacer.data import load_aligned_cohort
from defacer.models import DeFacerV2
from defacer.quantize import run_quantization_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark DeFacer-v2.1 FP32 vs FP16 / INT16 / INT8 PTQ.")
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to trained FP32 DeFacer-v2.1 checkpoint (.pt)")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory containing Original.npy and Defaced.npy")
    parser.add_argument("--eval-patient", type=int, default=None, help="Held-out patient ID to evaluate (defaults to first val_id in checkpoint)")
    parser.add_argument("--out-dir", type=Path, default=Path("./quantization_results"), help="Output directory for JSON and comparison plot")
    parser.add_argument("--calib-batches", type=int, default=16, help="Number of training batches for INT8 static observer calibration")
    parser.add_argument("--aws-sec", type=float, default=360.0, help="AWS c6a.8xlarge MiDeFace v2 reference runtime (s/scan)")
    args = parser.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    train_ids = ckpt.get("train_ids", [0, 2, 3, 4])
    val_ids = ckpt.get("val_ids", [8])
    eval_pid = args.eval_patient if args.eval_patient is not None else int(val_ids[0])
    base_ch = ckpt.get("config", {}).get("v2_base_channels", 32)

    # Load calibration patients (strictly from training fold — zero test leakage!) + eval patient
    calib_pids = [p for p in train_ids[:2] if p != eval_pid]
    needed = sorted(set(calib_pids + [eval_pid]))
    vols = load_aligned_cohort(args.data_dir / "Original.npy", args.data_dir / "Defaced.npy", patient_ids=needed)
    vol_map = {v.patient_id: v for v in vols}

    model = DeFacerV2(in_channels=8, base_channels=base_ch).eval()
    model.load_state_dict(ckpt["state_dict"])

    run_quantization_benchmark(
        model_fp32=model,
        calib_volumes=[vol_map[p] for p in calib_pids],
        eval_volume=vol_map[eval_pid],
        output_dir=args.out_dir,
        aws_mideface_sec_per_scan=args.aws_sec,
        num_calib_batches=args.calib_batches,
    )


if __name__ == "__main__":
    main()
