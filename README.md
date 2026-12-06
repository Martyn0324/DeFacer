# DeFacer-v2.2: Explainable 2.5D MedNeXt-Attention Dual-Head MRI Anonymizer with F-EDL & PTQ

An explainable, lightweight deep learning framework for **minimally invasive facial anonymization (defacing)** of sagittal T1w+Gd cranial MRI scans, trained to emulate **FreeSurfer MiDeFace v2** at a fraction of its cloud compute cost while mathematically guaranteeing zero intracranial alteration outside the predicted facial shell.

> **Privacy & Ethics Notice (LGPD / HIPAA / IRB):** This repository contains **code only**. Raw and anonymized MRI volumes (`*.npy`, `*.nii*`, `*.dcm`), model checkpoints (`*.pt`, `*.tar`), and patient metadata (`LABELS.txt`) are strictly excluded via `.gitignore` and must never be committed.

---

## Core Innovations (`v2.2`)

1. **Machine-Precision Affine Alignment & Calibrated Anatomical Mask (`defacer/data.py`)**
   - Inverts per-volume independent z-score shifts ($D = a \cdot O + b$, max posterior-cranium residual $\le 5.8 \times 10^{-15}$).
   - Calibrates ground-truth masks ($M_{\text{cal}}$) by restricting MiDeFace v2's modification mask to patient facial tissue plus its immediate 6-pixel anterior cutaneous envelope, removing 36%–62% empty-air noise and extracorporeal sedation-mask gas-vapor artifacts (`P1`, pediatric `P6`).
2. **2.5D MedNeXt-Attention Dual-Head + Masked Convex Refacing (`defacer/models/defacer_v2.py`)**
   - 5-slice sagittal slab + 3D CoordConv → MedNeXt ($7 \times 7$ depthwise separable conv + GroupNorm) + 4 multi-scale Attention Gates + Bottleneck CBAM (`~6.19M` params, `~23.7 MB` FP32).
   - **Zero-Leakage Masked Convex Replacement:** Masks out original facial voxels before the refacing head (conditioned on patient head-tissue median intensity) and composes $\hat{Y} = (1 - G) \odot O + G \odot \hat{F}_{\text{anon}}$ — guaranteeing **0.0000% brain modification** outside $G$ and **0% original nose/lip ghosting** inside $G$.
   - **Modernized Patchify + Depthwise-Separable + Self-Attention Discriminator (`defacer/models/discriminator.py`):** Ultra-lightweight (`~48K` params) `4×4` stride-4 ConvNeXt patchify stem + `5×5` DWConv + SDPA Multi-Head Self-Attention (`16×16`, 4 heads) conditional discriminator (lazy 2-step cadence) + Sobel/Laplacian sharpness loss breaks L1/MSE facial blur at minimal compute & VRAM overhead.
3. **Flexible Evidential Deep Learning — F-EDL (`defacer/models/fedl.py`)**
   - Faithful pixel-wise implementation of Yoon & Kim (*NeurIPS 2025*, `arXiv:2510.18322v2`) providing single-forward-pass Aleatoric & Epistemic uncertainty maps (strictly computed in FP32).
4. **Post-Training Quantization (`defacer/quantize.py`, `scripts/benchmark_quantization.py`)**
   - Evaluates **`FP32` → `FP16` / `INT16 (W16)` / `INT8 (Hardware Static PTQ)`** on storage size, CPU/GPU latency vs. AWS `c6a.8xlarge` MiDeFace v2, and zero-QAT metric preservation (keeping `FEDLMaskHead` in FP32).
5. **Clinically Safe Augmentation & Exact-Sciences Validation (`defacer/stats.py`)**
   - Strictly rigid $SE(2)$ head-coil pose perturbations ($\pm 8^\circ, \pm 12\text{ px}$) + bilateral sagittal mirroring only (no elastic warping, no intensity jitter).
   - Stratified 5-fold patient-level CV × multi-seed Monte-Carlo, deterministic 95% CIs, exact $2^{10}$ paired permutation test, Wilcoxon test, and clinical subgroup safety audit.

---

## Quick Start

### Google Colab (T4 GPU)
Open `notebooks/DeFacer_v2_ABNC2027_Colab.ipynb` in Google Colab, select **T4 GPU**, and click **Run All**.

### Local Smoke Test
```bash
python3 scripts/smoke_test.py
```

### Post-Training Quantization CLI (`FP32` → `FP16` / `INT16` / `INT8`)
```bash
python3 scripts/benchmark_quantization.py \
  --ckpt /path/to/defacer_v2_seed42_fold1.pt \
  --data-dir /path/to/DeFacer/data \
  --eval-patient 8 \
  --out-dir ./quantization_results
```

### Radiology-Grade 3D Skin-Surface Facial Reconstruction CLI
```bash
python3 scripts/render_3d_face_reconstruction.py \
  --data-dir /path/to/DeFacer/data \
  --labels /path/to/LABELS.txt \
  --results-dir /path/to/results_v2_2 \
  --adult-id 8 --pediatric-id 6 --seed 42
```
*(Automatically omits the pediatric original face to protect patient privacy; renders MiDeFace v2 vs. DeFacer-v2.2 only for the pediatric subject.)*

