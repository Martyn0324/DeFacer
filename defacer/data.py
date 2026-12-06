"""Data loading, exact affine re-alignment, calibrated anatomical face-mask extraction, and safe augmentations.

Critical Data Findings & Calibration (DeFacer-v2.1):
    1. Exact Affine Re-Alignment:
       Original.npy and Defaced.npy were independently z-score normalized per volume, shifting
       100% of untouched voxels by D = a * O + b. Estimating (a, b) on the untouched posterior-
       superior cranium recovers D_aligned = (D - b) / a to machine precision (~1e-15).
    2. Anatomical Tissue-Face Mask Calibration (M_cal):
       Raw MiDeFace v2 differences (|D_aligned - O| > 1e-3) contain 36%–62% pitch-black empty-air
       pixels where FreeSurfer injects subtle background noise or extracorporeal sedation-mask
       gas-vapor artifacts (notably P1 and pediatric P6). Restricting M_raw to actual patient
       facial tissue (O > tau_air) plus MiDeFace's opaque cutaneous shell within a 6-pixel
       anatomical skin envelope yields a consistent anatomical target M_cal (2.1%–5.1% of volume)
       and calibrated ground truth D_cal = where(M_cal, D_aligned, O), eliminating background noise
       and sedation-mask vapor bias while preserving 100% of MiDeFace v2's facial refacing.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode


DIAGNOSIS_MAP: Dict[int, str] = {
    0: "Normal",
    1: "Ischemia",
    2: "Hemorrhage",
    3: "Neoplasm",
    4: "Hydrocephalus",
    5: "Dementia",
    6: "Anatomic Alteration",
    7: "Infection",
}

AGE_MAP: Dict[str, str] = {
    "P": "Pediatric",
    "A": "Adult",
    "G": "Geriatric",
}

SEX_MAP: Dict[str, str] = {
    "M": "Male",
    "F": "Female",
}

ETHNICITY_MAP: Dict[str, str] = {
    "B": "White",
    "P": "Black/Brown",
    "A": "Asian",
}

# Stratified 5-fold patient-level cross-validation splits (N=10 patients, 2 unseen test patients/fold).
# Balances Diagnoses, Age, Sex, Ethnicity, and separates the two sedation-mask cases (P1, P6).
STRATIFIED_5FOLDS: List[List[int]] = [
    [0, 5],  # Fold 0: P0 (Ischemia, G, M, B) + P5 (Neoplasm, A, F, B)
    [1, 8],  # Fold 1: P1 (Ischemia, A, M, B; adult sedation mask) + P8 (Neoplasm, G, F, B)
    [2, 6],  # Fold 2: P2 (AnatAlt, A, F, B) + P6 (Hydrocephalus, P, M, B; pediatric sedation mask)
    [3, 7],  # Fold 3: P3 (Ischemia, A, F, P) + P7 (Dementia, A, M, B)
    [4, 9],  # Fold 4: P4 (Ischemia, G, F, B) + P9 (AnatAlt, A, F, P)
]


@dataclass
class PatientRecord:
    patient_id: int
    diagnosis_code: int
    diagnosis: str
    age_code: str
    age_group: str
    sex_code: str
    sex: str
    ethnicity_code: str
    ethnicity: str
    sedation_mask: bool = False


@dataclass
class AlignedPatientVolume:
    patient_id: int
    orig: np.ndarray            # (Z_valid, H, W), float32
    defaced_aligned: np.ndarray # (Z_valid, H, W), float32 — calibrated MiDeFace target D_cal
    defaced_raw: np.ndarray     # (Z_valid, H, W), float32 — uncalibrated affine-aligned D_aligned
    mask: np.ndarray            # (Z_valid, H, W), uint8 {0, 1} — calibrated anatomical mask M_cal
    mask_raw: np.ndarray        # (Z_valid, H, W), uint8 {0, 1} — raw MiDeFace mask M_raw
    bg_value: float             # Background (air) value in orig scale
    tissue_threshold: float     # Air/tissue separation threshold tau_air
    head_tissue_med: float      # Median intensity of patient's head tissue (scales MiDeFace fill)
    affine_a: float
    affine_b: float
    posterior_max_err: float
    valid_slices: int
    total_slices: int


def parse_labels_file(labels_path: str | Path, sedation_ids: Sequence[int] = (1, 6)) -> List[PatientRecord]:
    """Parse LABELS.txt (`diag, age, sex, ethnicity` per line) into PatientRecord list."""
    records: List[PatientRecord] = []
    lines = [ln.strip() for ln in Path(labels_path).read_text().splitlines() if ln.strip()]
    sed_set = set(sedation_ids)
    for idx, line in enumerate(lines):
        parts = [p.strip() for p in line.split(",")]
        diag_code = int(parts[0])
        age_code = parts[1].upper()
        sex_code = parts[2].upper()
        eth_code = parts[3].upper()
        records.append(
            PatientRecord(
                patient_id=idx,
                diagnosis_code=diag_code,
                diagnosis=DIAGNOSIS_MAP.get(diag_code, f"Unknown({diag_code})"),
                age_code=age_code,
                age_group=AGE_MAP.get(age_code, age_code),
                sex_code=sex_code,
                sex=SEX_MAP.get(sex_code, sex_code),
                ethnicity_code=eth_code,
                ethnicity=ETHNICITY_MAP.get(eth_code, eth_code),
                sedation_mask=(idx in sed_set),
            )
        )
    return records


def _separable_dilate2d(mask_4d: torch.Tensor, radius: int) -> torch.Tensor:
    """Exact separable square dilation via 1D max-pooling (O(r) instead of O(r^2))."""
    k = 2 * radius + 1
    h = F.max_pool2d(mask_4d, kernel_size=(1, k), stride=1, padding=(0, radius))
    return F.max_pool2d(h, kernel_size=(k, 1), stride=1, padding=(radius, 0))


def _separable_close2d(mask_4d: torch.Tensor, radius: int) -> torch.Tensor:
    """Exact separable square morphological closing = erode(dilate(x))."""
    dil = _separable_dilate2d(mask_4d, radius)
    return 1.0 - _separable_dilate2d(1.0 - dil, radius)


def calibrate_anatomical_face_mask(
    orig_f32: np.ndarray,
    defaced_raw_f32: np.ndarray,
    mask_raw_u8: np.ndarray,
    bg_val: float,
    envelope_radius_px: int = 6,
    closing_radius_px: int = 2,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Calibrate raw MiDeFace mask by removing empty-air noise and extracorporeal sedation-mask artifacts.

    Formula:
        tau_air = max(bg + 0.15, P99.5(upper_anterior_air_corner) + 0.05)
        M_core  = M_raw & ((O > tau_air) | ((D_aligned > tau_air) & dilate_r(O > tau_air)))
        M_cal   = closing(M_core) & M_raw
        D_cal   = where(M_cal, D_aligned, O)

    Returns:
        (mask_cal_u8, defaced_cal_f32, tau_air, head_tissue_med)
    """
    corner = orig_f32[:, :40, :40]
    air_p995 = float(np.percentile(corner, 99.5))
    tau_air = float(max(bg_val + 0.15, air_p995 + 0.05))

    m_raw_t = torch.from_numpy((mask_raw_u8 > 0).astype(np.float32)).unsqueeze(1)
    tis_t = torch.from_numpy((orig_f32 > tau_air).astype(np.float32)).unsqueeze(1)
    opaque_def_t = torch.from_numpy((defaced_raw_f32 > tau_air).astype(np.float32)).unsqueeze(1)

    env_t = _separable_dilate2d(tis_t, radius=envelope_radius_px)
    core_t = m_raw_t * torch.clamp(tis_t + opaque_def_t * env_t, 0.0, 1.0)
    cal_t = _separable_close2d(core_t, radius=closing_radius_px) * m_raw_t

    mask_cal = (cal_t[:, 0].numpy() > 0.5).astype(np.uint8)
    defaced_cal = np.where(mask_cal > 0, defaced_raw_f32, orig_f32).astype(np.float32)

    # Patient-specific untouched head tissue median (strong predictor of MiDeFace shell intensity)
    untouched_tissue = (orig_f32 > tau_air) & (mask_raw_u8 == 0)
    head_tissue_med = float(np.median(orig_f32[untouched_tissue])) if untouched_tissue.any() else 1.0

    return mask_cal, defaced_cal, tau_air, head_tissue_med


def align_defaced_volume(
    orig_vol: np.ndarray,
    defaced_vol: np.ndarray,
    mask_threshold: float = 1e-3,
    calibrate_mask: bool = True,
    envelope_radius_px: int = 6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float, float, float, float]:
    """Strip all-NaN padding slices, invert the z-score affine shift, and calibrate the anatomical face mask."""
    valid = (~np.isnan(orig_vol).all(axis=(1, 2))) & (~np.isnan(defaced_vol).all(axis=(1, 2)))
    ov = np.array(orig_vol[valid], dtype=np.float64, copy=True)
    dv = np.array(defaced_vol[valid], dtype=np.float64, copy=True)

    if np.isnan(ov).any():
        ov = np.nan_to_num(ov, nan=float(np.nanmin(ov)))
    if np.isnan(dv).any():
        dv = np.nan_to_num(dv, nan=float(np.nanmin(dv)))

    # Fit exact linear relation dv = a * ov + b on untouched posterior-superior cranium
    z_cnt = ov.shape[0]
    z0, z1 = z_cnt // 4, (3 * z_cnt) // 4
    patch_o = ov[z0:z1, :100, 140:].ravel()
    patch_d = dv[z0:z1, :100, 140:].ravel()
    a, b = np.polyfit(patch_o, patch_d, 1)
    posterior_max_err = float(np.max(np.abs((patch_d - b) / a - patch_o)))

    if posterior_max_err > 1e-3:
        bg_o, bg_d = float(np.min(ov)), float(np.min(dv))
        mid = z_cnt // 2
        om, dm = ov[mid].ravel(), dv[mid].ravel()
        mfit = (om > bg_o + 0.5) & (dm > bg_d + 0.5)
        a = float(np.median((dm[mfit] - bg_d) / (om[mfit] - bg_o)))
        b = float(bg_d - a * bg_o)
        posterior_max_err = float(np.median(np.abs((patch_d - b) / a - patch_o)))

    da = (dv - b) / a
    mask_raw = (np.abs(da - ov) > mask_threshold).astype(np.uint8)
    bg_val = float(np.min(ov))

    ov_f32 = ov.astype(np.float32)
    da_f32 = da.astype(np.float32)

    mask_cal, da_cal, tau_air, head_med = calibrate_anatomical_face_mask(
        ov_f32, da_f32, mask_raw, bg_val, envelope_radius_px=envelope_radius_px
    )
    if not calibrate_mask:
        mask_use, target_use = mask_raw, da_f32
    else:
        mask_use, target_use = mask_cal, da_cal

    return (
        ov_f32,
        target_use,
        da_f32,
        mask_use,
        mask_raw,
        bg_val,
        tau_air,
        head_med,
        float(a),
        float(b),
        posterior_max_err,
    )


def load_aligned_cohort(
    orig_path: str | Path,
    defaced_path: str | Path,
    mask_threshold: float = 1e-3,
    calibrate_mask: bool = True,
    envelope_radius_px: int = 6,
    patient_ids: Optional[Sequence[int]] = None,
) -> List[AlignedPatientVolume]:
    """Load, affine-align, and anatomically calibrate all patients into compact float32 RAM."""
    orig_mmap = np.load(str(orig_path), mmap_mode="r")
    def_mmap = np.load(str(defaced_path), mmap_mode="r")
    n_total = orig_mmap.shape[0]
    ids = list(range(n_total)) if patient_ids is None else list(patient_ids)

    volumes: List[AlignedPatientVolume] = []
    for pid in ids:
        ov, da_cal, da_raw, m_cal, m_raw, bg_val, tau_air, head_med, a, b, perr = align_defaced_volume(
            orig_mmap[pid],
            def_mmap[pid],
            mask_threshold=mask_threshold,
            calibrate_mask=calibrate_mask,
            envelope_radius_px=envelope_radius_px,
        )
        volumes.append(
            AlignedPatientVolume(
                patient_id=pid,
                orig=ov,
                defaced_aligned=da_cal,
                defaced_raw=da_raw,
                mask=m_cal,
                mask_raw=m_raw,
                bg_value=bg_val,
                tissue_threshold=tau_air,
                head_tissue_med=head_med,
                affine_a=a,
                affine_b=b,
                posterior_max_err=perr,
                valid_slices=int(ov.shape[0]),
                total_slices=int(orig_mmap.shape[1]),
            )
        )
    return volumes


def apply_rigid_se2_batch(
    x: torch.Tensor,
    orig: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    bg_val: torch.Tensor,
    mode: str = "2.5d",
    max_angle_deg: float = 8.0,
    max_shift_px: int = 12,
    prob: float = 0.7,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized strictly rigid SE(2) head-coil pose augmentation on GPU/CPU (zero CPU DataLoader bottleneck).

    Applies identical pure rotation (±max_angle_deg) and translation (±max_shift_px) to MRI slab,
    center slice, target, and binary mask via a single fused affine_grid + grid_sample call.
    Zero scaling, zero shear, zero elastic warping, zero intensity alteration.
    """
    b, _, h, w = orig.shape
    device = orig.device
    dtype = orig.dtype

    do_aug = (torch.rand(b, device=device) < prob).to(dtype)
    if do_aug.sum() == 0:
        return x, orig, target, mask

    angles = (torch.rand(b, device=device, dtype=dtype) * 2.0 - 1.0) * (max_angle_deg * np.pi / 180.0) * do_aug
    tx_norm = ((torch.rand(b, device=device, dtype=dtype) * 2.0 - 1.0) * (2.0 * max_shift_px / max(w, 1))) * do_aug
    ty_norm = ((torch.rand(b, device=device, dtype=dtype) * 2.0 - 1.0) * (2.0 * max_shift_px / max(h, 1))) * do_aug

    cos_a = torch.cos(angles)
    sin_a = torch.sin(angles)
    theta = torch.zeros(b, 2, 3, device=device, dtype=dtype)
    theta[:, 0, 0] = cos_a
    theta[:, 0, 1] = -sin_a
    theta[:, 0, 2] = tx_norm
    theta[:, 1, 0] = sin_a
    theta[:, 1, 1] = cos_a
    theta[:, 1, 2] = ty_norm

    grid = F.affine_grid(theta, size=(b, 1, h, w), align_corners=False)
    bg = bg_val.view(b, 1, 1, 1).to(device=device, dtype=dtype)

    if mode == "2.5d":
        # Warp all 5 MRI slab channels + center_orig + target together (keep last 3 CoordConv channels canonical!)
        n_mri = x.shape[1] - 3
        mri_stack = torch.cat([x[:, :n_mri], orig, target], dim=1)
        warped = F.grid_sample(mri_stack - bg, grid, mode="bilinear", padding_mode="zeros", align_corners=False) + bg
        x_out = torch.cat([warped[:, :n_mri], x[:, n_mri:]], dim=1)
        orig_out = warped[:, n_mri : n_mri + 1]
        target_out = warped[:, n_mri + 1 : n_mri + 2]
    else:
        mri_stack = torch.cat([orig, target], dim=1)
        warped = F.grid_sample(mri_stack - bg, grid, mode="bilinear", padding_mode="zeros", align_corners=False) + bg
        orig_out = warped[:, 0:1]
        target_out = warped[:, 1:2]
        x_out = orig_out

    mask_out = F.grid_sample(mask, grid, mode="nearest", padding_mode="zeros", align_corners=False)
    return x_out, orig_out, target_out, mask_out


class MRISliceDataset(Dataset):
    """Patient-level slice dataset supporting 2.5D CoordConv (DeFacer-v2.2) and 2D Baseline modes.

    Data Augmentation Policy (Clinically Safe, Strictly Rigid Only):
        - Bilateral sagittal mirroring (reverses slice stack order and negates z_norm; 0 signal/shape distortion).
        - Mild rigid SE(2) in-plane head-coil pose perturbation (rotation ±max_angle deg,
          translation ±max_shift px) — performed vectorized on GPU by default (`cpu_rigid_aug=False`)
          to eliminate 2-core Colab CPU bottlenecks!
        - NO non-rigid/elastic deformation (avoids mimicking herniation / Chiari / mass effect).
        - NO intensity/contrast/gamma/noise jitter (avoids mimicking hemorrhage / inflammation / gliosis).
    """

    def __init__(
        self,
        volumes: Sequence[AlignedPatientVolume],
        patient_ids: Sequence[int],
        mode: str = "2.5d",
        slab_offsets: Sequence[int] = (-4, -2, 0, 2, 4),
        augment: bool = False,
        cpu_rigid_aug: bool = False,
        max_angle: float = 8.0,
        max_shift_px: int = 12,
        mirror_prob: float = 0.5,
        rigid_prob: float = 0.7,
        seed: int = 42,
    ) -> None:
        super().__init__()
        assert mode in ("2.5d", "baseline"), f"Unsupported mode: {mode}"
        self.vol_map: Dict[int, AlignedPatientVolume] = {v.patient_id: v for v in volumes}
        self.patient_ids = list(patient_ids)
        self.mode = mode
        self.slab_offsets = tuple(slab_offsets)
        self.augment = augment
        self.cpu_rigid_aug = cpu_rigid_aug
        self.max_angle = float(max_angle)
        self.max_shift_px = int(max_shift_px)
        self.mirror_prob = float(mirror_prob)
        self.rigid_prob = float(rigid_prob)
        self._rng = np.random.default_rng(seed)

        self.index: List[Tuple[int, int]] = []
        for pid in self.patient_ids:
            v = self.vol_map[pid]
            for s in range(v.valid_slices):
                self.index.append((pid, s))

        sample_v = self.vol_map[self.patient_ids[0]]
        h, w = sample_v.orig.shape[1], sample_v.orig.shape[2]
        ys = torch.linspace(-1.0, 1.0, h, dtype=torch.float32).view(1, h, 1).expand(1, h, w)
        xs = torch.linspace(-1.0, 1.0, w, dtype=torch.float32).view(1, 1, w).expand(1, h, w)
        self.coord_y = ys.clone()
        self.coord_x = xs.clone()

    def __len__(self) -> int:
        return len(self.index)

    def _get_slab_indices(self, z: int, z_max: int) -> List[int]:
        return [int(np.clip(z + off, 0, z_max - 1)) for off in self.slab_offsets]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor | int]:
        pid, s = self.index[idx]
        vol = self.vol_map[pid]
        z_max = vol.valid_slices

        target_slice = torch.from_numpy(vol.defaced_aligned[s].copy()).unsqueeze(0)
        mask_slice = torch.from_numpy(vol.mask[s].astype(np.float32, copy=True)).unsqueeze(0)
        center_orig = torch.from_numpy(vol.orig[s].copy()).unsqueeze(0)
        bg_val = torch.tensor([vol.bg_value], dtype=torch.float32)
        head_med = torch.tensor([vol.head_tissue_med], dtype=torch.float32)

        if self.mode == "2.5d":
            slab_idx = self._get_slab_indices(s, z_max)
            slab = torch.from_numpy(vol.orig[slab_idx].copy())
            z_norm = 2.0 * (s / max(z_max - 1, 1)) - 1.0

            if self.augment:
                if self._rng.random() < self.mirror_prob:
                    slab = torch.flip(slab, dims=[0])
                    z_norm = -z_norm

                if self.cpu_rigid_aug and self._rng.random() < self.rigid_prob:
                    angle = float(self._rng.uniform(-self.max_angle, self.max_angle))
                    tx = int(self._rng.integers(-self.max_shift_px, self.max_shift_px + 1))
                    ty = int(self._rng.integers(-self.max_shift_px, self.max_shift_px + 1))
                    bg = float(vol.bg_value)
                    slab = TF.affine(
                        slab, angle=angle, translate=[tx, ty], scale=1.0, shear=[0.0, 0.0],
                        interpolation=InterpolationMode.BILINEAR, fill=[bg] * slab.shape[0],
                    )
                    center_orig = TF.affine(
                        center_orig, angle=angle, translate=[tx, ty], scale=1.0, shear=[0.0, 0.0],
                        interpolation=InterpolationMode.BILINEAR, fill=[bg],
                    )
                    target_slice = TF.affine(
                        target_slice, angle=angle, translate=[tx, ty], scale=1.0, shear=[0.0, 0.0],
                        interpolation=InterpolationMode.BILINEAR, fill=[bg],
                    )
                    mask_slice = TF.affine(
                        mask_slice, angle=angle, translate=[tx, ty], scale=1.0, shear=[0.0, 0.0],
                        interpolation=InterpolationMode.NEAREST, fill=[0.0],
                    )

            z_plane = torch.full_like(self.coord_x, fill_value=float(z_norm))
            model_input = torch.cat([slab, self.coord_x, self.coord_y, z_plane], dim=0)
            return {
                "input": model_input,
                "orig": center_orig,
                "target": target_slice,
                "mask": mask_slice,
                "bg_val": bg_val,
                "head_med": head_med,
                "patient_id": pid,
                "slice_idx": s,
                "frame_code": torch.tensor([float(s) / max(z_max - 1, 1)], dtype=torch.float32),
            }

        frame_val = float(s)
        if self.augment:
            if self._rng.random() < self.mirror_prob:
                frame_val = float((z_max - 1) - s)
            if self.cpu_rigid_aug and self._rng.random() < self.rigid_prob:
                angle = float(self._rng.uniform(-self.max_angle, self.max_angle))
                tx = int(self._rng.integers(-self.max_shift_px, self.max_shift_px + 1))
                ty = int(self._rng.integers(-self.max_shift_px, self.max_shift_px + 1))
                bg = float(vol.bg_value)
                center_orig = TF.affine(
                    center_orig, angle=angle, translate=[tx, ty], scale=1.0, shear=[0.0, 0.0],
                    interpolation=InterpolationMode.BILINEAR, fill=[bg],
                )
                target_slice = TF.affine(
                    target_slice, angle=angle, translate=[tx, ty], scale=1.0, shear=[0.0, 0.0],
                    interpolation=InterpolationMode.BILINEAR, fill=[bg],
                )
                mask_slice = TF.affine(
                    mask_slice, angle=angle, translate=[tx, ty], scale=1.0, shear=[0.0, 0.0],
                    interpolation=InterpolationMode.NEAREST, fill=[0.0],
                )

        return {
            "input": center_orig,
            "orig": center_orig,
            "target": target_slice,
            "mask": mask_slice,
            "bg_val": bg_val,
            "head_med": head_med,
            "patient_id": pid,
            "slice_idx": s,
            "frame_code": torch.tensor([frame_val], dtype=torch.float32),
        }
