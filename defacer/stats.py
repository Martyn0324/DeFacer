"""Exact-sciences statistical analysis: Multi-Seed Monte-Carlo CIs, Exact Permutation & Wilcoxon Tests.

Designed to satisfy both clinical reviewers (95% CI, p < 0.05) and exact-sciences rigor:
    1. Multi-seed Monte-Carlo stability: aggregates independent random-seed CV runs per patient.
    2. Deterministic Monte-Carlo confidence intervals (N=1,000 fixed-seed draws + exact Student-t 95% CI).
    3. Exact two-sided Paired Permutation Test enumerating all 2^N = 1,024 sign-flips (for N=10 patients)
       — zero p-hacking, zero asymptotic approximation!
    4. Paired Wilcoxon Signed-Rank Test and Cohort Subgroup Safety Breakdown via LABELS.txt.
"""

from __future__ import annotations

from itertools import product
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy import stats

from .data import PatientRecord


def summarize_metric_ci(
    values: Sequence[float],
    n_mc: int = 1000,
    seed: int = 2026,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """Compute Mean, SD, Normal/t 95% CI, and Deterministic Monte-Carlo empirical 95% CI."""
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan")}

    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = std / np.sqrt(n) if n > 1 else 0.0

    # Exact Student-t CI for mean (appropriate for N=10 patients)
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=max(n - 1, 1))) if n > 1 else 0.0
    ci_t_low = mean - t_crit * se
    ci_t_high = mean + t_crit * se

    # Normal ±1.96*SD dispersion band (for patient-level spread reporting)
    norm_low = mean - 1.96 * std
    norm_high = mean + 1.96 * std

    # Deterministic Monte-Carlo resampling of the mean (fixed seed, reproducible)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_mc, n))
    mc_means = arr[idx].mean(axis=1)
    mc_low = float(np.percentile(mc_means, 100.0 * alpha / 2.0))
    mc_high = float(np.percentile(mc_means, 100.0 * (1.0 - alpha / 2.0)))

    return {
        "n": n,
        "mean": mean,
        "std": std,
        "median": float(np.median(arr)),
        "iqr_low": float(np.percentile(arr, 25)),
        "iqr_high": float(np.percentile(arr, 75)),
        "ci95_t_low": float(ci_t_low),
        "ci95_t_high": float(ci_t_high),
        "ci95_mc_low": mc_low,
        "ci95_mc_high": mc_high,
        "normal_2sd_low": float(norm_low),
        "normal_2sd_high": float(norm_high),
    }


def exact_paired_permutation_test(a: Sequence[float], b: Sequence[float], n_mc: int = 10_000, seed: int = 2026) -> float:
    """Two-sided paired permutation test on differences d = a - b.

    Enumerates all 2^N exact sign-flips when N <= 16 (2^10 = 1,024 exact permutations for N=10);
    falls back to fixed-seed Monte-Carlo permutations for N > 16.
    """
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    valid = np.isfinite(a_arr) & np.isfinite(b_arr)
    d = a_arr[valid] - b_arr[valid]
    n = len(d)
    if n == 0:
        return float("nan")
    obs = abs(float(np.mean(d)))
    if obs == 0.0:
        return 1.0

    if n <= 16:
        signs = np.asarray(list(product((-1.0, 1.0), repeat=n)), dtype=np.float64)  # (2^N, N)
        perm_means = np.abs((signs * d[None, :]).mean(axis=1))
        return float(np.mean(perm_means >= obs - 1e-12))

    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_mc, n))
    perm_means = np.abs((signs * d[None, :]).mean(axis=1))
    return float((np.sum(perm_means >= obs - 1e-12) + 1) / (n_mc + 1))


def paired_model_comparison(
    v2_per_patient: Dict[int, Dict[str, float]],
    base_per_patient: Dict[int, Dict[str, float]],
    metric_keys: Sequence[str],
    n_mc: int = 1000,
    seed: int = 2026,
) -> Dict[str, Dict[str, float]]:
    """Compare DeFacer-v2 vs. Fixed Baseline across identical held-out patients."""
    common_ids = sorted(set(v2_per_patient.keys()) & set(base_per_patient.keys()))
    report: Dict[str, Dict[str, float]] = {}

    for key in metric_keys:
        v2_vals = [v2_per_patient[pid].get(key, float("nan")) for pid in common_ids]
        base_vals = [base_per_patient[pid].get(key, float("nan")) for pid in common_ids]
        diffs = [v - b for v, b in zip(v2_vals, base_vals) if np.isfinite(v) and np.isfinite(b)]

        v2_sum = summarize_metric_ci(v2_vals, n_mc=n_mc, seed=seed)
        base_sum = summarize_metric_ci(base_vals, n_mc=n_mc, seed=seed)
        diff_sum = summarize_metric_ci(diffs, n_mc=n_mc, seed=seed)

        p_perm = exact_paired_permutation_test(v2_vals, base_vals, seed=seed)
        # Paired Wilcoxon signed-rank test (exact mode for small N)
        try:
            d_clean = np.asarray(diffs, dtype=np.float64)
            if len(d_clean) >= 5 and np.any(np.abs(d_clean) > 1e-12):
                _, p_wilcox = stats.wilcoxon(d_clean, alternative="two-sided", zero_method="wilcox")
                p_wilcox = float(p_wilcox)
            else:
                p_wilcox = float("nan")
        except ValueError:
            p_wilcox = float("nan")

        # Paired effect size (Cohen's dz)
        dz = float(diff_sum["mean"] / diff_sum["std"]) if diff_sum.get("std", 0.0) > 1e-12 else float("nan")

        report[key] = {
            "v2_mean": v2_sum["mean"],
            "v2_std": v2_sum["std"],
            "v2_ci95_low": v2_sum["ci95_mc_low"],
            "v2_ci95_high": v2_sum["ci95_mc_high"],
            "baseline_mean": base_sum["mean"],
            "baseline_std": base_sum["std"],
            "baseline_ci95_low": base_sum["ci95_mc_low"],
            "baseline_ci95_high": base_sum["ci95_mc_high"],
            "delta_mean": diff_sum["mean"],
            "delta_ci95_low": diff_sum["ci95_mc_low"],
            "delta_ci95_high": diff_sum["ci95_mc_high"],
            "cohens_dz": dz,
            "p_exact_permutation": p_perm,
            "p_wilcoxon": p_wilcox,
        }

    return report


def aggregate_multiseed_patient_metrics(
    seed_results: Dict[int, Dict[int, Dict[str, float]]],
) -> tuple[Dict[int, Dict[str, float]], Dict[str, Dict[str, float]]]:
    """Aggregate multi-seed Monte-Carlo CV runs.

    Args:
        seed_results: Mapping {seed -> {patient_id -> {metric_name -> float}}}.

    Returns:
        - patient_mean_metrics: {patient_id -> {metric -> mean across seeds}} (for paired patient-level tests)
        - seed_stability: {metric -> {mean_of_cohort_means, std_across_seeds, ci95_low, ci95_high}}
    """
    seeds = sorted(seed_results.keys())
    all_pids = sorted({pid for sr in seed_results.values() for pid in sr.keys()})
    all_keys = sorted({k for sr in seed_results.values() for m in sr.values() for k in m.keys()})

    patient_mean_metrics: Dict[int, Dict[str, float]] = {}
    for pid in all_pids:
        patient_mean_metrics[pid] = {}
        for k in all_keys:
            vals = [seed_results[s][pid][k] for s in seeds if pid in seed_results[s] and k in seed_results[s][pid] and np.isfinite(seed_results[s][pid][k])]
            patient_mean_metrics[pid][k] = float(np.mean(vals)) if vals else float("nan")

    seed_stability: Dict[str, Dict[str, float]] = {}
    for k in all_keys:
        cohort_means_per_seed = []
        for s in seeds:
            vals = [seed_results[s][pid][k] for pid in all_pids if pid in seed_results[s] and k in seed_results[s][pid] and np.isfinite(seed_results[s][pid][k])]
            if vals:
                cohort_means_per_seed.append(float(np.mean(vals)))
        if cohort_means_per_seed:
            m = float(np.mean(cohort_means_per_seed))
            sd = float(np.std(cohort_means_per_seed, ddof=1)) if len(cohort_means_per_seed) > 1 else 0.0
            seed_stability[k] = {
                "n_seeds": len(cohort_means_per_seed),
                "mc_seed_mean": m,
                "mc_seed_std": sd,
                "mc_seed_ci95_low": m - 1.96 * sd,
                "mc_seed_ci95_high": m + 1.96 * sd,
            }

    return patient_mean_metrics, seed_stability


def subgroup_audit(
    patient_metrics: Dict[int, Dict[str, float]],
    records: Sequence[PatientRecord],
    metric_keys: Sequence[str] = (
        "ssim_vs_target_win3",
        "ssim_nonface_vs_orig",
        "brain_core_invasion_pct",
        "dice_3d",
        "recall_privacy",
        "fedl_eu_mean_face",
    ),
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Stratify out-of-sample metrics across Diagnosis, Age, Sex, Ethnicity, and Sedation-Mask subgroups."""
    rec_map = {r.patient_id: r for r in records}
    groupings = {
        "diagnosis": lambda r: r.diagnosis,
        "age_group": lambda r: r.age_group,
        "sex": lambda r: r.sex,
        "ethnicity": lambda r: r.ethnicity,
        "sedation_mask": lambda r: "Sedation Mask (P1, P6)" if r.sedation_mask else "Standard Exam",
    }

    audit: Dict[str, Dict[str, Dict[str, float]]] = {}
    for axis_name, fn in groupings.items():
        buckets: Dict[str, List[int]] = {}
        for pid in sorted(patient_metrics.keys()):
            if pid in rec_map:
                label = fn(rec_map[pid])
                buckets.setdefault(label, []).append(pid)

        audit[axis_name] = {}
        for group_label, pids in sorted(buckets.items()):
            entry: Dict[str, float] = {"n_patients": float(len(pids))}
            for mk in metric_keys:
                vals = [patient_metrics[p].get(mk, float("nan")) for p in pids]
                clean = [v for v in vals if np.isfinite(v)]
                entry[f"{mk}_mean"] = float(np.mean(clean)) if clean else float("nan")
                entry[f"{mk}_std"] = float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0
            audit[axis_name][group_label] = entry
    return audit
