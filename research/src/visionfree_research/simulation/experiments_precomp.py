"""
experiments_precomp.py — Reproducible Inverse Pre-Compensation Benchmark Harness.
Part of VISIONFREE Phase 5.4: Inverse Optical Pre-Compensation Engine.

Executes controlled, reproducible inverse optical pre-compensation experiments across
all 42 synthetic benchmark targets (or a configured subset) and canonical optical cases,
evaluating uncompensated forward blur alongside Wiener, Tikhonov, Display-Constrained
Optimization (MFISTA), and Richardson-Lucy (reference comparison).

Metric Domains Reported Explicitly:
    - Linear light domain: rmse_linear, psnr_linear_db, ssim_linear
    - Encoded sRGB domain: rmse_srgb, psnr_srgb_db, ssim_srgb (matches Phase 5.3)
    - Contrast & artifacts: Michelson retention, RMS contrast, halo_ringing_rms,
      spatial_freq_retention_ratio, edge overshoot/undershoot, saturation %, raw out-of-bounds %
    - Computational resources: runtime_ms, peak_memory_mb
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

from visionfree_research.simulation.constrained_precomp import (
    ConstrainedSolverConfig,
    solve_constrained_precompensation,
)
from visionfree_research.simulation.display_geometry import (
    SCENARIO_DESKTOP_STANDARD,
    STANDARD_DISPLAY_SCENARIOS,
    DisplayGeometry,
)
from visionfree_research.simulation.experiments import (
    CANONICAL_SIMULATION_CASES,
    OpticalCaseConfig,
    compute_optical_case_psf,
)
from visionfree_research.simulation.inverse_operators import (
    ForwardBlurOperator,
    discrete_gradient,
)
from visionfree_research.simulation.inverse_problem import InverseProblemConfig
from visionfree_research.simulation.photometry import linear_to_srgb, srgb_to_linear
from visionfree_research.simulation.psf_kernel import create_image_psf_kernel
from visionfree_research.simulation.richardson_lucy import solve_richardson_lucy
from visionfree_research.simulation.tikhonov import solve_tikhonov_fourier
from visionfree_research.simulation.wiener_precomp import compute_wiener_precompensation


DEFAULT_CONFIG_PATH = Path("research/configs/phase54_benchmark_config.json")

REPRESENTATIVE_TARGETS: List[str] = [
    "text_sans_18pt_regular_bow.png",   # 1. Large black text on white
    "text_sans_10pt_regular_bow.png",   # 2. Small black text on white
    "text_sans_14pt_regular_wob.png",   # 3. White text on black
    "line_crosshatch_w1_s8.png",        # 4. Horizontal and vertical lines
    "line_diagonal_45deg_w2_s8.png",    # 5. Diagonal patterns
    "geom_checkerboard_med_16px.png",   # 6. Checkerboard
    "contrast_bars_michelson_25.png",   # 7. Low-contrast patterns
]


def _resolve_display_geometry(name: str) -> DisplayGeometry:
    """Resolve DisplayGeometry by scenario dict key or scenario_name."""
    if name in STANDARD_DISPLAY_SCENARIOS:
        return STANDARD_DISPLAY_SCENARIOS[name]
    for g in STANDARD_DISPLAY_SCENARIOS.values():
        if g.scenario_name == name:
            return g
    raise KeyError(f"Unknown display scenario: {name}")


def load_benchmark_config(config_path: Union[str, Path] = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    """Load the Phase 5.4 benchmark configuration JSON."""
    p = Path(config_path)
    if not p.exists():
        raise FileNotFoundError(f"Benchmark config not found: {p}")
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def _compute_sha256(filepath: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_all_manifest_targets(
    manifest_path: Union[str, Path] = "research/data/benchmarks/dataset_manifest.json",
) -> Tuple[List[str], Dict[str, str]]:
    """Load all benchmark target filenames and expected SHA-256 hashes from manifest."""
    mpath = Path(manifest_path)
    if not mpath.exists():
        raise FileNotFoundError(f"Dataset manifest not found: {mpath}")
    with open(mpath, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    images = manifest["images"]
    filenames = sorted([item["filename"] for item in images])
    hashes = {item["filename"]: item["sha256"] for item in images}
    return filenames, hashes


def compute_comprehensive_metrics(
    reference: np.ndarray,
    reconstruction: np.ndarray,
    stimulus: Optional[np.ndarray] = None,
    stimulus_raw: Optional[np.ndarray] = None,
    noise_amp_factor: Optional[float] = None,
) -> Dict[str, float]:
    """
    Compute full optical and digital image quality metrics with explicit metric domains.

    Args:
        reference: Ground truth linear target T in [0, 1].
        reconstruction: Forward-blurred retinal image H(U) in [0, 1].
        stimulus: Clamped emitted display stimulus U in [0, 1].
        stimulus_raw: Optional unconstrained stimulus before display clipping.
        noise_amp_factor: Optional scalar noise-amplification metric.

    Returns:
        Dictionary of quantitative metrics separating linear-light and sRGB domains.
    """
    ref = np.asarray(reference, dtype=np.float64)
    rec = np.clip(np.asarray(reconstruction, dtype=np.float64), 0.0, 1.0)

    # 1. Linear-light domain metrics
    diff_lin = rec - ref
    rmse_lin = float(np.sqrt(np.mean(diff_lin ** 2)))
    psnr_lin = float(20.0 * np.log10(1.0 / rmse_lin)) if rmse_lin > 1e-12 else 99.0
    ssim_lin = float(structural_similarity(ref, rec, data_range=1.0))

    # 2. Encoded sRGB domain metrics (matches Phase 5.3 forward_model.py)
    ref_srgb = linear_to_srgb(np.clip(ref, 0.0, 1.0))
    rec_srgb = linear_to_srgb(rec)
    rmse_srgb = float(np.sqrt(np.mean((rec_srgb - ref_srgb) ** 2)))
    psnr_srgb = float(20.0 * np.log10(1.0 / rmse_srgb)) if rmse_srgb > 1e-12 else 99.0
    ssim_srgb = float(structural_similarity(ref_srgb, rec_srgb, data_range=1.0))

    # 3. Linear Michelson contrast and RMS contrast
    def michelson(img: np.ndarray) -> float:
        i_max = float(np.max(img))
        i_min = float(np.min(img))
        denom = i_max + i_min
        return (i_max - i_min) / denom if denom > 1e-9 else 0.0

    m_in = michelson(ref)
    m_out = michelson(rec)
    m_ret = float((m_out / m_in) * 100.0) if m_in > 1e-9 else 100.0
    rms_out = float(np.std(rec))

    # 4. Artifact & spatial-frequency response metrics
    overshoot = float(np.max(np.maximum(diff_lin, 0.0)))
    undershoot = float(np.max(np.maximum(-diff_lin, 0.0)))

    gx_t, gy_t = discrete_gradient(ref)
    grad_mag_t = np.sqrt(gx_t ** 2 + gy_t ** 2)
    flat_mask = grad_mag_t < 1e-3
    if np.any(flat_mask):
        halo_ringing_rms = float(np.sqrt(np.mean((diff_lin[flat_mask]) ** 2)))
    else:
        halo_ringing_rms = rmse_lin

    gx_r, gy_r = discrete_gradient(rec)
    grad_energy_t = float(np.sqrt(np.sum(gx_t ** 2 + gy_t ** 2)))
    grad_energy_r = float(np.sqrt(np.sum(gx_r ** 2 + gy_r ** 2)))
    spatial_freq_retention_ratio = (
        float(grad_energy_r / grad_energy_t) if grad_energy_t > 1e-12 else 1.0
    )

    # 5. Boundary saturation and out-of-bounds statistics
    tol_bound = 1e-4
    tol_oob = 1e-12
    if stimulus is not None:
        stim = np.asarray(stimulus, dtype=np.float64)
        sat_low = float(np.mean(stim <= tol_bound) * 100.0)
        sat_high = float(np.mean(stim >= 1.0 - tol_bound) * 100.0)
        dynamic_range = float(np.max(stim) - np.min(stim))
    else:
        sat_low = 0.0
        sat_high = 0.0
        dynamic_range = float(np.max(ref) - np.min(ref))

    if stimulus_raw is not None:
        raw_arr = np.asarray(stimulus_raw, dtype=np.float64)
        s_min_raw = float(np.min(raw_arr))
        s_max_raw = float(np.max(raw_arr))
        oob_pct = float(np.mean((raw_arr < -tol_oob) | (raw_arr > 1.0 + tol_oob)) * 100.0)
    elif stimulus is not None:
        s_min_raw = float(np.min(stimulus))
        s_max_raw = float(np.max(stimulus))
        oob_pct = 0.0
    else:
        s_min_raw = float(np.min(ref))
        s_max_raw = float(np.max(ref))
        oob_pct = 0.0

    return {
        "rmse_linear": rmse_lin,
        "psnr_linear_db": psnr_lin,
        "ssim_linear": ssim_lin,
        "rmse_srgb": rmse_srgb,
        "psnr_srgb_db": psnr_srgb,
        "ssim_srgb": ssim_srgb,
        "michelson_contrast_retention_pct": m_ret,
        "rms_contrast": rms_out,
        "edge_overshoot_linear": overshoot,
        "edge_undershoot_linear": undershoot,
        "halo_ringing_rms": halo_ringing_rms,
        "spatial_freq_retention_ratio": spatial_freq_retention_ratio,
        "noise_amplification_factor": float(noise_amp_factor) if noise_amp_factor is not None else 1.0,
        "lower_bound_saturation_pct": sat_low,
        "upper_bound_saturation_pct": sat_high,
        "out_of_bounds_raw_pct": oob_pct,
        "stimulus_min_raw": s_min_raw,
        "stimulus_max_raw": s_max_raw,
        "dynamic_range": dynamic_range,
    }


def run_regularization_sensitivity_study(
    targets_dir: Union[str, Path] = "research/data/benchmarks/targets",
    output_dir: Union[str, Path] = "research/results/phase54",
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Execute a reproducible regularization parameter sweep across both unconstrained
    Tikhonov Gradient deconvolution and display-constrained MFISTA optimization.
    """
    cfg = config if config is not None else load_benchmark_config()
    sweep_cfg = cfg["regularization_sweep"]
    src_dir = Path(targets_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    case_lookup = {c.case_id: c for c in CANONICAL_SIMULATION_CASES}
    case_cfg = case_lookup[sweep_cfg["optical_case"]]
    geom = _resolve_display_geometry(cfg["display_scenario"])
    quad_m = int(cfg["psf_subpixel_quadrature"])
    b_mode = cfg["boundary_mode"]

    psf = compute_optical_case_psf(case_cfg)
    kernel_res = create_image_psf_kernel(psf, geom, subpixel_quadrature_samples=quad_m)
    K = kernel_res.kernel
    op = ForwardBlurOperator(K, boundary_mode=b_mode)

    lambdas = [float(x) for x in sweep_cfg["lambdas"]]
    sweep_records: List[Dict[str, Any]] = []

    for fname in sweep_cfg["target_filenames"]:
        img_srgb = np.asarray(Image.open(src_dir / fname).convert("L"), dtype=np.float64) / 255.0
        t_lin = srgb_to_linear(img_srgb)
        uncomp_metrics = compute_comprehensive_metrics(t_lin, op.forward(t_lin), t_lin)

        for lam in lambdas:
            tik_res = solve_tikhonov_fourier(
                t_lin, K, lambda_reg=lam, reg_type="gradient", boundary_mode=b_mode, clamp_output=True
            )
            tik_metrics = compute_comprehensive_metrics(
                t_lin, tik_res.retinal_reconstruction, tik_res.stimulus_clipped, tik_res.stimulus_unconstrained
            )

            p_cfg = InverseProblemConfig(lambda_smooth=lam, lambda_deviation=lam, boundary_mode=b_mode)
            s_cfg = ConstrainedSolverConfig(method="fista", max_iter=150, tol_step=1e-5, tol_obj=1e-6)
            con_res = solve_constrained_precompensation(t_lin, K, problem_config=p_cfg, solver_config=s_cfg)
            con_metrics = compute_comprehensive_metrics(
                t_lin, con_res.retinal_reconstruction, con_res.stimulus, con_res.stimulus
            )

            sweep_records.append({
                "target_filename": fname,
                "optical_case": case_cfg.case_id,
                "lambda": lam,
                "uncompensated_psnr_linear_db": uncomp_metrics["psnr_linear_db"],
                "uncompensated_psnr_srgb_db": uncomp_metrics["psnr_srgb_db"],
                "uncompensated_ssim_srgb": uncomp_metrics["ssim_srgb"],
                "tikhonov_psnr_linear_db": tik_metrics["psnr_linear_db"],
                "tikhonov_psnr_srgb_db": tik_metrics["psnr_srgb_db"],
                "tikhonov_ssim_srgb": tik_metrics["ssim_srgb"],
                "tikhonov_out_of_bounds_pct": tik_metrics["out_of_bounds_raw_pct"],
                "tikhonov_min_raw": tik_metrics["stimulus_min_raw"],
                "tikhonov_max_raw": tik_metrics["stimulus_max_raw"],
                "constrained_psnr_linear_db": con_metrics["psnr_linear_db"],
                "constrained_psnr_srgb_db": con_metrics["psnr_srgb_db"],
                "constrained_ssim_srgb": con_metrics["ssim_srgb"],
                "constrained_iterations": con_res.iterations_run,
                "constrained_status": con_res.convergence_status,
                "constrained_grad_mapping_norm": con_res.gradient_mapping_norm,
            })

    json_path = out_dir / "phase54_regularization_sweep.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"records": sweep_records}, f, indent=2)

    csv_path = out_dir / "phase54_regularization_sweep.csv"
    if sweep_records:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(sweep_records[0].keys()))
            writer.writeheader()
            writer.writerows(sweep_records)

    return {"records": sweep_records, "json_path": str(json_path), "csv_path": str(csv_path)}


def _classify_trial(
    m_uncomp: Dict[str, float],
    m_con: Dict[str, float],
    criteria: Dict[str, Any],
) -> Tuple[bool, str]:
    """Evaluate operational computational criteria cleanly against uncompensated blur."""
    rmse_improved = m_con["rmse_linear"] < m_uncomp["rmse_linear"] - 1e-6
    psnr_srgb_gain = m_con["psnr_srgb_db"] - m_uncomp["psnr_srgb_db"]
    halo_increase = m_con["halo_ringing_rms"] - m_uncomp["halo_ringing_rms"]

    if (
        rmse_improved
        and psnr_srgb_gain >= float(criteria["min_psnr_srgb_gain_db"])
        and halo_increase <= float(criteria["max_halo_ringing_rms_increase"])
    ):
        return True, "improved"
    if abs(psnr_srgb_gain) < 1e-3 and abs(m_con["rmse_linear"] - m_uncomp["rmse_linear"]) < 1e-5:
        return False, "invariant_bound_saturated_or_identity"
    return False, "ineffective_or_subthreshold_gain"


def run_precompensation_experiments(
    targets_dir: Union[str, Path] = "research/data/benchmarks/targets",
    output_dir: Union[str, Path] = "research/results/phase54",
    selected_targets: Optional[List[str]] = None,
    optical_cases: Optional[List[OpticalCaseConfig]] = None,
    display_geometry: Optional[DisplayGeometry] = None,
    config_path: Union[str, Path] = DEFAULT_CONFIG_PATH,
    save_csv: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Run the complete comparative inverse pre-compensation benchmark across targets & cases.

    By default (`selected_targets=None`), runs across all 42 synthetic benchmark targets
    verified against `dataset_manifest.json` using deterministic seed 42.
    """
    t_start = time.perf_counter()
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()

    cfg = load_benchmark_config(config_path) if Path(config_path).exists() else None
    src_dir = Path(targets_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "simulations").mkdir(parents=True, exist_ok=True)

    manifest_targets, expected_hashes = load_all_manifest_targets()
    if selected_targets is None:
        targets_to_run = manifest_targets
    else:
        targets_to_run = list(selected_targets)

    geom = (
        display_geometry
        if display_geometry is not None
        else (_resolve_display_geometry(cfg["display_scenario"]) if cfg else SCENARIO_DESKTOP_STANDARD)
    )

    if optical_cases is None:
        case_lookup = {c.case_id: c for c in CANONICAL_SIMULATION_CASES}
        if cfg:
            cases_to_run = [case_lookup[cid] for cid in cfg["optical_cases"]]
        else:
            cases_to_run = [CANONICAL_SIMULATION_CASES[i] for i in (0, 1, 2, 3, 4, 6)]
    else:
        cases_to_run = list(optical_cases)

    # Extract benchmark hyperparameters
    m_cfg = cfg["methods"] if cfg else {}
    wiener_snr = float(m_cfg.get("wiener", {}).get("snr_param", 1e-3))
    tik_lam = float(m_cfg.get("tikhonov_gradient", {}).get("lambda_reg", 1e-3))
    con_cfg = m_cfg.get("constrained_fista", {})
    c_lam_s = float(con_cfg.get("lambda_smooth", 1e-4))
    c_lam_d = float(con_cfg.get("lambda_deviation", 1e-4))
    c_max_iter = int(con_cfg.get("max_iter", 150))
    c_tol_step = float(con_cfg.get("tol_step", 1e-5))
    c_tol_obj = float(con_cfg.get("tol_obj", 1e-6))
    rl_iters = int(m_cfg.get("richardson_lucy", {}).get("num_iterations", 30))
    quad_m = int(cfg["psf_subpixel_quadrature"]) if cfg else 7
    b_mode = cfg["boundary_mode"] if cfg else "symmetric"
    seed = int(cfg["random_seed"]) if cfg else 42
    criteria = (
        cfg["operational_acceptance_criteria"]
        if cfg
        else {
            "min_psnr_srgb_gain_db": 0.1,
            "require_rmse_linear_reduction": True,
            "max_halo_ringing_rms_increase": 0.02,
        }
    )

    # Cache loaded images so 42 PNGs are read/verified once instead of 6x
    target_cache: Dict[str, Tuple[str, np.ndarray]] = {}
    for target_filename in targets_to_run:
        target_path = src_dir / target_filename
        if not target_path.exists():
            raise FileNotFoundError(f"Benchmark target not found: {target_path}")
        sha = _compute_sha256(target_path)
        if target_filename in expected_hashes and sha != expected_hashes[target_filename]:
            raise RuntimeError(f"Benchmark SHA-256 mismatch on source target {target_filename}")
        img_np = np.asarray(Image.open(target_path).convert("L"), dtype=np.float64) / 255.0
        target_cache[target_filename] = (sha, srgb_to_linear(img_np))

    # Fixed-seed low-amplitude noise probe for empirical perturbation sensitivity check
    rng = np.random.default_rng(seed)
    noise_probe = rng.normal(0.0, 0.005, size=next(iter(target_cache.values()))[1].shape)
    noise_probe_norm = float(np.linalg.norm(noise_probe))

    results_list: List[Dict[str, Any]] = []
    csv_rows: List[Dict[str, Any]] = []

    if verbose:
        print(f"=== VISIONFREE Phase 5.4 Reproducible Benchmark ({len(targets_to_run)} targets x {len(cases_to_run)} cases) ===")

    for case_cfg in cases_to_run:
        if verbose:
            print(f"\n--- {case_cfg.case_id}: {case_cfg.description} ---")
        psf = compute_optical_case_psf(case_cfg)
        kernel_res = create_image_psf_kernel(psf, geom, subpixel_quadrature_samples=quad_m)
        K = kernel_res.kernel
        op = ForwardBlurOperator(K, boundary_mode=b_mode)

        for target_filename in targets_to_run:
            target_sha256, target_linear = target_cache[target_filename]

            # Baseline: Uncompensated forward blur H(T)
            retinal_uncomp = op.forward(target_linear)
            metrics_uncomp = compute_comprehensive_metrics(
                target_linear, retinal_uncomp, target_linear, target_linear, noise_amp_factor=1.0
            )

            # Method A: Wiener Pre-Compensation
            wiener_res = compute_wiener_precompensation(
                target=target_linear, kernel=K, snr_param=wiener_snr, boundary_mode=b_mode, clamp_output=True
            )
            metrics_wiener = compute_comprehensive_metrics(
                target_linear,
                wiener_res.retinal_reconstruction,
                wiener_res.stimulus_clipped,
                wiener_res.stimulus_unconstrained,
                noise_amp_factor=wiener_res.noise_amplification_rms,
            )

            # Method B: Tikhonov Regularization (Gradient prior, Fourier)
            tik_res = solve_tikhonov_fourier(
                target=target_linear, kernel=K, lambda_reg=tik_lam, reg_type="gradient",
                boundary_mode=b_mode, clamp_output=True
            )
            tik_noisy = solve_tikhonov_fourier(
                target=np.clip(target_linear + noise_probe, 0.0, 1.0),
                kernel=K, lambda_reg=tik_lam, reg_type="gradient", boundary_mode=b_mode, clamp_output=True,
            )
            tik_amp = float(np.linalg.norm(tik_noisy.stimulus_clipped - tik_res.stimulus_clipped) / noise_probe_norm)
            metrics_tik = compute_comprehensive_metrics(
                target_linear,
                tik_res.retinal_reconstruction,
                tik_res.stimulus_clipped,
                tik_res.stimulus_unconstrained,
                noise_amp_factor=tik_amp,
            )

            # Method C: Display-Constrained Optimization (MFISTA)
            p_cfg = InverseProblemConfig(lambda_smooth=c_lam_s, lambda_deviation=c_lam_d, boundary_mode=b_mode)
            s_cfg = ConstrainedSolverConfig(
                method="fista", max_iter=c_max_iter, tol_step=c_tol_step, tol_obj=c_tol_obj
            )
            con_res = solve_constrained_precompensation(
                target=target_linear, kernel=K, problem_config=p_cfg, solver_config=s_cfg
            )
            # Empirical noise perturbation check on seed 42 probe
            con_noisy = solve_constrained_precompensation(
                target=np.clip(target_linear + noise_probe, 0.0, 1.0),
                kernel=K, problem_config=p_cfg,
                solver_config=ConstrainedSolverConfig(
                    method="fista", max_iter=min(c_max_iter, max(con_res.iterations_run, 5)),
                    tol_step=c_tol_step, tol_obj=c_tol_obj, record_history=False
                ),
            )
            con_amp = float(np.linalg.norm(con_noisy.stimulus - con_res.stimulus) / noise_probe_norm)
            metrics_con = compute_comprehensive_metrics(
                target_linear, con_res.retinal_reconstruction, con_res.stimulus, con_res.stimulus,
                noise_amp_factor=con_amp,
            )

            # Method D: Richardson-Lucy Comparison (Poisson reference)
            rl_res = solve_richardson_lucy(
                target=target_linear, kernel=K, num_iterations=rl_iters, boundary_mode=b_mode, clamp_output=True
            )
            metrics_rl = compute_comprehensive_metrics(
                target_linear, rl_res.retinal_reconstruction, rl_res.stimulus_clipped, rl_res.stimulus_unconstrained
            )

            passes, classification = _classify_trial(metrics_uncomp, metrics_con, criteria)

            record = {
                "optical_case": case_cfg.case_id,
                "target_filename": target_filename,
                "target_sha256": target_sha256,
                "display_scenario": geom.scenario_name,
                "boundary_mode": b_mode,
                "kernel_radius_px": kernel_res.kernel_radius_pixels,
                "metrics_uncompensated": metrics_uncomp,
                "metrics_wiener": metrics_wiener,
                "metrics_tikhonov": metrics_tik,
                "metrics_constrained": metrics_con,
                "metrics_richardson_lucy": metrics_rl,
                "constrained_solver_iterations": con_res.iterations_run,
                "constrained_solver_status": con_res.convergence_status,
                "constrained_gradient_mapping_norm": con_res.gradient_mapping_norm,
                "constrained_step_size": con_res.step_size,
                "constrained_lipschitz_constant": con_res.lipschitz_constant,
                "constrained_runtime_ms": con_res.runtime_ms,
                "constrained_peak_memory_mb": con_res.peak_memory_mb,
                "passes_computational_criteria": passes,
                "classification": classification,
            }
            results_list.append(record)

            csv_rows.append({
                "optical_case": case_cfg.case_id,
                "target_filename": target_filename,
                "kernel_radius_px": kernel_res.kernel_radius_pixels,
                "uncomp_rmse_lin": round(metrics_uncomp["rmse_linear"], 6),
                "uncomp_psnr_lin_db": round(metrics_uncomp["psnr_linear_db"], 3),
                "uncomp_psnr_srgb_db": round(metrics_uncomp["psnr_srgb_db"], 3),
                "uncomp_ssim_srgb": round(metrics_uncomp["ssim_srgb"], 5),
                "wiener_psnr_srgb_db": round(metrics_wiener["psnr_srgb_db"], 3),
                "wiener_oob_pct": round(metrics_wiener["out_of_bounds_raw_pct"], 2),
                "tikhonov_psnr_srgb_db": round(metrics_tik["psnr_srgb_db"], 3),
                "tikhonov_oob_pct": round(metrics_tik["out_of_bounds_raw_pct"], 2),
                "rl_psnr_srgb_db": round(metrics_rl["psnr_srgb_db"], 3),
                "rl_oob_pct": round(metrics_rl["out_of_bounds_raw_pct"], 2),
                "con_rmse_lin": round(metrics_con["rmse_linear"], 6),
                "con_psnr_lin_db": round(metrics_con["psnr_linear_db"], 3),
                "con_psnr_srgb_db": round(metrics_con["psnr_srgb_db"], 3),
                "con_ssim_srgb": round(metrics_con["ssim_srgb"], 5),
                "delta_psnr_srgb_db": round(metrics_con["psnr_srgb_db"] - metrics_uncomp["psnr_srgb_db"], 3),
                "con_sat_low_pct": round(metrics_con["lower_bound_saturation_pct"], 2),
                "con_sat_high_pct": round(metrics_con["upper_bound_saturation_pct"], 2),
                "con_halo_ringing_rms": round(metrics_con["halo_ringing_rms"], 6),
                "con_freq_retention": round(metrics_con["spatial_freq_retention_ratio"], 4),
                "con_noise_amp": round(metrics_con["noise_amplification_factor"], 4),
                "con_iters": con_res.iterations_run,
                "con_status": con_res.convergence_status,
                "con_runtime_ms": round(con_res.runtime_ms, 2),
                "passes_criteria": passes,
                "classification": classification,
            })

            if verbose and target_filename in REPRESENTATIVE_TARGETS:
                print(
                    f"  [{target_filename}] PSNR_sRGB: Uncomp={metrics_uncomp['psnr_srgb_db']:.2f} | "
                    f"W={metrics_wiener['psnr_srgb_db']:.2f} | T={metrics_tik['psnr_srgb_db']:.2f} | "
                    f"Con={metrics_con['psnr_srgb_db']:.2f} ({con_res.convergence_status}, {con_res.iterations_run}it, {con_res.runtime_ms:.0f}ms)"
                )

    t_total = time.perf_counter() - t_start
    _, peak_bytes_all = tracemalloc.get_traced_memory()
    if not was_tracing:
        tracemalloc.stop()

    improved_count = sum(1 for r in results_list if r["passes_computational_criteria"])
    manifest = {
        "experiment_name": "VISIONFREE Phase 5.4 Complete Inverse Optical Pre-Compensation Benchmark",
        "generated_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "random_seed": seed,
        "display_scenario": geom.scenario_name,
        "boundary_mode": b_mode,
        "psf_subpixel_quadrature": quad_m,
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
        },
        "total_targets": len(targets_to_run),
        "total_optical_cases": len(cases_to_run),
        "total_experiments_count": len(results_list),
        "improved_trials_count": improved_count,
        "total_execution_time_seconds": round(t_total, 2),
        "overall_peak_memory_mb": round(peak_bytes_all / (1024.0 * 1024.0), 2),
        "results": results_list,
    }

    # Save JSON manifests and CSV table
    for fname in ("phase54_benchmark_manifest.json", "phase54_manifest.json"):
        with open(out_dir / fname, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

    if save_csv and csv_rows:
        csv_path = out_dir / "phase54_benchmark_results.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    if verbose:
        print(
            f"\nCompleted {len(results_list)} benchmark trials in {t_total:.2f}s "
            f"(peak mem: {manifest['overall_peak_memory_mb']} MB). "
            f"Improved (operational criteria): {improved_count}/{len(results_list)}."
        )
    return manifest


if __name__ == "__main__":
    run_precompensation_experiments()
    run_regularization_sensitivity_study()
