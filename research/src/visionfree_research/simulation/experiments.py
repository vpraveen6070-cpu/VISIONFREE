"""
experiments.py — Controlled Simulation Experiments on Synthetic Benchmark Dataset
Part of VISIONFREE Phase 5.3: Forward Optical Blur Simulation Engine.

Executes reproducible forward optical degradation experiments across the original
42 benchmark target images using synthetic optical prescriptions and display geometries.

Controlled Optical Test Cases:
------------------------------
1. Case 0 (Diffraction-Limited): Clear circular pupil, 0.00 D (Abbe/Rayleigh reference).
2. Case 1 (Mild Defocus): +0.50 DS (early visual blur).
3. Case 2 (Moderate Defocus): +1.50 DS (significant foveal attenuation).
4. Case 3 (Strong Defocus): +3.00 DS (severe focal spread, spurious resolution).
5. Case 4 (With-the-Rule Astigmatism): +0.00 DS / -2.00 DC x 0 deg (vertical blur).
6. Case 5 (Against-the-Rule Astigmatism): +0.00 DS / -2.00 DC x 90 deg (horizontal blur).
7. Case 6 (Oblique Astigmatism): +0.00 DS / -2.00 DC x 45 deg (diagonal blur).
8. Case 7 (Mixed Astigmatism): +1.50 DS / -3.00 DC x 75 deg (canonical test refraction).

Required Controls (A-H):
-------------------------
A. Original baseline images (unblurred).
B. Diffraction-limited blur.
C. Pure spherical defocus blur.
D. Pure astigmatic blur.
E. Mixed sphero-cylindrical blur.
F. Constant uniform image invariance.
G. Point impulse delta response.
H. Direct vs. FFT numerical equivalence comparison.

Security & Governance Invariant:
--------------------------------
- All source images in `research/data/benchmarks/targets/` are treated as READ-ONLY and IMMUTABLE.
- Output blurred images and manifests are saved exclusively under `research/results/phase53/`.
- No personal prescription data or Chrome extension storage is accessed.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from visionfree_research.optics.fourier_optics import (
    DEFAULT_FOCAL_LENGTH_EYE,
    DEFAULT_WAVELENGTH_PHOTOPIC,
    compute_psf,
)
from visionfree_research.optics.power_vectors import (
    PowerVector,
    prescription_to_power_vector,
)
from visionfree_research.optics.pupil import compute_wavefront_phase
from visionfree_research.optics.sampling import create_fft_pupil_grid, select_fft_grid_size
from visionfree_research.optics.wavefront import quadratic_wavefront
from visionfree_research.simulation.convolution import (
    compare_direct_vs_fft,
    convolve_linear_image,
    verify_constant_invariance,
)
from visionfree_research.simulation.display_geometry import (
    DisplayGeometry,
    SCENARIO_DESKTOP_STANDARD,
    SCENARIO_LAPTOP_HIGHDPI,
    SCENARIO_MOBILE_SMARTPHONE,
    STANDARD_DISPLAY_SCENARIOS,
)
from visionfree_research.simulation.forward_model import SimulationResult, save_simulation_result, simulate_forward_blur
from visionfree_research.simulation.psf_kernel import create_image_psf_kernel


@dataclass(frozen=True)
class OpticalCaseConfig:
    """Synthetic optical parameters for a controlled forward blur experiment."""

    case_id: str
    description: str
    sphere: float
    cylinder: float
    axis: Optional[float]
    pupil_radius_m: float = 0.002  # 4 mm diameter
    wavelength_m: float = DEFAULT_WAVELENGTH_PHOTOPIC  # 550 nm
    focal_length_m: float = DEFAULT_FOCAL_LENGTH_EYE  # 17 mm


# 8 Canonical Synthetic Optical Cases
CANONICAL_SIMULATION_CASES: List[OpticalCaseConfig] = [
    OpticalCaseConfig(
        case_id="case0_diffraction_limited",
        description="Diffraction-limited clear circular pupil (0.00 D)",
        sphere=0.0,
        cylinder=0.0,
        axis=None,
    ),
    OpticalCaseConfig(
        case_id="case1_mild_defocus",
        description="Mild spherical defocus (+0.50 DS)",
        sphere=0.50,
        cylinder=0.0,
        axis=None,
    ),
    OpticalCaseConfig(
        case_id="case2_moderate_defocus",
        description="Moderate spherical defocus (+1.50 DS)",
        sphere=1.50,
        cylinder=0.0,
        axis=None,
    ),
    OpticalCaseConfig(
        case_id="case3_strong_defocus",
        description="Strong spherical defocus (+3.00 DS)",
        sphere=3.00,
        cylinder=0.0,
        axis=None,
    ),
    OpticalCaseConfig(
        case_id="case4_wtr_astigmatism",
        description="With-the-rule pure astigmatism (0.00 / -2.00 x 0 deg)",
        sphere=0.0,
        cylinder=-2.00,
        axis=0.0,
    ),
    OpticalCaseConfig(
        case_id="case5_atr_astigmatism",
        description="Against-the-rule pure astigmatism (0.00 / -2.00 x 90 deg)",
        sphere=0.0,
        cylinder=-2.00,
        axis=90.0,
    ),
    OpticalCaseConfig(
        case_id="case6_oblique_astigmatism",
        description="Oblique pure astigmatism (0.00 / -2.00 x 45 deg)",
        sphere=0.0,
        cylinder=-2.00,
        axis=45.0,
    ),
    OpticalCaseConfig(
        case_id="case7_mixed_astigmatism",
        description="Mixed sphere and astigmatism (+1.50 / -3.00 x 75 deg)",
        sphere=1.50,
        cylinder=-3.00,
        axis=75.0,
    ),
]


def _compute_sha256(filepath: Path) -> str:
    """Compute SHA-256 hash of a file."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_optical_case_psf(
    case_config: OpticalCaseConfig,
    span_factor: float = 2.0,
) -> Any:
    """
    Compute the Phase 5.2 Point Spread Function for an optical test case.

    Reuses existing Phase 5.1 wavefront and Phase 5.2 Fourier optics engines.
    """
    r_p = case_config.pupil_radius_m
    wl = case_config.wavelength_m
    f = case_config.focal_length_m

    # Compute PowerVector and maximum dioptric power
    pv = prescription_to_power_vector(
        sphere=case_config.sphere,
        cylinder=case_config.cylinder,
        axis=case_config.axis,
    )
    d_max = max(0.1, max(abs(p) for p in pv.principal_powers()))

    # Dynamically select unpadded pupil grid resolution
    n_samples = select_fft_grid_size(
        radius=r_p,
        max_dioptric_power=d_max,
        wavelength=wl,
        span_factor=span_factor,
        safety_factor=1.5,
        min_samples=128,
    )

    grid = create_fft_pupil_grid(radius=r_p, samples=n_samples, span_factor=span_factor)

    if math.isclose(case_config.sphere, 0.0, abs_tol=1e-9) and math.isclose(
        case_config.cylinder, 0.0, abs_tol=1e-9
    ):
        # Diffraction-limited: zero wavefront aberration
        p_field = np.where(grid.mask, 1.0 + 0.0j, 0.0 + 0.0j)
    else:
        opd = quadratic_wavefront(pv, grid.x, grid.y)
        phi = compute_wavefront_phase(opd, wavelength=wl)
        p_field = np.where(grid.mask, np.exp(1j * phi), 0.0 + 0.0j)

    # Use 4x zero-padding (L_pad = 4 * L) to provide dense focal-plane sampling
    pad_samples = max(512, n_samples * 2)
    psf_res = compute_psf(
        complex_pupil=p_field,
        pupil_grid=grid,
        wavelength=wl,
        focal_length=f,
        pad_samples=pad_samples,
        normalization="integrated",
    )
    return psf_res


def run_required_control_experiments() -> Dict[str, Any]:
    """
    Execute and return diagnostics for the required control experiments (F, G, H):
    - Control F: Constant uniform image invariance.
    - Control G: Impulse response delta function mapping.
    - Control H: Direct vs. FFT numerical equivalence.
    """
    controls_results: Dict[str, Any] = {}

    # Case 2 (+1.50 DS) PSF for control experiments
    case_mod = CANONICAL_SIMULATION_CASES[2]
    psf_res = compute_optical_case_psf(case_mod)
    geom = SCENARIO_DESKTOP_STANDARD

    kernel_res = create_image_psf_kernel(psf_res, geom, target_retained_energy=0.999)

    # Control F: Constant image invariance
    is_inv, max_err_inv = verify_constant_invariance(kernel_res.kernel, constant_luminance=0.75)
    controls_results["control_F_constant_invariance"] = {
        "passed": bool(is_inv),
        "max_absolute_error": float(max_err_inv),
        "description": "Uniform image I=0.75 convolved with normalized kernel remains 0.75",
    }

    # Control G: Impulse response test
    kh, kw = kernel_res.kernel.shape
    kh2, kw2 = kh // 2, kw // 2
    grid_h, grid_w = 2 * kh + 1, 2 * kw + 1
    cy, cx = grid_h // 2, grid_w // 2
    impulse_grid = np.zeros((grid_h, grid_w), dtype=np.float64)
    impulse_grid[cy, cx] = 1.0
    conv_impulse = convolve_linear_image(
        impulse_grid, kernel_res.kernel, boundary_mode="constant", cval=0.0
    )
    # The output of an impulse centered at (cy, cx) must equal the kernel centered at (cy, cx)
    cropped_out = conv_impulse.convolved_image[cy - kh2 : cy + kh2 + 1, cx - kw2 : cx + kw2 + 1]
    impulse_diff = float(np.max(np.abs(cropped_out - kernel_res.kernel)))
    controls_results["control_G_impulse_response"] = {
        "passed": bool(impulse_diff < 1e-14),
        "max_difference_from_kernel": impulse_diff,
        "description": "Impulse delta function yields exact discrete kernel array",
    }

    # Control H: Direct vs FFT convolution comparison
    test_img = np.random.RandomState(42).rand(64, 64)
    is_equiv, max_diff_fft = compare_direct_vs_fft(test_img, kernel_res.kernel, boundary_mode="symmetric")
    controls_results["control_H_direct_vs_fft_equivalence"] = {
        "passed": bool(is_equiv),
        "max_difference": float(max_diff_fft),
        "description": "Direct convolve2d and FFT fftconvolve agree to machine precision",
    }

    return controls_results


def run_benchmark_experiments(
    targets_dir: Union[str, Path] = "research/data/benchmarks/targets",
    output_dir: Union[str, Path] = "research/results/phase53/simulations",
    selected_targets: Optional[List[str]] = None,
    optical_cases: Optional[List[OpticalCaseConfig]] = None,
    display_scenarios: Optional[Dict[str, DisplayGeometry]] = None,
) -> Dict[str, Any]:
    """
    Run forward blur simulations over the synthetic benchmark dataset.

    Args:
        targets_dir: Path to original benchmark target PNGs.
        output_dir: Directory where blurred PNGs and simulation_manifest.json will be saved.
        selected_targets: Optional list of target filenames (default: run representative subset).
        optical_cases: Optional list of OpticalCaseConfig (default: all 8 canonical cases).
        display_scenarios: Optional dict of DisplayGeometry (default: 3 standard scenarios).

    Returns:
        Dictionary of complete experiment results and manifest metadata.
    """
    src_dir = Path(targets_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not src_dir.is_dir():
        raise FileNotFoundError(f"Benchmark targets directory not found: {src_dir}")

    cases = optical_cases or CANONICAL_SIMULATION_CASES
    scenarios = display_scenarios or STANDARD_DISPLAY_SCENARIOS

    # If targets not specified, select representative targets covering all 5 categories
    if selected_targets is None:
        target_files = [
            "text_sans_10pt_regular_bow.png",
            "text_sans_14pt_regular_bow.png",
            "line_crosshatch_w1_s8.png",
            "geom_radial_siemens_star.png",
            "geom_concentric_circles.png",
            "contrast_bars_michelson_100.png",
            "edge_slanted_iso12233.png",
        ]
    else:
        target_files = selected_targets

    # Precompute PSFs for each optical case
    psf_cache: Dict[str, Any] = {}
    for c in cases:
        psf_cache[c.case_id] = compute_optical_case_psf(c)

    manifest_entries: List[Dict[str, Any]] = []

    for t_name in target_files:
        src_path = src_dir / t_name
        if not src_path.is_file():
            continue

        src_hash = _compute_sha256(src_path)
        img_pil = Image.open(src_path)

        for case_cfg in cases:
            psf_res = psf_cache[case_cfg.case_id]

            for sc_id, geom in scenarios.items():
                sim_res = simulate_forward_blur(
                    image_input=img_pil,
                    psf_result=psf_res,
                    display_geometry=geom,
                    boundary_mode="symmetric",
                    source_identifier=t_name,
                )

                # Save blurred image output (without touching source)
                out_filename = f"{src_path.stem}_{case_cfg.case_id}_{sc_id}_blurred.png"
                out_path = out_dir / out_filename
                Image.fromarray(sim_res.blurred_srgb_uint8).save(out_path)
                out_hash = _compute_sha256(out_path)

                entry = {
                    "source_target": t_name,
                    "source_sha256": src_hash,
                    "output_file": out_filename,
                    "output_sha256": out_hash,
                    "optical_case": {
                        "case_id": case_cfg.case_id,
                        "description": case_cfg.description,
                        "sphere_D": case_cfg.sphere,
                        "cylinder_D": case_cfg.cylinder,
                        "axis_deg": case_cfg.axis,
                        "pupil_radius_mm": case_cfg.pupil_radius_m * 1e3,
                        "wavelength_nm": case_cfg.wavelength_m * 1e9,
                    },
                    "display_scenario": geom.to_dict(),
                    "kernel_diagnostics": sim_res.psf_kernel_result.to_dict(),
                    "convolution_diagnostics": sim_res.convolution_result.to_dict(),
                    "metrics": sim_res.metrics.to_dict(),
                }
                manifest_entries.append(entry)

    # Controls
    controls_data = run_required_control_experiments()

    manifest = {
        "manifest_name": "VISIONFREE-Phase53-Forward-Simulation-Manifest",
        "version": "1.0.0",
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "controls": controls_data,
        "total_simulations": len(manifest_entries),
        "simulations": manifest_entries,
    }

    manifest_path = out_dir / "simulation_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


if __name__ == "__main__":
    print("Executing VISIONFREE Phase 5.3 Benchmark Simulation Harness...")
    manifest = run_benchmark_experiments()
    print(f"Successfully generated {manifest['total_simulations']} forward optical blur simulations.")
    print("Simulation manifest written to research/results/phase53/simulations/simulation_manifest.json")
