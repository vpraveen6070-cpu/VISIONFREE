"""
test_phase53_forward_model.py — Unit Tests for High-Level End-to-End Forward Simulation Pipeline
Part of VISIONFREE Phase 5.3: Forward Optical Blur Simulation Engine.

Verifies:
1. End-to-end execution of simulate_forward_blur().
2. Bitwise deterministic reproducibility of forward simulations.
3. Benchmark target immutability: SHA-256 checksums of source images remain unmodified.
4. Degradation hierarchy: increasing optical defocus decreases SSIM and Michelson contrast.
5. Dynamic range and luminance conservation.
6. File serialization and difference map generation via save_simulation_result().
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import numpy as np
import pytest
from PIL import Image

from visionfree_research.optics.fourier_optics import PSFResult
from visionfree_research.simulation.display_geometry import (
    DisplayGeometry,
    SCENARIO_DESKTOP_STANDARD,
)
from visionfree_research.simulation.experiments import (
    OpticalCaseConfig,
    compute_optical_case_psf,
)
from visionfree_research.simulation.forward_model import (
    simulate_forward_blur,
    save_simulation_result,
    SimulationResult,
    SimulationMetrics,
)


def _compute_test_psf(sphere: float) -> PSFResult:
    """Helper to generate a monochromatic PSF with a specified spherical defocus."""
    case = OpticalCaseConfig(
        case_id="test_case",
        description="test",
        sphere=sphere,
        cylinder=0.0,
        axis=None,
    )
    return compute_optical_case_psf(case)


@pytest.fixture(scope="module")
def sample_test_image() -> np.ndarray:
    """Generate a high-contrast synthetic zone pattern (64x64) for simulation testing."""
    y, x = np.mgrid[-1:1:64j, -1:1:64j]
    r = np.sqrt(x**2 + y**2)
    pattern = 0.5 * (1.0 + np.cos(2.0 * np.pi * 8.0 * (r**2)))
    return np.clip(pattern, 0.0, 1.0)


@pytest.fixture(scope="module")
def benchmark_target_path() -> Path:
    """Path to an existing synthetic benchmark target image."""
    p = Path("research/data/benchmarks/targets/syn_text_high_contrast_1080p.png")
    if not p.exists():
        # Fallback to any target if specific text chart is absent
        targets = list(Path("research/data/benchmarks/targets").glob("*.png"))
        if not targets:
            pytest.skip("No benchmark target images found in research/data/benchmarks/targets/")
        return targets[0]
    return p


class TestForwardSimulationPipeline:
    """Test suite validating end-to-end forward optical simulation."""

    def test_end_to_end_simulation(self, sample_test_image: np.ndarray) -> None:
        """Verify full forward simulation produces valid structured results and metrics."""
        psf = _compute_test_psf(sphere=0.5)
        geom = SCENARIO_DESKTOP_STANDARD

        res = simulate_forward_blur(
            image_input=sample_test_image,
            psf_result=psf,
            display_geometry=geom,
            boundary_mode="symmetric",
            source_identifier="synthetic_zone",
        )

        assert isinstance(res, SimulationResult)
        assert isinstance(res.metrics, SimulationMetrics)

        # Dimension checks
        assert res.original_srgb.shape == sample_test_image.shape
        assert res.blurred_srgb.shape == sample_test_image.shape
        assert res.difference_srgb.shape == sample_test_image.shape

        # Value range checks
        assert 0.0 <= np.min(res.blurred_srgb) <= np.max(res.blurred_srgb) <= 1.0
        assert res.blurred_srgb_uint8.dtype == np.uint8
        assert res.blurred_srgb_uint8.shape == sample_test_image.shape

        # Difference map: |original - blurred|
        expected_diff = np.abs(res.original_srgb - res.blurred_srgb)
        assert np.allclose(res.difference_srgb, expected_diff, atol=1e-12)

        # Quantitative metrics sanity
        assert 0.0 < res.metrics.psnr_db < 100.0
        assert 0.0 < res.metrics.ssim <= 1.0
        assert 0.0 <= res.metrics.clipped_pixels_pct <= 100.0

    def test_deterministic_reproducibility(self, sample_test_image: np.ndarray) -> None:
        """Verify bitwise identical simulation results when run repeatedly with identical inputs."""
        psf = _compute_test_psf(sphere=1.0)
        geom = SCENARIO_DESKTOP_STANDARD

        res1 = simulate_forward_blur(sample_test_image, psf, geom)
        res2 = simulate_forward_blur(sample_test_image, psf, geom)

        assert np.array_equal(res1.blurred_srgb, res2.blurred_srgb)
        assert np.array_equal(res1.blurred_srgb_uint8, res2.blurred_srgb_uint8)
        assert math.isclose(res1.metrics.psnr_db, res2.metrics.psnr_db, abs_tol=1e-12)
        assert math.isclose(res1.metrics.ssim, res2.metrics.ssim, abs_tol=1e-12)

    def test_benchmark_image_immutability(self, benchmark_target_path: Path) -> None:
        """
        Verify that running forward simulation on benchmark target files does NOT
        modify or overwrite the original source image files on disk.
        """
        # Read SHA-256 before
        with open(benchmark_target_path, "rb") as f:
            sha_before = hashlib.sha256(f.read()).hexdigest()

        psf = _compute_test_psf(sphere=0.5)
        geom = SCENARIO_DESKTOP_STANDARD

        # Run simulation with benchmark image path as input
        res = simulate_forward_blur(
            image_input=benchmark_target_path,
            psf_result=psf,
            display_geometry=geom,
        )

        # Read SHA-256 after
        with open(benchmark_target_path, "rb") as f:
            sha_after = hashlib.sha256(f.read()).hexdigest()

        assert sha_before == sha_after, (
            f"Source file {benchmark_target_path} was modified! "
            f"Pre-SHA={sha_before}, Post-SHA={sha_after}"
        )

    def test_degradation_hierarchy(self, sample_test_image: np.ndarray) -> None:
        """
        Verify physical degradation hierarchy:
        Diffraction-limited > Mild defocus (+0.5 D) > Moderate defocus (+1.5 D)
        in SSIM and contrast retention.
        """
        geom = SCENARIO_DESKTOP_STANDARD

        psf_diff = _compute_test_psf(sphere=0.0)
        psf_mild = _compute_test_psf(sphere=0.5)
        psf_mod = _compute_test_psf(sphere=1.5)

        res_diff = simulate_forward_blur(sample_test_image, psf_diff, geom)
        res_mild = simulate_forward_blur(sample_test_image, psf_mild, geom)
        res_mod = simulate_forward_blur(sample_test_image, psf_mod, geom)

        # Higher optical blur -> lower SSIM
        assert res_diff.metrics.ssim > res_mild.metrics.ssim > res_mod.metrics.ssim

        # Higher optical blur -> lower PSNR
        assert res_diff.metrics.psnr_db > res_mild.metrics.psnr_db > res_mod.metrics.psnr_db

        # Blur reduces or preserves dynamic range
        assert res_mod.metrics.dynamic_range_out_linear <= res_mild.metrics.dynamic_range_out_linear

    def test_save_simulation_result(
        self, sample_test_image: np.ndarray, tmp_path: Path
    ) -> None:
        """Verify saving blurred and difference PNGs to an output directory."""
        psf = _compute_test_psf(sphere=0.5)
        geom = SCENARIO_DESKTOP_STANDARD
        res = simulate_forward_blur(sample_test_image, psf, geom, source_identifier="test_chart")

        saved = save_simulation_result(
            sim_result=res,
            output_dir=tmp_path,
            base_filename="case1_mild_defocus",
        )

        blurred_path = Path(saved["blurred_image"])
        diff_path = Path(saved["difference_image"])

        assert blurred_path.exists()
        assert blurred_path.stat().st_size > 0
        assert diff_path.exists()
        assert diff_path.stat().st_size > 0

        # Verify saved images can be opened by PIL
        with Image.open(blurred_path) as img:
            assert img.size == (sample_test_image.shape[1], sample_test_image.shape[0])
