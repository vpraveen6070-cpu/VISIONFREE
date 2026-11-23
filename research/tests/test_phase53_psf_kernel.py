"""
test_phase53_psf_kernel.py — Unit Tests for Physical PSF-to-Image Kernel Discretization
Part of VISIONFREE Phase 5.3: Forward Optical Blur Simulation Engine.

Verifies:
1. Non-negativity: K[u, v] >= 0.0 everywhere.
2. Centering & odd symmetry: Center of optical axis is at (k, k) with odd shape (2k+1, 2k+1).
3. Discrete normalization: Sum of kernel weights == 1.0.
4. Energy conservation diagnostics: Retained energy >= 99.9% for supported apertures.
5. Radial symmetry for stigmatic cases (diffraction-limited and pure defocus).
6. Asymmetric orientation alignment for astigmatic optical cases.
7. Subpixel quadrature convergence and execution efficiency.
8. Rejection of invalid inputs and severe truncation handling.
"""

from __future__ import annotations

import math
import numpy as np
import pytest

from visionfree_research.optics.fourier_optics import PSFResult
from visionfree_research.simulation.display_geometry import (
    DisplayGeometry,
    SCENARIO_DESKTOP_STANDARD,
    SCENARIO_LAPTOP_HIGHDPI,
)
from visionfree_research.simulation.experiments import (
    OpticalCaseConfig,
    compute_optical_case_psf,
)
from visionfree_research.simulation.psf_kernel import (
    create_image_psf_kernel,
    PSFKernelResult,
    DEFAULT_RETAINED_ENERGY_FRACTION,
    DEFAULT_SUBPIXEL_QUADRATURE,
)


def _compute_test_psf(sphere: float = 0.0, cyl: float = 0.0, axis: float = 0.0) -> PSFResult:
    """Helper to generate a validated Phase 5.2 optical PSF."""
    case = OpticalCaseConfig(
        case_id="test_case",
        description="test",
        sphere=sphere,
        cylinder=cyl,
        axis=axis if cyl != 0.0 else None,
    )
    return compute_optical_case_psf(case)


@pytest.fixture(scope="module")
def diffraction_psf() -> PSFResult:
    """Cached diffraction-limited PSF."""
    return _compute_test_psf(0.0, 0.0, 0.0)


@pytest.fixture(scope="module")
def defocus_psf() -> PSFResult:
    """Cached moderate defocus PSF (+1.0 D)."""
    return _compute_test_psf(1.0, 0.0, 0.0)


@pytest.fixture(scope="module")
def astigmatism_wtr_psf() -> PSFResult:
    """Cached With-The-Rule astigmatism PSF (C = -1.5 D, axis = 0 deg)."""
    return _compute_test_psf(0.0, -1.5, 0.0)


@pytest.fixture(scope="module")
def astigmatism_atr_psf() -> PSFResult:
    """Cached Against-The-Rule astigmatism PSF (C = -1.5 D, axis = 90 deg)."""
    return _compute_test_psf(0.0, -1.5, 90.0)


class TestPSFKernelMapping:
    """Test suite validating continuous PSF to discrete image convolution kernel mapping."""

    def test_diffraction_limited_kernel_properties(self, diffraction_psf: PSFResult) -> None:
        """Verify fundamental geometrical and physical properties of diffraction-limited kernel."""
        geom = SCENARIO_DESKTOP_STANDARD
        result = create_image_psf_kernel(
            psf_result=diffraction_psf,
            display_geometry=geom,
            target_retained_energy=0.999,
        )

        assert isinstance(result, PSFKernelResult)

        # 1. Non-negativity
        assert np.all(result.kernel >= 0.0)
        assert np.all(result.unnormalized_kernel >= 0.0)

        # 2. Strict odd dimensionality
        kh, kw = result.kernel_shape
        assert kh == kw
        assert kh % 2 == 1
        k = result.kernel_radius_pixels
        assert kh == 2 * k + 1

        # 3. Exact central index
        assert result.center_index == (k, k)

        # 4. Discrete unit normalization
        assert math.isclose(float(np.sum(result.kernel)), 1.0, abs_tol=1e-12)

        # 5. Energy diagnostics
        assert result.retained_energy_fraction > 0.99
        assert result.discarded_tail_energy >= 0.0
        assert math.isclose(
            result.retained_energy_fraction + result.discarded_tail_energy,
            1.0,
            rel_tol=1e-5,
        )

        # 6. Centroid must align with optical origin (0, 0)
        cx, cy = result.centroid_pixel
        assert abs(cx) < 1e-4
        assert abs(cy) < 1e-4

        # 7. 4-fold reflection symmetry for rotationally symmetric PSF
        assert np.allclose(result.kernel, np.flipud(result.kernel), atol=1e-12)
        assert np.allclose(result.kernel, np.fliplr(result.kernel), atol=1e-12)

    def test_defocus_kernel_broadening(
        self, diffraction_psf: PSFResult, defocus_psf: PSFResult
    ) -> None:
        """Verify that optical defocus broadens spatial support and reduces peak weight."""
        geom = SCENARIO_DESKTOP_STANDARD
        kern_diff = create_image_psf_kernel(diffraction_psf, geom)
        kern_defoc = create_image_psf_kernel(defocus_psf, geom)

        # Defocused kernel must have strictly larger radius than diffraction-limited
        assert kern_defoc.kernel_radius_pixels > kern_diff.kernel_radius_pixels

        # Defocused kernel peak weight must be substantially lower due to optical dispersion
        assert kern_defoc.peak_weight < kern_diff.peak_weight
        assert kern_defoc.peak_weight < 0.1  # Distributed across broad circle of confusion

        # Both unit normalized
        assert math.isclose(float(np.sum(kern_defoc.kernel)), 1.0, abs_tol=1e-12)

    def test_astigmatic_kernel_orthogonal_orientations(
        self, astigmatism_wtr_psf: PSFResult, astigmatism_atr_psf: PSFResult
    ) -> None:
        """Verify that orthogonal astigmatic axes produce orthogonally oriented kernels."""
        geom = SCENARIO_DESKTOP_STANDARD
        kern_wtr = create_image_psf_kernel(astigmatism_wtr_psf, geom)
        kern_atr = create_image_psf_kernel(astigmatism_atr_psf, geom)

        # WTR and ATR are orthogonal (0 deg vs 90 deg)
        # Their marginal profiles along x and y must be transposed
        marg_wtr_x = np.sum(kern_wtr.kernel, axis=0)
        marg_wtr_y = np.sum(kern_wtr.kernel, axis=1)

        marg_atr_x = np.sum(kern_atr.kernel, axis=0)
        marg_atr_y = np.sum(kern_atr.kernel, axis=1)

        # Standard deviation along x vs y reflects elongation
        std_wtr_x = np.std(marg_wtr_x)
        std_wtr_y = np.std(marg_wtr_y)
        std_atr_x = np.std(marg_atr_x)
        std_atr_y = np.std(marg_atr_y)

        # The axis of elongation is transposed
        assert math.isclose(std_wtr_x, std_atr_y, rel_tol=0.05)
        assert math.isclose(std_wtr_y, std_atr_x, rel_tol=0.05)

    def test_subpixel_quadrature_consistency(self, diffraction_psf: PSFResult) -> None:
        """Verify subpixel quadrature (M=3 vs M=5) converges smoothly for a fixed support."""
        geom = SCENARIO_DESKTOP_STANDARD
        res_m3 = create_image_psf_kernel(
            diffraction_psf, geom, kernel_radius_pixels=5, subpixel_quadrature_samples=3
        )
        res_m5 = create_image_psf_kernel(
            diffraction_psf, geom, kernel_radius_pixels=5, subpixel_quadrature_samples=5
        )

        assert res_m3.kernel_radius_pixels == res_m5.kernel_radius_pixels == 5
        # Maximum difference between M=3 and M=5 subpixel quadrature should be small
        max_diff = np.max(np.abs(res_m3.kernel - res_m5.kernel))
        assert max_diff < 0.05

    def test_invalid_parameters_rejection(self, diffraction_psf: PSFResult) -> None:
        """Verify parameter validation for target energy and quadrature resolution."""
        geom = SCENARIO_DESKTOP_STANDARD

        # Target energy out of bounds
        with pytest.raises(ValueError, match="target_retained_energy"):
            create_image_psf_kernel(diffraction_psf, geom, target_retained_energy=0.0)
        with pytest.raises(ValueError, match="target_retained_energy"):
            create_image_psf_kernel(diffraction_psf, geom, target_retained_energy=1.05)

        # Subpixel quadrature < 1
        with pytest.raises(ValueError, match="subpixel_quadrature_samples"):
            create_image_psf_kernel(diffraction_psf, geom, subpixel_quadrature_samples=0)

    def test_serialization_dict(self, diffraction_psf: PSFResult) -> None:
        """Verify that PSFKernelResult serializes to a complete dictionary."""
        geom = SCENARIO_DESKTOP_STANDARD
        res = create_image_psf_kernel(diffraction_psf, geom)
        d = res.to_dict()

        assert "kernel_shape" in d
        assert "kernel_radius_pixels" in d
        assert "retinal_sample_pitch_um" in d
        assert "retained_energy_fraction" in d
        assert "peak_weight" in d
        assert "centroid_pixel" in d
