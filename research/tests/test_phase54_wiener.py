"""
test_phase54_wiener.py — Unit tests for Wiener Frequency-Domain Pre-Compensation.
Part of VISIONFREE Phase 5.4: Inverse Optical Pre-Compensation Engine.
"""

from __future__ import annotations

import numpy as np
import pytest

from visionfree_research.simulation.wiener_precomp import (
    compute_otf_2d,
    compute_wiener_precompensation,
)


class TestWienerPrecompensation:
    """Rigorous verification of Wiener frequency-domain deconvolution baseline."""

    @pytest.fixture
    def test_target(self) -> np.ndarray:
        """Create a synthetic test target with step edges."""
        t = np.full((32, 32), 0.2, dtype=np.float64)
        t[8:24, 8:24] = 0.8
        return t

    @pytest.fixture
    def blur_kernel(self) -> np.ndarray:
        """Create a 5x5 blur kernel."""
        k = np.ones((5, 5), dtype=np.float64)
        return k / np.sum(k)

    @pytest.fixture
    def identity_kernel(self) -> np.ndarray:
        """Create a 3x3 identity delta kernel."""
        k = np.zeros((3, 3), dtype=np.float64)
        k[1, 1] = 1.0
        return k

    def test_identity_psf_preserves_target(self, test_target: np.ndarray, identity_kernel: np.ndarray) -> None:
        """With an identity PSF, Wiener filter should reproduce the target closely."""
        res = compute_wiener_precompensation(
            target=test_target,
            kernel=identity_kernel,
            snr_param=1e-6,
            clamp_output=True,
        )
        np.testing.assert_allclose(res.stimulus_clipped, test_target, atol=1e-4)
        assert res.psnr_db > 60.0

    def test_uniform_image_invariance(self, blur_kernel: np.ndarray) -> None:
        """Uniform image should remain uniform under Wiener pre-compensation."""
        target_uniform = np.full((32, 32), 0.5, dtype=np.float64)
        res = compute_wiener_precompensation(
            target=target_uniform,
            kernel=blur_kernel,
            snr_param=1e-3,
            clamp_output=True,
        )
        np.testing.assert_allclose(res.stimulus_clipped, 0.5, atol=1e-3)
        np.testing.assert_allclose(res.retinal_reconstruction, 0.5, atol=1e-3)

    def test_no_division_by_zero_at_otf_nulls(self, test_target: np.ndarray) -> None:
        """Pillbox / boxcar kernel has exact OTF zero-crossings; snr_param must prevent div by zero."""
        box_kernel = np.ones((7, 7), dtype=np.float64) / 49.0
        otf = compute_otf_2d(box_kernel, test_target.shape)
        # Verify OTF contains near-zero values
        assert np.min(np.abs(otf)) < 0.05

        res = compute_wiener_precompensation(
            target=test_target,
            kernel=box_kernel,
            snr_param=1e-3,
        )
        assert np.all(np.isfinite(res.stimulus_unconstrained))
        assert np.all(np.isfinite(res.stimulus_clipped))
        assert np.all(np.isfinite(res.retinal_reconstruction))

    def test_clipping_detection(self, test_target: np.ndarray, blur_kernel: np.ndarray) -> None:
        """Aggressive Wiener deconvolution on sharp edges creates ringing that exceeds [0, 1]."""
        res = compute_wiener_precompensation(
            target=test_target,
            kernel=blur_kernel,
            snr_param=1e-5,  # low regularization -> high ringing
        )
        assert res.stimulus_min_raw < 0.0 or res.stimulus_max_raw > 1.0
        assert res.clipped_pixels_pct > 0.0
        assert np.min(res.stimulus_clipped) >= 0.0
        assert np.max(res.stimulus_clipped) <= 1.0

    def test_invalid_parameters_raise(self, test_target: np.ndarray, blur_kernel: np.ndarray) -> None:
        """Must reject non-positive snr_param or bad target shapes."""
        with pytest.raises(ValueError, match="snr_param must be strictly positive"):
            compute_wiener_precompensation(test_target, blur_kernel, snr_param=0.0)

        with pytest.raises(ValueError, match="Target must be 2D"):
            compute_wiener_precompensation(np.ones((10, 10, 3)), blur_kernel)
