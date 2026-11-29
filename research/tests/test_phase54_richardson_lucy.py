"""
test_phase54_richardson_lucy.py — Unit tests for Richardson-Lucy Reference Deconvolution.
Part of VISIONFREE Phase 5.4: Inverse Optical Pre-Compensation Engine.
"""

from __future__ import annotations

import numpy as np
import pytest

from visionfree_research.simulation.richardson_lucy import solve_richardson_lucy


class TestRichardsonLucyComparison:
    """Tests for Richardson-Lucy reference baseline and boundary characteristics."""

    @pytest.fixture
    def test_target(self) -> np.ndarray:
        """Create a 32x32 synthetic optotype patch with zeros and ones."""
        t = np.zeros((32, 32), dtype=np.float64)
        t[10:22, 10:22] = 1.0
        return t

    @pytest.fixture
    def blur_kernel(self) -> np.ndarray:
        """Create a 5x5 blur kernel."""
        k = np.ones((5, 5), dtype=np.float64)
        return k / np.sum(k)

    def test_non_negativity_preservation(
        self, test_target: np.ndarray, blur_kernel: np.ndarray
    ) -> None:
        """Richardson-Lucy must strictly preserve non-negativity (U >= 0)."""
        res = solve_richardson_lucy(test_target, blur_kernel, num_iterations=15, clamp_output=False)
        assert np.all(res.stimulus_unconstrained >= 0.0)

    def test_upper_bound_absence_demonstrated(
        self, test_target: np.ndarray, blur_kernel: np.ndarray
    ) -> None:
        """
        Demonstrate that unconstrained Richardson-Lucy has no physical upper bound.
        On high-contrast steps, unconstrained iterations produce peaks > 1.0.
        """
        res = solve_richardson_lucy(test_target, blur_kernel, num_iterations=25, clamp_output=False)
        assert res.stimulus_max_raw >= 1.0

    def test_clamped_output_conforms_to_display_bounds(
        self, test_target: np.ndarray, blur_kernel: np.ndarray
    ) -> None:
        """When clamp_output is True, final stimulus is within [0.0, 1.0]."""
        res = solve_richardson_lucy(test_target, blur_kernel, num_iterations=15, clamp_output=True)
        assert np.min(res.stimulus_clipped) >= 0.0
        assert np.max(res.stimulus_clipped) <= 1.0

    def test_uniform_image_invariance(self, blur_kernel: np.ndarray) -> None:
        """Uniform target should remain uniform under Richardson-Lucy."""
        u_const = np.full((32, 32), 0.7, dtype=np.float64)
        res = solve_richardson_lucy(u_const, blur_kernel, num_iterations=10)
        np.testing.assert_allclose(res.stimulus_clipped, 0.7, atol=1e-3)

    def test_negative_target_raises(self, blur_kernel: np.ndarray) -> None:
        """Richardson-Lucy requires non-negative target values."""
        t_bad = np.array([[-0.1, 0.5], [0.5, 0.5]], dtype=np.float64)
        with pytest.raises(ValueError, match="non-negative"):
            solve_richardson_lucy(t_bad, blur_kernel)
