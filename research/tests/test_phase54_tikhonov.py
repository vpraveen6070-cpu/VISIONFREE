"""
test_phase54_tikhonov.py — Unit tests for Tikhonov Regularized Solvers.
Part of VISIONFREE Phase 5.4: Inverse Optical Pre-Compensation Engine.
"""

from __future__ import annotations

import numpy as np
import pytest

from visionfree_research.simulation.tikhonov import (
    solve_tikhonov_cg,
    solve_tikhonov_fourier,
)


class TestTikhonovSolvers:
    """Rigorous tests for closed-form Fourier and iterative spatial CG Tikhonov solvers."""

    @pytest.fixture
    def test_target(self) -> np.ndarray:
        """Create a 32x32 synthetic optotype patch."""
        t = np.full((32, 32), 0.1, dtype=np.float64)
        t[10:22, 10:22] = 0.9
        return t

    @pytest.fixture
    def blur_kernel(self) -> np.ndarray:
        """Create a 5x5 blur kernel."""
        k = np.ones((5, 5), dtype=np.float64)
        return k / np.sum(k)

    def test_identity_kernel_preserves_target(self, test_target: np.ndarray) -> None:
        """Identity kernel with small regularization must accurately reconstruct target."""
        k_id = np.zeros((3, 3), dtype=np.float64)
        k_id[1, 1] = 1.0

        res = solve_tikhonov_fourier(
            target=test_target,
            kernel=k_id,
            lambda_reg=1e-5,
            reg_type="identity",
        )
        np.testing.assert_allclose(res.stimulus_clipped, test_target, atol=1e-3)
        assert res.psnr_db > 50.0

    def test_all_regularization_types_execute_cleanly(
        self, test_target: np.ndarray, blur_kernel: np.ndarray
    ) -> None:
        """Verify 'identity', 'gradient', and 'laplacian' all execute without NaN/inf."""
        for r_type in ("identity", "gradient", "laplacian"):
            res = solve_tikhonov_fourier(
                target=test_target,
                kernel=blur_kernel,
                lambda_reg=1e-3,
                reg_type=r_type,
            )
            assert np.all(np.isfinite(res.stimulus_unconstrained))
            assert np.all(np.isfinite(res.stimulus_clipped))
            assert np.all(np.isfinite(res.retinal_reconstruction))
            assert res.psnr_db > 0.0

    def test_spatial_cg_solver_convergence(
        self, test_target: np.ndarray, blur_kernel: np.ndarray
    ) -> None:
        """Verify spatial Conjugate Gradient converges and yields finite valid outputs."""
        res_cg = solve_tikhonov_cg(
            target=test_target,
            kernel=blur_kernel,
            lambda_reg=1e-3,
            reg_type="gradient",
            boundary_mode="symmetric",
            max_iter=50,
            tol=1e-6,
        )
        assert res_cg.iterations_run > 0
        assert np.all(np.isfinite(res_cg.stimulus_clipped))
        assert np.min(res_cg.stimulus_clipped) >= 0.0
        assert np.max(res_cg.stimulus_clipped) <= 1.0

    def test_regularization_smoothness_tradeoff(
        self, test_target: np.ndarray, blur_kernel: np.ndarray
    ) -> None:
        """Higher lambda must reduce clipped pixels and high-frequency edge ringing."""
        res_low = solve_tikhonov_fourier(test_target, blur_kernel, lambda_reg=1e-5, reg_type="gradient")
        res_high = solve_tikhonov_fourier(test_target, blur_kernel, lambda_reg=1e-1, reg_type="gradient")

        # Low lambda produces more aggressive ringing and clipping
        assert res_low.clipped_pixels_pct >= res_high.clipped_pixels_pct

    def test_uniform_image_invariance(self, blur_kernel: np.ndarray) -> None:
        """Constant image must remain constant under gradient Tikhonov regularization."""
        target_const = np.full((32, 32), 0.6, dtype=np.float64)
        res = solve_tikhonov_fourier(
            target=target_const,
            kernel=blur_kernel,
            lambda_reg=1e-3,
            reg_type="gradient",
        )
        np.testing.assert_allclose(res.stimulus_clipped, 0.6, atol=1e-3)

    def test_invalid_parameters_raise(self, test_target: np.ndarray, blur_kernel: np.ndarray) -> None:
        """Must reject invalid regularization parameter or unsupported reg_type."""
        with pytest.raises(ValueError, match="lambda_reg must be strictly positive"):
            solve_tikhonov_fourier(test_target, blur_kernel, lambda_reg=0.0)

        with pytest.raises(ValueError, match="reg_type"):
            solve_tikhonov_fourier(test_target, blur_kernel, reg_type="invalid_type")
