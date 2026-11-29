"""
test_phase54_constrained.py — Unit tests for Display-Constrained Pre-Compensation.
Part of VISIONFREE Phase 5.4: Inverse Optical Pre-Compensation Engine.
"""

from __future__ import annotations

import numpy as np
import pytest

from visionfree_research.simulation.constrained_precomp import (
    ConstrainedSolverConfig,
    solve_constrained_precompensation,
)
from visionfree_research.simulation.inverse_problem import InverseProblemConfig


class TestConstrainedPrecompensation:
    """Rigorous tests for display-constrained bounded optimization (PGD & FISTA)."""

    @pytest.fixture
    def test_target(self) -> np.ndarray:
        """Create a 32x32 synthetic optotype with high contrast."""
        t = np.full((32, 32), 0.1, dtype=np.float64)
        t[10:22, 10:22] = 0.9
        return t

    @pytest.fixture
    def blur_kernel(self) -> np.ndarray:
        """Create a 5x5 blur kernel."""
        k = np.ones((5, 5), dtype=np.float64)
        return k / np.sum(k)

    def test_display_bounds_strictly_obeyed(
        self, test_target: np.ndarray, blur_kernel: np.ndarray
    ) -> None:
        """The pre-compensated stimulus U must strictly satisfy 0.0 <= U <= 1.0."""
        res = solve_constrained_precompensation(
            target=test_target,
            kernel=blur_kernel,
            problem_config=InverseProblemConfig(lambda_smooth=1e-4, lambda_deviation=1e-4),
            solver_config=ConstrainedSolverConfig(method="fista", max_iter=40),
        )
        assert np.all(res.stimulus >= 0.0), f"Minimum luminance violated: {np.min(res.stimulus)}"
        assert np.all(res.stimulus <= 1.0), f"Maximum luminance violated: {np.max(res.stimulus)}"

    def test_pgd_objective_decreases_monotonically(
        self, test_target: np.ndarray, blur_kernel: np.ndarray
    ) -> None:
        """Projected Gradient Descent must achieve non-increasing objective values at every step."""
        res = solve_constrained_precompensation(
            target=test_target,
            kernel=blur_kernel,
            problem_config=InverseProblemConfig(lambda_smooth=1e-4, lambda_deviation=1e-4),
            solver_config=ConstrainedSolverConfig(method="pgd", max_iter=30, record_history=True),
        )
        hist = res.objective_history
        assert len(hist) > 1
        for i in range(len(hist) - 1):
            assert hist[i+1] <= hist[i] + 1e-12, (
                f"PGD objective increased at step {i}: {hist[i]} -> {hist[i+1]}"
            )

    def test_fista_convergence_and_diagnostics(
        self, test_target: np.ndarray, blur_kernel: np.ndarray
    ) -> None:
        """Verify FISTA completes, reduces objective from initial, and reports valid metrics."""
        res = solve_constrained_precompensation(
            target=test_target,
            kernel=blur_kernel,
            problem_config=InverseProblemConfig(lambda_smooth=1e-4, lambda_deviation=1e-4),
            solver_config=ConstrainedSolverConfig(method="fista", max_iter=50),
        )
        assert res.final_objective < res.initial_objective
        assert res.iterations_run <= 50
        assert res.convergence_status in ("converged_step_tol", "converged_obj_tol", "max_iterations_reached")
        assert res.runtime_ms > 0.0
        assert 0.0 <= res.lower_bound_saturation_pct <= 100.0
        assert 0.0 <= res.upper_bound_saturation_pct <= 100.0

    def test_identity_psf_produces_perfect_compensation(self, test_target: np.ndarray) -> None:
        """When optical blur is an identity delta function, U should equal target."""
        k_id = np.zeros((3, 3), dtype=np.float64)
        k_id[1, 1] = 1.0

        res = solve_constrained_precompensation(
            target=test_target,
            kernel=k_id,
            problem_config=InverseProblemConfig(lambda_smooth=1e-6, lambda_deviation=1e-6),
            solver_config=ConstrainedSolverConfig(method="fista", max_iter=20),
        )
        np.testing.assert_allclose(res.stimulus, test_target, atol=1e-3)
        assert res.psnr_db > 50.0

    def test_uniform_image_invariance(self, blur_kernel: np.ndarray) -> None:
        """A uniform target must produce a uniform pre-compensated stimulus."""
        target_const = np.full((32, 32), 0.5, dtype=np.float64)
        res = solve_constrained_precompensation(
            target=target_const,
            kernel=blur_kernel,
            problem_config=InverseProblemConfig(lambda_smooth=1e-4, lambda_deviation=1e-4),
            solver_config=ConstrainedSolverConfig(method="fista", max_iter=20),
        )
        np.testing.assert_allclose(res.stimulus, 0.5, atol=1e-3)
        np.testing.assert_allclose(res.retinal_reconstruction, 0.5, atol=1e-3)

    def test_deterministic_reproducibility(
        self, test_target: np.ndarray, blur_kernel: np.ndarray
    ) -> None:
        """Repeated runs with identical inputs must produce bit-for-bit identical outputs."""
        p_cfg = InverseProblemConfig(lambda_smooth=1e-4, lambda_deviation=1e-4)
        s_cfg = ConstrainedSolverConfig(method="fista", max_iter=25)

        run1 = solve_constrained_precompensation(test_target, blur_kernel, p_cfg, s_cfg)
        run2 = solve_constrained_precompensation(test_target, blur_kernel, p_cfg, s_cfg)

        np.testing.assert_array_equal(run1.stimulus, run2.stimulus)
        np.testing.assert_array_equal(run1.retinal_reconstruction, run2.retinal_reconstruction)
        assert run1.final_objective == run2.final_objective
