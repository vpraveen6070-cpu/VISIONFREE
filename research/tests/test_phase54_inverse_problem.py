"""
test_phase54_inverse_problem.py — Unit tests for Inverse Problem Formulation and Gradients.
Part of VISIONFREE Phase 5.4: Inverse Optical Pre-Compensation Engine.
"""

from __future__ import annotations

import math
import numpy as np
import pytest

from visionfree_research.simulation.inverse_operators import ForwardBlurOperator
from visionfree_research.simulation.inverse_problem import (
    InverseOpticalProblem,
    InverseProblemConfig,
)


class TestInverseProblemFormulation:
    """Rigorous tests for the objective function and analytical gradient."""

    @pytest.fixture
    def test_setup(self) -> tuple[ForwardBlurOperator, np.ndarray]:
        """Create a reproducible blur operator and target image."""
        rng = np.random.default_rng(101)
        k = rng.uniform(0.1, 1.0, size=(5, 5))
        k /= np.sum(k)
        op = ForwardBlurOperator(kernel=k, boundary_mode="symmetric")

        target = np.zeros((24, 24), dtype=np.float64)
        target[6:18, 6:18] = 0.8
        return op, target

    def test_objective_components_evaluation(self, test_setup: tuple[ForwardBlurOperator, np.ndarray]) -> None:
        """Verify loss terms evaluate correctly and non-negatively."""
        op, target = test_setup
        cfg = InverseProblemConfig(lambda_smooth=1e-3, lambda_deviation=1e-2)
        prob = InverseOpticalProblem(op, target, config=cfg)

        diag = prob.evaluate_objective(target)
        assert diag.total_objective >= 0.0
        assert diag.data_fidelity_loss >= 0.0
        assert diag.smoothness_loss >= 0.0
        # If U == target, deviation loss must be zero
        assert math.isclose(diag.deviation_loss, 0.0, abs_tol=1e-15)

    def test_analytical_gradient_finite_difference_check(self, test_setup: tuple[ForwardBlurOperator, np.ndarray]) -> None:
        """
        Verify analytical gradient against two-sided numerical finite differences:
            [nabla J(U)]_ij ≈ (J(U + eps * e_ij) - J(U - eps * e_ij)) / (2 * eps)
        """
        op, target = test_setup
        cfg = InverseProblemConfig(lambda_smooth=5e-4, lambda_deviation=5e-4)
        prob = InverseOpticalProblem(op, target, config=cfg)

        rng = np.random.default_rng(202)
        u0 = rng.uniform(0.1, 0.9, size=target.shape)

        grad_analytical = prob.evaluate_gradient(u0)

        # Finite difference check on a random subset of coordinates
        eps = 1e-6
        sample_indices = [(5, 5), (10, 12), (15, 18), (2, 22), (20, 3)]
        for r, c in sample_indices:
            u_plus = u0.copy()
            u_plus[r, c] += eps
            obj_plus = prob.evaluate_objective(u_plus).total_objective

            u_minus = u0.copy()
            u_minus[r, c] -= eps
            obj_minus = prob.evaluate_objective(u_minus).total_objective

            grad_numerical = (obj_plus - obj_minus) / (2.0 * eps)
            grad_analytic_val = grad_analytical[r, c]

            np.testing.assert_allclose(
                grad_analytic_val, grad_numerical, rtol=1e-5, atol=1e-6
            )

    def test_projection_operator(self, test_setup: tuple[ForwardBlurOperator, np.ndarray]) -> None:
        """Verify projection operator strictly bounds pixels into [0, 1]."""
        op, target = test_setup
        prob = InverseOpticalProblem(op, target)

        u_unbounded = np.array([[-0.5, 0.5], [1.5, 0.0]], dtype=np.float64)
        u_proj = prob.project(u_unbounded)

        expected = np.array([[0.0, 0.5], [1.0, 0.0]], dtype=np.float64)
        np.testing.assert_allclose(u_proj, expected)

    def test_lipschitz_bound_validity(self, test_setup: tuple[ForwardBlurOperator, np.ndarray]) -> None:
        """Verify gradient Lipschitz continuity: ||grad(U1) - grad(U2)|| <= L * ||U1 - U2||."""
        op, target = test_setup
        cfg = InverseProblemConfig(lambda_smooth=1e-3, lambda_deviation=1e-3)
        prob = InverseOpticalProblem(op, target, config=cfg)

        L = prob.lipschitz_constant()
        assert L > 0.0

        rng = np.random.default_rng(303)
        for _ in range(5):
            u1 = rng.uniform(0.0, 1.0, size=target.shape)
            u2 = rng.uniform(0.0, 1.0, size=target.shape)

            g1 = prob.evaluate_gradient(u1)
            g2 = prob.evaluate_gradient(u2)

            diff_grad = float(np.linalg.norm(g1 - g2))
            diff_u = float(np.linalg.norm(u1 - u2))

            assert diff_grad <= L * diff_u + 1e-12

    def test_invalid_configurations_rejected(self) -> None:
        """Test parameter validation in InverseProblemConfig."""
        with pytest.raises(ValueError, match="lambda_smooth"):
            InverseProblemConfig(lambda_smooth=-1.0)

        with pytest.raises(ValueError, match="lambda_deviation"):
            InverseProblemConfig(lambda_deviation=-0.1)

        with pytest.raises(ValueError, match="lower_bound"):
            InverseProblemConfig(lower_bound=1.0, upper_bound=0.0)
