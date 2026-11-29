"""
test_phase54_audit.py — Independent Numerical Optimization & Mathematical Audit Tests.
Part of VISIONFREE Phase 5.4.1: Independent Inverse Optimization Audit.
"""

from __future__ import annotations

import numpy as np

from visionfree_research.simulation.constrained_precomp import (
    ConstrainedSolverConfig,
    solve_constrained_precompensation,
)
from visionfree_research.simulation.inverse_operators import (
    ForwardBlurOperator,
    discrete_laplacian,
)
from visionfree_research.simulation.inverse_problem import (
    InverseOpticalProblem,
    InverseProblemConfig,
    laplacian_spectral_norm_bound,
)
from visionfree_research.simulation.richardson_lucy import solve_richardson_lucy
from visionfree_research.simulation.wiener_precomp import compute_wiener_precompensation


class TestPhase541OptimizationAudit:
    """Rigorous independent verification of Lipschitz bounds, operator norms, and convergence."""

    def test_laplacian_spectral_norm_bound(self) -> None:
        """
        Verify maximum eigenvalue of 2D discrete Laplacian nabla* nabla matches
        lambda_max = 4 * sin^2((W-1)*pi/(2W)) + 4 * sin^2((H-1)*pi/(2H)) < 8.0.
        """
        h, w = 16, 16
        theoretical_bound = laplacian_spectral_norm_bound((h, w))
        expected = (
            4.0 * np.sin((w - 1) * np.pi / (2 * w)) ** 2
            + 4.0 * np.sin((h - 1) * np.pi / (2 * h)) ** 2
        )
        np.testing.assert_allclose(theoretical_bound, expected, rtol=1e-14)
        assert theoretical_bound < 8.0

        rng = np.random.default_rng(42)
        v = rng.standard_normal((h, w))
        v /= np.linalg.norm(v)

        for _ in range(250):
            lv = discrete_laplacian(v)
            v = lv / np.linalg.norm(lv)

        lambda_numerical = float(np.sum(v * discrete_laplacian(v)))
        assert lambda_numerical < 8.0
        np.testing.assert_allclose(lambda_numerical, theoretical_bound, rtol=1e-4)

    def test_spectral_norm_caches_by_shape_and_handles_affine(self) -> None:
        """
        Verify spectral_norm() caches per (H, W) shape and evaluates strictly the
        linear operator component even when boundary_mode='constant' with nonzero cval.
        """
        k = np.ones((7, 7)) / 49.0
        op_zero = ForwardBlurOperator(k, boundary_mode="constant", cval=0.0)
        op_aff = ForwardBlurOperator(k, boundary_mode="constant", cval=1.0)

        n1 = op_zero.spectral_norm(shape=(16, 16))
        n2 = op_zero.spectral_norm(shape=(32, 40))
        assert (16, 16) in op_zero._cached_spectral_norms
        assert (32, 40) in op_zero._cached_spectral_norms
        assert n1 >= 1.0 - 1e-12
        assert n2 >= 1.0 - 1e-12
        # Affine nonzero cval must produce identical linear spectral norm as zero cval
        np.testing.assert_allclose(op_aff.spectral_norm((32, 40)), n2, rtol=1e-14)

    def test_affine_constant_boundary_decomposition_and_gradient(self) -> None:
        """
        Verify that constant padding with cval != 0.0 is flagged is_affine == True,
        satisfies <H(U) - H(0), V> == <U, H*(V)>, and matches finite-difference gradients
        under non-uniform spatial weights W.
        """
        rng = np.random.default_rng(77)
        k = rng.uniform(0.1, 1.0, size=(5, 5))
        k /= np.sum(k)
        op = ForwardBlurOperator(k, boundary_mode="constant", cval=1.0)
        assert op.is_affine

        is_valid, abs_diff, rel_diff = op.verify_adjoint(shape=(20, 24), method="direct", tol=1e-12)
        assert is_valid, f"Affine decomposed direct adjoint failed: rel={rel_diff:.3e}"
        is_valid_fft, _, rel_fft = op.verify_adjoint(shape=(20, 24), method="fft", tol=1e-12)
        assert is_valid_fft, f"Affine decomposed FFT adjoint failed: rel={rel_fft:.3e}"

        # Finite-difference check across multiple configurations & non-uniform weights W
        for cfg in [
            InverseProblemConfig(lambda_smooth=1e-3, lambda_deviation=2e-3, boundary_mode="constant", cval=1.0),
            InverseProblemConfig(lambda_smooth=5e-2, lambda_deviation=0.0, boundary_mode="constant", cval=1.0),
        ]:
            target = rng.uniform(0.1, 0.9, size=(20, 24))
            weights = rng.uniform(0.2, 2.0, size=(20, 24))
            prob = InverseOpticalProblem(op, target, config=cfg, spatial_weights=weights)
            u0 = rng.uniform(0.1, 0.9, size=(20, 24))
            grad_a = prob.evaluate_gradient(u0)

            eps = 1e-6
            for r, c in [(0, 0), (1, 22), (10, 12), (19, 23)]:
                up = u0.copy(); up[r, c] += eps
                um = u0.copy(); um[r, c] -= eps
                grad_n = (
                    prob.evaluate_objective(up).total_objective
                    - prob.evaluate_objective(um).total_objective
                ) / (2.0 * eps)
                np.testing.assert_allclose(grad_a[r, c], grad_n, rtol=1e-5, atol=1e-6)

    def test_lipschitz_constant_with_large_smoothness_and_weights(self) -> None:
        """
        Verify corrected Lipschitz bound L <= ||H* H||_2 * ||W||_inf^2 + 16*lambda_s + 2*lambda_d
        strictly holds under large smoothness regularization and non-uniform weights.
        """
        k = np.ones((5, 5)) / 25.0
        for mode in ("symmetric", "reflect", "constant"):
            op = ForwardBlurOperator(k, boundary_mode=mode)
            target = np.zeros((24, 24))
            rng = np.random.default_rng(101)
            weights = rng.uniform(0.5, 2.5, size=(24, 24))

            cfg = InverseProblemConfig(lambda_smooth=0.5, lambda_deviation=0.1, boundary_mode=mode)
            prob = InverseOpticalProblem(op, target, config=cfg, spatial_weights=weights)
            L = prob.lipschitz_constant()

            for _ in range(8):
                u1 = rng.standard_normal((24, 24))
                u2 = rng.standard_normal((24, 24))
                diff_g = float(np.linalg.norm(prob.evaluate_gradient(u1) - prob.evaluate_gradient(u2)))
                diff_u = float(np.linalg.norm(u1 - u2))
                assert diff_g <= L * diff_u + 1e-12

    def test_richardson_lucy_normalization_denominator_invariance(self) -> None:
        """
        Verify dividing by H*(1) preserves uniform illumination across symmetric and reflect,
        and stabilizes constant mode where H*(1) < 1 at edges.
        """
        k = np.ones((5, 5)) / 25.0
        target_uniform = np.full((24, 24), 0.65)

        for mode in ("symmetric", "reflect"):
            res = solve_richardson_lucy(
                target=target_uniform,
                kernel=k,
                num_iterations=10,
                boundary_mode=mode,
                clamp_output=False,
            )
            np.testing.assert_allclose(res.stimulus_unconstrained, 0.65, atol=1e-3)

        res_const = solve_richardson_lucy(
            target=target_uniform, kernel=k, num_iterations=5, boundary_mode="constant", clamp_output=False
        )
        assert res_const.ht_ones_min < 0.5
        assert np.all(np.isfinite(res_const.stimulus_unconstrained))

    def test_monotone_fista_non_increasing_and_honest_stopping(self) -> None:
        """
        Verify MFISTA objective history is strictly non-increasing, reports step size/Lipschitz,
        and reports max_iterations_reached honestly when stopped by iteration cap.
        """
        k = np.ones((5, 5)) / 25.0
        target = np.zeros((32, 32))
        target[8:24, 8:24] = 0.9

        p_cfg = InverseProblemConfig(lambda_smooth=1e-4, lambda_deviation=1e-4, boundary_mode="symmetric")
        s_cfg = ConstrainedSolverConfig(method="fista", max_iter=40, record_history=True)
        res = solve_constrained_precompensation(target, k, p_cfg, s_cfg)

        hist = res.objective_history
        assert len(hist) > 1
        for i in range(len(hist) - 1):
            assert hist[i + 1] <= hist[i] + 1e-10
        assert res.lipschitz_constant > 0.0
        assert res.step_size > 0.0
        assert res.peak_memory_mb >= 0.0

        # Tiny max_iter=2 must NOT falsely claim converged
        res_short = solve_constrained_precompensation(
            target, k, p_cfg, ConstrainedSolverConfig(method="fista", max_iter=2, tol_step=1e-9, tol_obj=1e-9)
        )
        assert res_short.convergence_status == "max_iterations_reached"

    def test_projected_gradient_mapping_norm_and_wiener_dc_diagnostics(self) -> None:
        """Verify KKT gradient mapping norm near zero at optimum and Wiener DC attenuation math."""
        k = np.ones((3, 3)) / 9.0
        target = np.full((20, 20), 0.5)

        res = solve_constrained_precompensation(
            target, k,
            InverseProblemConfig(lambda_smooth=1e-4, lambda_deviation=1e-4),
            ConstrainedSolverConfig(method="fista", max_iter=15),
        )
        assert res.gradient_mapping_norm >= 0.0
        assert res.gradient_mapping_norm < 1e-3

        w_res = compute_wiener_precompensation(target, k, snr_param=1e-2)
        # Exact theoretical DC gain = 1 / (1 + snr_param)
        np.testing.assert_allclose(w_res.dc_gain, 1.0 / 1.01, rtol=1e-12)
        np.testing.assert_allclose(w_res.stimulus_unconstrained, 0.5 / 1.01, rtol=1e-12)
