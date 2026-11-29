"""
Display-constrained optical pre-compensation solver (VISIONFREE Phase 5.4).

Implements bounded iterative convex optimization:
    Minimize:   0.5 * ||W * (H(U) - T)||^2 + lambda_s * ||nabla U||^2 + lambda_d * ||U - T||^2
    Subject to: 0.0 <= U[i, j] <= 1.0

Algorithms:
    - Projected Gradient Descent (PGD):
      Guaranteed monotonic convergence with step size gamma = step_size_scale / L.
    - Monotone Fast Iterative Shrinkage-Thresholding Algorithm (MFISTA):
      Achieves O(1/k^2) acceleration with adaptive restart and strict PGD monotonicity fallback
      so objective values never increase.

Guarantees:
    - Luminance constraints are enforced projection-wise *during* optimization.
    - Explicit tracking of convergence diagnostics, projected gradient mapping norm,
      runtime, and peak memory footprint.
    - Convergence is never claimed merely because max_iter is reached.
"""

from __future__ import annotations

import time
import tracemalloc
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from visionfree_research.simulation.inverse_operators import ForwardBlurOperator
from visionfree_research.simulation.inverse_problem import (
    InverseOpticalProblem,
    InverseProblemConfig,
)


@dataclass(frozen=True)
class ConstrainedSolverConfig:
    """Numerical parameters and stopping criteria for bounded pre-compensation."""

    method: str = "fista"
    max_iter: int = 150
    tol_step: float = 1e-5
    tol_obj: float = 1e-6
    step_size_scale: float = 1.0
    record_history: bool = True

    def __post_init__(self) -> None:
        if self.method not in ("fista", "pgd"):
            raise ValueError(f"Solver method must be 'fista' or 'pgd', got '{self.method}'")
        if self.max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {self.max_iter}")
        if self.tol_step <= 0.0:
            raise ValueError(f"tol_step must be strictly positive, got {self.tol_step}")
        if self.tol_obj <= 0.0:
            raise ValueError(f"tol_obj must be strictly positive, got {self.tol_obj}")
        if self.step_size_scale <= 0.0 or self.step_size_scale > 1.0:
            raise ValueError(f"step_size_scale must be in (0.0, 1.0], got {self.step_size_scale}")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration to dictionary."""
        return {
            "method": self.method,
            "max_iter": self.max_iter,
            "tol_step": self.tol_step,
            "tol_obj": self.tol_obj,
            "step_size_scale": self.step_size_scale,
            "record_history": self.record_history,
        }


@dataclass
class ConstrainedPrecompResult:
    """Complete diagnostic results from display-constrained optimization."""

    stimulus: np.ndarray
    retinal_reconstruction: np.ndarray
    iterations_run: int
    convergence_status: str
    initial_objective: float
    final_objective: float
    data_fidelity_loss: float
    smoothness_loss: float
    deviation_loss: float
    retinal_rmse: float
    psnr_db: float
    lower_bound_saturation_pct: float
    upper_bound_saturation_pct: float
    runtime_ms: float
    gradient_mapping_norm: float = 0.0
    lipschitz_constant: float = 0.0
    step_size: float = 0.0
    peak_memory_mb: float = 0.0
    objective_history: List[float] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize results into a JSON-compatible dictionary."""
        return {
            "iterations_run": self.iterations_run,
            "convergence_status": self.convergence_status,
            "initial_objective": self.initial_objective,
            "final_objective": self.final_objective,
            "data_fidelity_loss": self.data_fidelity_loss,
            "smoothness_loss": self.smoothness_loss,
            "deviation_loss": self.deviation_loss,
            "retinal_rmse": self.retinal_rmse,
            "psnr_db": self.psnr_db,
            "lower_bound_saturation_pct": self.lower_bound_saturation_pct,
            "upper_bound_saturation_pct": self.upper_bound_saturation_pct,
            "runtime_ms": self.runtime_ms,
            "gradient_mapping_norm": self.gradient_mapping_norm,
            "lipschitz_constant": self.lipschitz_constant,
            "step_size": self.step_size,
            "peak_memory_mb": self.peak_memory_mb,
        }


def solve_constrained_precompensation(
    target: np.ndarray,
    kernel: np.ndarray,
    problem_config: Optional[InverseProblemConfig] = None,
    solver_config: Optional[ConstrainedSolverConfig] = None,
    spatial_weights: Optional[np.ndarray] = None,
    initial_guess: Optional[np.ndarray] = None,
) -> ConstrainedPrecompResult:
    """
    Execute display-constrained pre-compensation optimization.

    Args:
        target: 2D linear-light target array of shape (H, W).
        kernel: 2D odd paraxial blur kernel.
        problem_config: Regularization and boundary parameters.
        solver_config: Iterative solver stopping criteria.
        spatial_weights: Optional spatial weighting mask W.
        initial_guess: Optional initial stimulus U_0 (defaults to target clamped to bounds).

    Returns:
        ConstrainedPrecompResult containing optimal stimulus, retinal blur, and diagnostics.
    """
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    t_start = time.perf_counter()

    p_cfg = problem_config if problem_config is not None else InverseProblemConfig()
    s_cfg = solver_config if solver_config is not None else ConstrainedSolverConfig()

    op = ForwardBlurOperator(
        kernel=kernel,
        boundary_mode=p_cfg.boundary_mode,
        cval=p_cfg.cval,
    )
    problem = InverseOpticalProblem(
        forward_operator=op,
        target=target,
        config=p_cfg,
        spatial_weights=spatial_weights,
    )

    if initial_guess is not None:
        u = problem.project(np.asarray(initial_guess, dtype=np.float64))
    else:
        u = problem.project(problem.target.copy())

    init_diag = problem.evaluate_objective(u)
    init_obj = init_diag.total_objective

    # Step size derived from rigorous Lipschitz constant bound
    lipschitz = problem.lipschitz_constant()
    gamma = s_cfg.step_size_scale / max(lipschitz, 1e-12)

    history: List[float] = [init_obj] if s_cfg.record_history else []
    status = "max_iterations_reached"
    iters_completed = 0

    if s_cfg.method == "pgd":
        prev_obj = init_obj
        for it in range(1, s_cfg.max_iter + 1):
            grad = problem.evaluate_gradient(u)
            u_next = problem.project(u - gamma * grad)

            step_norm = float(np.linalg.norm(u_next - u))
            u_norm = max(float(np.linalg.norm(u)), 1e-12)
            rel_step = step_norm / u_norm

            u = u_next
            curr_obj = problem.evaluate_objective(u).total_objective
            if s_cfg.record_history:
                history.append(curr_obj)

            rel_obj = abs(curr_obj - prev_obj) / max(abs(prev_obj), 1e-12)
            prev_obj = curr_obj
            iters_completed = it

            if rel_step < s_cfg.tol_step:
                status = "converged_step_tol"
                break
            if rel_obj < s_cfg.tol_obj:
                status = "converged_obj_tol"
                break

    else:  # "fista" (Monotone FISTA)
        y = u.copy()
        t_param = 1.0
        prev_obj = init_obj

        for it in range(1, s_cfg.max_iter + 1):
            grad = problem.evaluate_gradient(y)
            u_next = problem.project(y - gamma * grad)

            curr_obj = problem.evaluate_objective(u_next).total_objective
            if curr_obj > prev_obj:
                # Momentum step increased objective: fall back to safe PGD step from u
                grad_u = problem.evaluate_gradient(u)
                u_pgd = problem.project(u - gamma * grad_u)
                pgd_obj = problem.evaluate_objective(u_pgd).total_objective
                if pgd_obj <= prev_obj:
                    u_next = u_pgd
                    curr_obj = pgd_obj
                else:
                    # Stationary machine-epsilon floor reached
                    u_next = u.copy()
                    curr_obj = prev_obj
                t_param = 1.0

            step_norm = float(np.linalg.norm(u_next - u))
            u_norm = max(float(np.linalg.norm(u)), 1e-12)
            rel_step = step_norm / u_norm

            t_next = (1.0 + np.sqrt(1.0 + 4.0 * (t_param ** 2))) / 2.0
            momentum = (t_param - 1.0) / t_next
            y = problem.project(u_next + momentum * (u_next - u))

            t_param = t_next
            u = u_next
            if s_cfg.record_history:
                history.append(curr_obj)

            rel_obj = abs(curr_obj - prev_obj) / max(abs(prev_obj), 1e-12)
            prev_obj = curr_obj
            iters_completed = it

            if rel_step < s_cfg.tol_step:
                status = "converged_step_tol"
                break
            if rel_obj < s_cfg.tol_obj:
                status = "converged_obj_tol"
                break

    t_end = time.perf_counter()
    runtime_ms = (t_end - t_start) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    if not was_tracing:
        tracemalloc.stop()
    peak_mb = peak_bytes / (1024.0 * 1024.0)

    final_diag = problem.evaluate_objective(u)
    retinal_reconstruction = op.forward(u)
    rmse = final_diag.retinal_rmse
    psnr = float(20.0 * np.log10(1.0 / rmse)) if rmse > 1e-12 else 99.0

    final_grad = problem.evaluate_gradient(u)
    grad_mapping = (u - problem.project(u - gamma * final_grad)) / max(gamma, 1e-12)
    grad_mapping_norm = float(np.linalg.norm(grad_mapping))

    return ConstrainedPrecompResult(
        stimulus=u,
        retinal_reconstruction=retinal_reconstruction,
        iterations_run=iters_completed,
        convergence_status=status,
        initial_objective=init_obj,
        final_objective=final_diag.total_objective,
        data_fidelity_loss=final_diag.data_fidelity_loss,
        smoothness_loss=final_diag.smoothness_loss,
        deviation_loss=final_diag.deviation_loss,
        retinal_rmse=rmse,
        psnr_db=psnr,
        lower_bound_saturation_pct=final_diag.lower_bound_saturation_pct,
        upper_bound_saturation_pct=final_diag.upper_bound_saturation_pct,
        runtime_ms=runtime_ms,
        gradient_mapping_norm=grad_mapping_norm,
        lipschitz_constant=lipschitz,
        step_size=gamma,
        peak_memory_mb=peak_mb,
        objective_history=history,
    )
