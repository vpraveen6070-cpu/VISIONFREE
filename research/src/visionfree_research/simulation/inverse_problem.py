"""
Mathematical inverse problem formulation for optical pre-compensation (VISIONFREE Phase 5.4).

Formulates the display-constrained convex optimization problem:
    Minimize:   0.5 * ||W * (H(U) - T)||^2
              + lambda_s * ||gradient(U)||^2
              + lambda_d * ||U - T||^2
    Subject to: 0.0 <= U <= 1.0

Physical and Mathematical Meaning:
    - Target T: The pristine, undistorted image desired at the retinal receiver plane.
    - Stimulus U: The pre-compensated image to be emitted by the electronic display.
    - Operator H: The forward optical blur operator (Phase 5.3 paraxial ocular PSF).
    - Weighting W: Optional spatial priority mask emphasizing central optotypes or edges.
    - lambda_s: Spatial smoothness regularization parameter. Penalizes high-frequency
      phase-inversion ringing and noise amplification caused by OTF zero-crossings.
    - lambda_d: Target departure penalty parameter. Prevents extreme negative overshoot
      and unconstrained dynamic-range drift away from the baseline target.
    - Bounds [0, 1]: Physical display luminance gamut constraints. Light cannot be negative
      and displays cannot emit beyond maximum luminance white.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

from visionfree_research.simulation.inverse_operators import (
    ForwardBlurOperator,
    discrete_gradient,
    discrete_laplacian,
)


def laplacian_spectral_norm_bound(shape: Tuple[int, int]) -> float:
    """
    Compute the exact analytical spectral norm ||nabla* nabla||_2 of the 2D forward-difference
    discrete Laplacian with Neumann boundaries on a grid of shape (H, W).

    Formula:
        lambda_max = 4 * sin^2(pi * (H - 1) / (2 * H)) + 4 * sin^2(pi * (W - 1) / (2 * W)) < 8.0
    """
    h, w = int(shape[0]), int(shape[1])
    eig_h = 4.0 * float(np.sin(np.pi * max(h - 1, 0) / (2 * max(h, 1))) ** 2)
    eig_w = 4.0 * float(np.sin(np.pi * max(w - 1, 0) / (2 * max(w, 1))) ** 2)
    return eig_h + eig_w


@dataclass(frozen=True)
class InverseProblemConfig:
    """Configuration parameters for the inverse optical pre-compensation problem."""

    lambda_smooth: float = 1e-4
    lambda_deviation: float = 1e-4
    lower_bound: float = 0.0
    upper_bound: float = 1.0
    boundary_mode: str = "symmetric"
    cval: float = 0.0

    def __post_init__(self) -> None:
        if self.lambda_smooth < 0.0:
            raise ValueError(f"lambda_smooth must be non-negative, got {self.lambda_smooth}")
        if self.lambda_deviation < 0.0:
            raise ValueError(f"lambda_deviation must be non-negative, got {self.lambda_deviation}")
        if self.lower_bound >= self.upper_bound:
            raise ValueError(
                f"lower_bound ({self.lower_bound}) must be strictly less than upper_bound ({self.upper_bound})"
            )
        if self.boundary_mode not in ("symmetric", "reflect", "constant"):
            raise ValueError(f"Invalid boundary_mode: {self.boundary_mode}")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        return {
            "lambda_smooth": self.lambda_smooth,
            "lambda_deviation": self.lambda_deviation,
            "lower_bound": self.lower_bound,
            "upper_bound": self.upper_bound,
            "boundary_mode": self.boundary_mode,
            "cval": self.cval,
        }


@dataclass
class ObjectiveDiagnostics:
    """Detailed loss terms and boundary saturation diagnostics at an optimization state."""

    total_objective: float
    data_fidelity_loss: float
    smoothness_loss: float
    deviation_loss: float
    retinal_rmse: float
    lower_bound_saturation_pct: float
    upper_bound_saturation_pct: float

    def to_dict(self) -> Dict[str, Any]:
        """Serialize diagnostics to dictionary."""
        return {
            "total_objective": self.total_objective,
            "data_fidelity_loss": self.data_fidelity_loss,
            "smoothness_loss": self.smoothness_loss,
            "deviation_loss": self.deviation_loss,
            "retinal_rmse": self.retinal_rmse,
            "lower_bound_saturation_pct": self.lower_bound_saturation_pct,
            "upper_bound_saturation_pct": self.upper_bound_saturation_pct,
        }


class InverseOpticalProblem:
    """
    Mathematical formulation of the constrained optical pre-compensation optimization.

    Evaluates:
        J(U) = 0.5 * ||W * (H(U) - T)||^2 + lambda_s * ||nabla U||^2 + lambda_d * ||U - T||^2
        nabla J(U) = H*(W^2 * (H(U) - T)) + 2 * lambda_s * nabla* nabla U + 2 * lambda_d * (U - T)
        Projection: Pi(U) = clip(U, lower_bound, upper_bound)
    """

    def __init__(
        self,
        forward_operator: ForwardBlurOperator,
        target: np.ndarray,
        config: Optional[InverseProblemConfig] = None,
        spatial_weights: Optional[np.ndarray] = None,
    ) -> None:
        """
        Initialize the inverse problem.

        Args:
            forward_operator: Verified ForwardBlurOperator instance.
            target: 2D array of shape (H, W) representing desired linear retinal luminance.
            config: InverseProblemConfig dataclass (defaults to standard regularization).
            spatial_weights: Optional 2D array of shape (H, W) weighting retinal fidelity.
        """
        t_arr = np.asarray(target, dtype=np.float64)
        if t_arr.ndim != 2:
            raise ValueError(f"Target image must be 2D, got shape {t_arr.shape}")
        if not np.all(np.isfinite(t_arr)):
            raise ValueError("Target image contains NaN or Infinite values.")

        self.operator = forward_operator
        self.target = t_arr
        self.shape = t_arr.shape
        self.config = config if config is not None else InverseProblemConfig()

        if spatial_weights is not None:
            w_arr = np.asarray(spatial_weights, dtype=np.float64)
            if w_arr.shape != self.shape:
                raise ValueError(f"Spatial weights shape {w_arr.shape} does not match target {self.shape}")
            if np.any(w_arr < 0.0):
                raise ValueError("Spatial weights must be strictly non-negative.")
            self.weights = w_arr
            self.weights_sq = w_arr ** 2
        else:
            self.weights = np.ones(self.shape, dtype=np.float64)
            self.weights_sq = np.ones(self.shape, dtype=np.float64)

    def project(self, u: np.ndarray) -> np.ndarray:
        """Project candidate stimulus onto the display luminance bounds [lower_bound, upper_bound]."""
        return np.clip(u, self.config.lower_bound, self.config.upper_bound)

    def evaluate_objective(self, u: np.ndarray) -> ObjectiveDiagnostics:
        """
        Compute total objective J(U) and all component losses.

        Args:
            u: Candidate display stimulus array of shape (H, W).

        Returns:
            ObjectiveDiagnostics dataclass with complete loss values and saturation percentages.
        """
        u_arr = np.asarray(u, dtype=np.float64)
        hu = self.operator.forward(u_arr)
        residual = hu - self.target
        weighted_res = self.weights * residual

        data_loss = 0.5 * float(np.sum(weighted_res ** 2))

        # Smoothness loss ||nabla U||^2
        if self.config.lambda_smooth > 0.0:
            gx, gy = discrete_gradient(u_arr)
            smooth_loss = self.config.lambda_smooth * float(np.sum(gx ** 2 + gy ** 2))
        else:
            smooth_loss = 0.0

        # Deviation loss ||U - T||^2
        if self.config.lambda_deviation > 0.0:
            diff = u_arr - self.target
            deviation_loss = self.config.lambda_deviation * float(np.sum(diff ** 2))
        else:
            deviation_loss = 0.0

        total_loss = data_loss + smooth_loss + deviation_loss
        rmse = float(np.sqrt(np.mean(residual ** 2)))

        # Boundary saturation metrics
        tol = 1e-4
        lower_active = float(np.mean(u_arr <= self.config.lower_bound + tol) * 100.0)
        upper_active = float(np.mean(u_arr >= self.config.upper_bound - tol) * 100.0)

        return ObjectiveDiagnostics(
            total_objective=total_loss,
            data_fidelity_loss=data_loss,
            smoothness_loss=smooth_loss,
            deviation_loss=deviation_loss,
            retinal_rmse=rmse,
            lower_bound_saturation_pct=lower_active,
            upper_bound_saturation_pct=upper_active,
        )

    def evaluate_gradient(self, u: np.ndarray) -> np.ndarray:
        """
        Compute the exact analytical gradient nabla J(U).

        nabla J(U) = H*(W^2 * (H(U) - T)) + 2 * lambda_s * nabla* nabla U + 2 * lambda_d * (U - T)

        Args:
            u: Candidate stimulus array of shape (H, W).

        Returns:
            Gradient array of shape (H, W).
        """
        u_arr = np.asarray(u, dtype=np.float64)
        hu = self.operator.forward(u_arr)
        residual = hu - self.target
        weighted_residual = self.weights_sq * residual

        # Data fidelity gradient: H*(W^2 * (H(U) - T))
        grad = self.operator.adjoint(weighted_residual)

        # Smoothness gradient: 2 * lambda_s * nabla* nabla U
        if self.config.lambda_smooth > 0.0:
            grad += 2.0 * self.config.lambda_smooth * discrete_laplacian(u_arr)

        # Deviation gradient: 2 * lambda_d * (U - T)
        if self.config.lambda_deviation > 0.0:
            grad += 2.0 * self.config.lambda_deviation * (u_arr - self.target)

        return grad

    def lipschitz_constant(self) -> float:
        """
        Compute a rigorous upper bound for the Lipschitz constant L of nabla J.

        Derived from the spectral norm of the Hessian nabla^2 J:
            ||nabla^2 J||_2 <= ||H* diag(W^2) H||_2 + 2 * lambda_s * ||nabla* nabla||_2 + 2 * lambda_d * ||I||_2

        Bounds:
            1. ||H* diag(W^2) H||_2 <= max(W^2) * ||H* H||_2.
               For zero-padding, ||H* H||_2 <= 1.0. For symmetric/reflect padding, sample repetition
               at boundaries can cause ||H* H||_2 to slightly exceed 1.0 (estimated via power iteration).
            2. ||nabla* nabla||_2 <= 8.0 (eigenvalues of 2D 5-point discrete Laplacian are bounded by
               4 * sin^2(pi*(W-1)/(2W)) + 4 * sin^2(pi*(H-1)/(2H)) < 8.0).
               Multiplying by the factor 2 from the gradient yields 2 * lambda_s * 8.0 = 16.0 * lambda_s.
            3. ||2 * lambda_d * I||_2 = 2.0 * lambda_d.

        Therefore: L <= max(W^2) * ||H* H||_2 + 16.0 * lambda_s + 2.0 * lambda_d.
        """
        w_max_sq = float(np.max(self.weights_sq))
        h_norm_sq = self.operator.spectral_norm(shape=self.shape)
        lap_norm = laplacian_spectral_norm_bound(self.shape)
        return w_max_sq * h_norm_sq + 2.0 * self.config.lambda_smooth * lap_norm + 2.0 * self.config.lambda_deviation
