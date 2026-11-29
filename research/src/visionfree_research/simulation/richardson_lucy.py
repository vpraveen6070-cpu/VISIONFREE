"""
Richardson-Lucy baseline comparison for optical deblurring (VISIONFREE Phase 5.4).

Formulates the classical Richardson-Lucy multiplicative iterative deconvolution algorithm:
    U^(k+1) = U^(k) * H*( T / (H(U^(k)) + epsilon) )

Fundamental Physical and Algorithmic Distinctions:
    1. Observation Restoration vs. Pre-Compensation:
       Richardson-Lucy was developed in optical astronomy and fluorescence microscopy
       to restore an unknown latent emitter X given an already blurred, noisy observation Y
       under Poisson photon counting statistics: Y ~ Poisson(H(X)).
       In contrast, optical pre-compensation seeks an emitted display stimulus U such that
       subsequent forward optical propagation H(U) approximates the desired target T.
    2. Lack of Physical Upper Luminance Bounds:
       Richardson-Lucy inherently guarantees non-negativity (U >= 0) via multiplicative updates,
       but it has no mechanism to enforce an upper physical luminance bound (U <= 1.0).
       When applied to high-contrast optotypes or text on bright backgrounds, intermediate
       iterations frequently push pixel values far beyond 1.0, requiring arbitrary post-hoc
       scaling or clipping that breaks the mathematical convergence properties.
    3. Purpose in VISIONFREE Phase 5.4:
       Included strictly as a benchmark deconvolution reference to demonstrate why general
       computational display pre-compensation requires bounded convex optimization (Module E)
       rather than classical Poisson deblurring.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import numpy as np

from visionfree_research.simulation.inverse_operators import ForwardBlurOperator


@dataclass
class RichardsonLucyResult:
    """Detailed diagnostics and output images for Richardson-Lucy deconvolution."""

    stimulus_unconstrained: np.ndarray
    stimulus_clipped: np.ndarray
    retinal_reconstruction: np.ndarray
    iterations_run: int
    epsilon: float
    stimulus_min_raw: float
    stimulus_max_raw: float
    clipped_pixels_pct: float
    retinal_rmse: float
    psnr_db: float
    ht_ones_min: float = 1.0
    ht_ones_max: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        """Serialize diagnostics to dictionary."""
        return {
            "iterations_run": self.iterations_run,
            "epsilon": self.epsilon,
            "stimulus_min_raw": self.stimulus_min_raw,
            "stimulus_max_raw": self.stimulus_max_raw,
            "clipped_pixels_pct": self.clipped_pixels_pct,
            "retinal_rmse": self.retinal_rmse,
            "psnr_db": self.psnr_db,
            "ht_ones_min": self.ht_ones_min,
            "ht_ones_max": self.ht_ones_max,
        }


def solve_richardson_lucy(
    target: np.ndarray,
    kernel: np.ndarray,
    num_iterations: int = 30,
    epsilon: float = 1e-12,
    boundary_mode: str = "symmetric",
    clamp_output: bool = True,
) -> RichardsonLucyResult:
    """
    Execute Richardson-Lucy multiplicative iterative deconvolution.

    Note on Constant Boundaries:
        Uses cval=0.0 (purely linear forward/adjoint operators) and explicitly divides
        by H*(1) to compensate for boundary energy loss in constant and reflect modes.

    Args:
        target: 2D non-negative linear-light target image of shape (H, W).
        kernel: 2D odd blur kernel.
        num_iterations: Number of multiplicative iterations (default 30).
        epsilon: Small positive constant to prevent division by zero.
        boundary_mode: Boundary mode ('symmetric', 'reflect', or 'constant').
        clamp_output: If True, clips final stimulus to [0.0, 1.0].

    Returns:
        RichardsonLucyResult dataclass.
    """
    t_arr = np.asarray(target, dtype=np.float64)
    if t_arr.ndim != 2:
        raise ValueError(f"Target must be 2D, got shape {t_arr.shape}")
    if np.any(t_arr < 0.0):
        raise ValueError("Richardson-Lucy requires non-negative target values.")
    if num_iterations < 1:
        raise ValueError(f"num_iterations must be >= 1, got {num_iterations}")

    op = ForwardBlurOperator(kernel=kernel, boundary_mode=boundary_mode, cval=0.0)

    # Initialize strictly positive to prevent zero lock-in
    u = np.maximum(t_arr.copy(), epsilon)

    # Pre-calculate adjoint of all-ones field for flux normalization: H*(1)
    # Essential for constant and reflect boundary modes where boundary flux loss occurs.
    ht_ones_raw = op.adjoint(np.ones_like(t_arr))
    ht_ones_min = float(np.min(ht_ones_raw))
    ht_ones_max = float(np.max(ht_ones_raw))
    ht_ones = np.maximum(ht_ones_raw, epsilon)

    for _ in range(num_iterations):
        hu = op.forward(u)
        ratio = t_arr / np.maximum(hu, epsilon)
        correction = op.adjoint(ratio) / ht_ones
        u = u * correction

    min_raw = float(np.min(u))
    max_raw = float(np.max(u))

    tol = 1e-12
    out_of_bounds = (u < -tol) | (u > 1.0 + tol)
    clipped_pct = float(np.mean(out_of_bounds) * 100.0)

    u_clipped = np.clip(u, 0.0, 1.0)
    stimulus = u_clipped if clamp_output else u

    retinal_img = op.forward(stimulus)
    rmse = float(np.sqrt(np.mean((retinal_img - t_arr) ** 2)))
    psnr = float(20.0 * np.log10(1.0 / rmse)) if rmse > 1e-12 else 99.0

    return RichardsonLucyResult(
        stimulus_unconstrained=u,
        stimulus_clipped=u_clipped,
        retinal_reconstruction=retinal_img,
        iterations_run=num_iterations,
        epsilon=float(epsilon),
        stimulus_min_raw=min_raw,
        stimulus_max_raw=max_raw,
        clipped_pixels_pct=clipped_pct,
        retinal_rmse=rmse,
        psnr_db=psnr,
        ht_ones_min=ht_ones_min,
        ht_ones_max=ht_ones_max,
    )
