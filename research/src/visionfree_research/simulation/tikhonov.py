"""
Tikhonov regularized inverse estimation for optical pre-compensation (VISIONFREE Phase 5.4).

Formulates regularized least-squares optimization:
    min_U  ||H(U) - T||^2 + lambda * ||L(U)||^2

Investigates three classical regularization operators L:
    1. Identity (0th-order): L = I. Penalizes total stimulus power.
    2. Gradient (1st-order): L = nabla. Penalizes spatial roughness/gradients.
    3. Laplacian (2nd-order): L = Delta. Penalizes curvature and high-frequency oscillations.

Provides two complementary solvers:
    - Fourier-domain closed-form solver: Exact for circular/periodic convolution.
    - Spatial Conjugate Gradient (CG) solver: Exact for symmetric, reflect, and constant boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import numpy as np

from visionfree_research.simulation.inverse_operators import (
    ForwardBlurOperator,
    discrete_laplacian,
)
from visionfree_research.simulation.wiener_precomp import compute_otf_2d


@dataclass
class TikhonovResult:
    """Detailed diagnostics and output images for Tikhonov regularization."""

    stimulus_unconstrained: np.ndarray
    stimulus_clipped: np.ndarray
    retinal_reconstruction: np.ndarray
    regularization_type: str
    lambda_param: float
    solver_method: str
    iterations_run: int
    stimulus_min_raw: float
    stimulus_max_raw: float
    clipped_pixels_pct: float
    retinal_rmse: float
    psnr_db: float

    def to_dict(self) -> Dict[str, Any]:
        """Serialize Tikhonov diagnostics to dictionary."""
        return {
            "regularization_type": self.regularization_type,
            "lambda_param": self.lambda_param,
            "solver_method": self.solver_method,
            "iterations_run": self.iterations_run,
            "stimulus_min_raw": self.stimulus_min_raw,
            "stimulus_max_raw": self.stimulus_max_raw,
            "clipped_pixels_pct": self.clipped_pixels_pct,
            "retinal_rmse": self.retinal_rmse,
            "psnr_db": self.psnr_db,
        }


def solve_tikhonov_fourier(
    target: np.ndarray,
    kernel: np.ndarray,
    lambda_reg: float = 1e-3,
    reg_type: str = "gradient",
    boundary_mode: str = "symmetric",
    clamp_output: bool = True,
) -> TikhonovResult:
    """
    Solve Tikhonov regularized inverse problem in the 2D Fourier domain.

    Transfer function:
        U(f) = conj(H(f)) * T(f) / (|H(f)|^2 + lambda_reg * |L(f)|^2)

    Args:
        target: 2D linear-light target image of shape (H, W).
        kernel: 2D odd blur kernel.
        lambda_reg: Regularization strength lambda > 0.
        reg_type: 'identity', 'gradient', or 'laplacian'.
        boundary_mode: Boundary mode for retinal verification.
        clamp_output: If True, clips stimulus to [0.0, 1.0].

    Returns:
        TikhonovResult dataclass.
    """
    t_arr = np.asarray(target, dtype=np.float64)
    if t_arr.ndim != 2:
        raise ValueError(f"Target must be 2D, got shape {t_arr.shape}")
    if lambda_reg <= 0.0:
        raise ValueError(f"lambda_reg must be strictly positive, got {lambda_reg}")

    reg_type = reg_type.lower()
    if reg_type not in ("identity", "gradient", "laplacian"):
        raise ValueError(f"reg_type must be 'identity', 'gradient', or 'laplacian', got '{reg_type}'")

    h, w = t_arr.shape
    otf = compute_otf_2d(kernel, (h, w))
    otf_conj = np.conj(otf)
    otf_mag_sq = np.real(otf * otf_conj)

    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]

    # Discrete frequency responses of regularizers on periodic grid
    # |nabla_x|^2 + |nabla_y|^2 = 4 sin^2(pi fx) + 4 sin^2(pi fy)
    sin_sq_sum = np.sin(np.pi * fx) ** 2 + np.sin(np.pi * fy) ** 2

    if reg_type == "identity":
        l_mag_sq = np.ones((h, w), dtype=np.float64)
    elif reg_type == "gradient":
        l_mag_sq = 4.0 * sin_sq_sum
    else:  # laplacian
        l_mag_sq = 16.0 * (sin_sq_sum ** 2)

    denom = otf_mag_sq + lambda_reg * l_mag_sq
    filter_tf = otf_conj / denom

    t_fft = np.fft.fft2(t_arr)
    u_fft = filter_tf * t_fft
    u_raw = np.real(np.fft.ifft2(u_fft))

    min_raw = float(np.min(u_raw))
    max_raw = float(np.max(u_raw))

    tol = 1e-12
    out_of_bounds = (u_raw < -tol) | (u_raw > 1.0 + tol)
    clipped_pct = float(np.mean(out_of_bounds) * 100.0)

    u_clipped = np.clip(u_raw, 0.0, 1.0)
    stimulus = u_clipped if clamp_output else u_raw

    op = ForwardBlurOperator(kernel=kernel, boundary_mode=boundary_mode)
    retinal_img = op.forward(stimulus)

    rmse = float(np.sqrt(np.mean((retinal_img - t_arr) ** 2)))
    psnr = float(20.0 * np.log10(1.0 / rmse)) if rmse > 1e-12 else 99.0

    return TikhonovResult(
        stimulus_unconstrained=u_raw,
        stimulus_clipped=u_clipped,
        retinal_reconstruction=retinal_img,
        regularization_type=reg_type,
        lambda_param=float(lambda_reg),
        solver_method="fft",
        iterations_run=1,
        stimulus_min_raw=min_raw,
        stimulus_max_raw=max_raw,
        clipped_pixels_pct=clipped_pct,
        retinal_rmse=rmse,
        psnr_db=psnr,
    )


def solve_tikhonov_cg(
    target: np.ndarray,
    kernel: np.ndarray,
    lambda_reg: float = 1e-3,
    reg_type: str = "gradient",
    boundary_mode: str = "symmetric",
    max_iter: int = 100,
    tol: float = 1e-6,
    clamp_output: bool = True,
) -> TikhonovResult:
    """
    Solve Tikhonov normal equations (H* H + lambda * L* L) U = H* T via Conjugate Gradient.

    Exact for arbitrary boundary conditions ('symmetric', 'reflect', 'constant').
    """
    t_arr = np.asarray(target, dtype=np.float64)
    reg_type = reg_type.lower()
    if reg_type not in ("identity", "gradient", "laplacian"):
        raise ValueError(f"reg_type must be 'identity', 'gradient', or 'laplacian', got '{reg_type}'")

    op = ForwardBlurOperator(kernel=kernel, boundary_mode=boundary_mode)

    # Right hand side b = H*(T)
    b = op.adjoint(t_arr)

    # Linear operator A(U) = H*(H(U)) + lambda * L*(L(U))
    def A_op(u_in: np.ndarray) -> np.ndarray:
        hu = op.forward(u_in)
        out = op.adjoint(hu)
        if reg_type == "identity":
            out += lambda_reg * u_in
        elif reg_type == "gradient":
            # L* L for gradient is discrete laplacian
            out += lambda_reg * discrete_laplacian(u_in)
        else:  # laplacian: L* L is biharmonic Delta (Delta U)
            lap = discrete_laplacian(u_in)
            out += lambda_reg * discrete_laplacian(lap)
        return out

    # Standard Conjugate Gradient on A(U) = b
    u = t_arr.copy()  # warm start with target
    r = b - A_op(u)
    p = r.copy()
    rs_old = float(np.sum(r * r))
    b_norm_sq = max(float(np.sum(b * b)), 1e-15)

    iters_done = 0
    for iters_done in range(1, max_iter + 1):
        if rs_old / b_norm_sq < tol ** 2:
            break
        ap = A_op(p)
        alpha = rs_old / max(float(np.sum(p * ap)), 1e-15)
        u += alpha * p
        r -= alpha * ap
        rs_new = float(np.sum(r * r))
        if rs_new / b_norm_sq < tol ** 2:
            break
        p = r + (rs_new / rs_old) * p
        rs_old = rs_new

    min_raw = float(np.min(u))
    max_raw = float(np.max(u))

    tol_clip = 1e-12
    out_of_bounds = (u < -tol_clip) | (u > 1.0 + tol_clip)
    clipped_pct = float(np.mean(out_of_bounds) * 100.0)

    u_clipped = np.clip(u, 0.0, 1.0)
    stimulus = u_clipped if clamp_output else u

    retinal_img = op.forward(stimulus)
    rmse = float(np.sqrt(np.mean((retinal_img - t_arr) ** 2)))
    psnr = float(20.0 * np.log10(1.0 / rmse)) if rmse > 1e-12 else 99.0

    return TikhonovResult(
        stimulus_unconstrained=u,
        stimulus_clipped=u_clipped,
        retinal_reconstruction=retinal_img,
        regularization_type=reg_type,
        lambda_param=float(lambda_reg),
        solver_method="cg",
        iterations_run=iters_done,
        stimulus_min_raw=min_raw,
        stimulus_max_raw=max_raw,
        clipped_pixels_pct=clipped_pct,
        retinal_rmse=rmse,
        psnr_db=psnr,
    )
