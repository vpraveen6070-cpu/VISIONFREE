"""
Wiener frequency-domain optical pre-compensation baseline (VISIONFREE Phase 5.4).

Formulates the classical Wiener deconvolution filter adapted for display pre-compensation:
    U(f) = conj(H(f)) * T(f) / (|H(f)|^2 + K(f))

Physical & Numerical Characteristics:
    - OTF Inversion: Amplifies spatial frequencies where the optical transfer function |H(f)| is attenuated.
    - Regularization K(f): Prevents division by zero at OTF nulls and suppresses noise amplification.
    - DC Gain Attenuation: When K(0) = alpha > 0, uniform constant backgrounds scale by 1 / (1 + alpha).
    - Boundary Mismatch: Wiener filtering operates in the discrete Fourier domain (periodic circular
      boundaries), while physical optical forward modeling employs symmetric or constant boundary extension.
      Both periodic and symmetric forward evaluations are reported to isolate boundary effects.
    - Dynamic Range Violation & Clipping: The unconstrained Wiener solution frequently yields values outside
      [0.0, 1.0]. Abrupt post-hoc clipping is NOT an equivalent replacement for constrained optimization.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np

from visionfree_research.simulation.inverse_operators import ForwardBlurOperator


@dataclass
class WienerResult:
    """Complete diagnostics and imagery for a Wiener pre-compensation trial."""

    stimulus_unconstrained: np.ndarray
    stimulus_clipped: np.ndarray
    retinal_reconstruction: np.ndarray
    retinal_reconstruction_periodic: np.ndarray
    snr_regularization: float
    stimulus_min_raw: float
    stimulus_max_raw: float
    clipped_pixels_pct: float
    retinal_rmse: float
    psnr_db: float
    retinal_rmse_periodic: float
    psnr_periodic_db: float
    dc_gain: float
    noise_amplification_rms: float

    def to_dict(self) -> Dict[str, Any]:
        """Serialize Wiener diagnostics to dictionary."""
        return {
            "snr_regularization": self.snr_regularization,
            "stimulus_min_raw": self.stimulus_min_raw,
            "stimulus_max_raw": self.stimulus_max_raw,
            "clipped_pixels_pct": self.clipped_pixels_pct,
            "retinal_rmse": self.retinal_rmse,
            "psnr_db": self.psnr_db,
            "retinal_rmse_periodic": self.retinal_rmse_periodic,
            "psnr_periodic_db": self.psnr_periodic_db,
            "dc_gain": self.dc_gain,
            "noise_amplification_rms": self.noise_amplification_rms,
        }


def compute_otf_2d(kernel: np.ndarray, target_shape: Tuple[int, int]) -> np.ndarray:
    """
    Compute the Optical Transfer Function (OTF) on the discrete Fourier grid matching target_shape.

    Zero-pads the kernel to target_shape and circularly shifts the kernel center to index (0, 0).
    """
    th, tw = target_shape
    kh, kw = kernel.shape
    pad_h = kh // 2
    pad_w = kw // 2

    if kh > th or kw > tw:
        raise ValueError(
            f"Kernel shape {kernel.shape} exceeds target shape {target_shape} for periodic OTF embedding."
        )

    k_padded = np.zeros((th, tw), dtype=np.float64)
    k_padded[:kh, :kw] = kernel
    k_shifted = np.roll(k_padded, (-pad_h, -pad_w), axis=(0, 1))
    return np.fft.fft2(k_shifted)


def compute_wiener_precompensation(
    target: np.ndarray,
    kernel: np.ndarray,
    snr_param: float = 1e-3,
    smoothness_weight: float = 0.0,
    boundary_mode: str = "symmetric",
    clamp_output: bool = True,
) -> WienerResult:
    """
    Compute Wiener pre-compensated stimulus in the spatial frequency domain.

    Transfer function:
        W(f) = H*(f) / (|H(f)|^2 + snr_param + smoothness_weight * (|f_x|^2 + |f_y|^2))

    Args:
        target: 2D linear-light target image of shape (H, W).
        kernel: 2D odd blur kernel.
        snr_param: Noise-to-signal regularizer (alpha > 0).
        smoothness_weight: Optional high-frequency penalty weight.
        boundary_mode: Forward operator boundary mode for retinal verification.
        clamp_output: If True, clips stimulus to [0.0, 1.0].

    Returns:
        WienerResult containing unconstrained/clipped stimuli and forward reconstructions.
    """
    t_arr = np.asarray(target, dtype=np.float64)
    if t_arr.ndim != 2:
        raise ValueError(f"Target must be 2D, got shape {t_arr.shape}")
    if snr_param <= 0.0:
        raise ValueError(f"snr_param must be strictly positive to prevent division by zero, got {snr_param}")
    if smoothness_weight < 0.0:
        raise ValueError(f"smoothness_weight must be non-negative, got {smoothness_weight}")

    h, w = t_arr.shape
    otf = compute_otf_2d(kernel, (h, w))
    otf_conj = np.conj(otf)
    otf_mag_sq = np.real(otf * otf_conj)

    if smoothness_weight > 0.0:
        fy = np.fft.fftfreq(h)[:, None]
        fx = np.fft.fftfreq(w)[None, :]
        freq_prior = smoothness_weight * (fx ** 2 + fy ** 2)
    else:
        freq_prior = 0.0

    denom = otf_mag_sq + snr_param + freq_prior
    wiener_filter = otf_conj / denom

    dc_gain = float(np.real(wiener_filter[0, 0]))
    noise_amp_rms = float(np.sqrt(np.mean(np.abs(wiener_filter) ** 2)))

    t_fft = np.fft.fft2(t_arr)
    u_unconstrained = np.real(np.fft.ifft2(wiener_filter * t_fft))

    min_raw = float(np.min(u_unconstrained))
    max_raw = float(np.max(u_unconstrained))

    tol = 1e-12
    out_of_bounds = (u_unconstrained < -tol) | (u_unconstrained > 1.0 + tol)
    clipped_pct = float(np.mean(out_of_bounds) * 100.0)

    u_clipped = np.clip(u_unconstrained, 0.0, 1.0)
    stimulus_for_forward = u_clipped if clamp_output else u_unconstrained

    # 1. Non-periodic forward retinal reconstruction (matches Phase 5.3 physics)
    op = ForwardBlurOperator(kernel=kernel, boundary_mode=boundary_mode)
    retinal_img = op.forward(stimulus_for_forward)
    rmse = float(np.sqrt(np.mean((retinal_img - t_arr) ** 2)))
    psnr = float(20.0 * np.log10(1.0 / rmse)) if rmse > 1e-12 else 99.0

    # 2. Periodic circular forward reconstruction (native Wiener boundary assumption)
    retinal_periodic = np.real(np.fft.ifft2(otf * np.fft.fft2(stimulus_for_forward)))
    rmse_per = float(np.sqrt(np.mean((retinal_periodic - t_arr) ** 2)))
    psnr_per = float(20.0 * np.log10(1.0 / rmse_per)) if rmse_per > 1e-12 else 99.0

    return WienerResult(
        stimulus_unconstrained=u_unconstrained,
        stimulus_clipped=u_clipped,
        retinal_reconstruction=retinal_img,
        retinal_reconstruction_periodic=retinal_periodic,
        snr_regularization=float(snr_param),
        stimulus_min_raw=min_raw,
        stimulus_max_raw=max_raw,
        clipped_pixels_pct=clipped_pct,
        retinal_rmse=rmse,
        psnr_db=psnr,
        retinal_rmse_periodic=rmse_per,
        psnr_periodic_db=psnr_per,
        dc_gain=dc_gain,
        noise_amplification_rms=noise_amp_rms,
    )
