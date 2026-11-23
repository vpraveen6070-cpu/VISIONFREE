"""
convolution.py — Physical Forward Image Convolution Engine
Part of VISIONFREE Phase 5.3: Forward Optical Blur Simulation Engine.

Applies spatial optical convolution of linear-light image arrays with the normalized
image-space Point Spread Function (PSF) kernel K[u, v].

Physical Image Formation Model:
-------------------------------
In an incoherent optical system, image formation on the retina is described by the
spatial convolution of the ideal geometrical scene irradiance I_geom(x, y) with the
intensity Point Spread Function PSF(x, y):

    I_blurred(x, y) = [I_geom * PSF](x, y) = iint I_geom(x - u, y - v) PSF(u, v) du dv

In discrete image space, with a unit-normalized discrete kernel (sum(K) == 1.0):
    I_blurred[i, j] = sum_{u} sum_{v} I_geom[i - u, j - v] K[u, v]

Boundary Handling & Physical Limitations:
-----------------------------------------
A digital image has finite spatial support [0, H-1] x [0, W-1]. At the edges of the image,
optical blur draws luminance from regions outside the field of view:
1. `reflect` (Default):
   Symmetric mirror reflection of image values across the boundary.
   Physical justification: Prevents artificial dark borders when reading text on a white page
   or viewing continuous natural scenes where nearby content has similar mean luminance.
2. `constant`:
   Sets out-of-bounds luminance to an explicit constant value `cval` (default 1.0 = paper white,
   or 0.0 = dark frame).
   Physical justification: Appropriate for isolated target charts with known uniform background surrounds.

Note on Circular Convolution:
Circular periodic wrap-around (standard unpadded FFT) is NOT used as an optical boundary model,
as it causes opposite image margins (top/bottom, left/right) to bleed into each other non-physically.

Direct vs. FFT Implementation Equivalence:
------------------------------------------
Both direct spatial convolution (scipy.signal.convolve2d) and boundary-padded valid FFT
convolution (scipy.signal.fftconvolve) are supported. When symmetric padding is applied to the
FFT input, direct and FFT methods agree to machine precision (< 1e-15).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
from scipy.signal import convolve2d, fftconvolve


@dataclass(frozen=True)
class ConvolutionResult:
    """
    Immutable container holding the forward-convolved linear-light image and diagnostics.

    Attributes:
        convolved_image (np.ndarray): 2D (or 3D) float64 array of convolved linear luminance.
        method_used (str): Convolution algorithm used ('fft' or 'direct').
        boundary_mode (str): Boundary extension mode ('reflect' or 'constant').
        cval (float): Fill value used for 'constant' boundary mode.
        input_shape (Tuple[int, ...]): Dimensions of the input image.
        output_shape (Tuple[int, ...]): Dimensions of the convolved output image.
        input_min (float): Minimum luminance in the input image.
        input_max (float): Maximum luminance in the input image.
        output_min_raw (float): Minimum luminance produced before clipping.
        output_max_raw (float): Maximum luminance produced before clipping.
        clipped_pixels_count (int): Number of output pixels that fell outside [0.0, 1.0].
        clipped_pixels_fraction (float): Fraction of output pixels clipped.
        is_shape_preserved (bool): True if output_shape == input_shape.
    """

    convolved_image: np.ndarray
    method_used: str
    boundary_mode: str
    cval: float
    input_shape: Tuple[int, ...]
    output_shape: Tuple[int, ...]
    input_min: float
    input_max: float
    output_min_raw: float
    output_max_raw: float
    clipped_pixels_count: int
    clipped_pixels_fraction: float
    is_shape_preserved: bool

    def to_dict(self) -> Dict[str, Any]:
        """Serialize convolution diagnostics into a JSON-compatible dictionary."""
        return {
            "method_used": self.method_used,
            "boundary_mode": self.boundary_mode,
            "cval": self.cval,
            "input_shape": list(self.input_shape),
            "output_shape": list(self.output_shape),
            "input_min": self.input_min,
            "input_max": self.input_max,
            "output_min_raw": self.output_min_raw,
            "output_max_raw": self.output_max_raw,
            "clipped_pixels_count": self.clipped_pixels_count,
            "clipped_pixels_fraction": self.clipped_pixels_fraction,
            "is_shape_preserved": self.is_shape_preserved,
        }


def convolve_linear_image(
    image: np.ndarray,
    kernel: np.ndarray,
    boundary_mode: str = "symmetric",
    cval: float = 1.0,
    method: str = "auto",
    clamp_output: bool = True,
) -> ConvolutionResult:
    """
    Convolve a linear-light image with a discrete normalized blur kernel.

    Boundary Extension Modes:
        1. 'symmetric': Edge sample is repeated during reflection (c b a | a b c d | d c b).
           Guarantees uniform illumination invariance (Control F) across the entire boundary.
        2. 'reflect': Edge sample is NOT repeated during reflection (d c b | a b c d | c b a).
           Standard reflection padding without sample repetition.
        3. 'constant': Background outside the image is filled with constant value `cval`
           (default 1.0 = paper white, or 0.0 = dark frame).

    Args:
        image: 2D array of shape (H, W) or 3D array of shape (H, W, C) containing linear luminance.
        kernel: 2D array of shape (Kh, Kw) with odd dimensions representing the blur kernel.
                Must have sum(kernel) == 1.0 (or will be unit-normalized).
        boundary_mode: Boundary extension: 'symmetric', 'reflect', or 'constant'. Default 'symmetric'.
        cval: Background luminance value for 'constant' boundary mode (default 1.0 = paper white).
        method: Convolution algorithm: 'auto', 'fft', or 'direct'.
                'auto' uses 'direct' for small arrays (H*W*Kh*Kw < 5e5 ops), else 'fft'.
        clamp_output: If True, output is clamped to [0.0, 1.0]. Pre-clamping min/max are recorded.

    Returns:
        ConvolutionResult containing the blurred linear image and complete numerical diagnostics.
    """
    img_arr = np.asarray(image, dtype=np.float64)
    kern_arr = np.asarray(kernel, dtype=np.float64)

    if img_arr.ndim not in (2, 3):
        raise ValueError(f"Image array must be 2D (H, W) or 3D (H, W, C), got ndim={img_arr.ndim}")
    if kern_arr.ndim != 2:
        raise ValueError(f"Kernel must be a 2D array, got ndim={kern_arr.ndim}")
    if kern_arr.shape[0] % 2 == 0 or kern_arr.shape[1] % 2 == 0:
        raise ValueError(
            f"Kernel must have odd dimensions along both axes, got shape={kern_arr.shape}"
        )
    if not np.all(np.isfinite(img_arr)):
        raise ValueError("Input image contains NaN or Infinite values.")
    if not np.all(np.isfinite(kern_arr)):
        raise ValueError("Input kernel contains NaN or Infinite values.")

    boundary_mode = boundary_mode.lower()
    if boundary_mode not in ("symmetric", "reflect", "constant"):
        raise ValueError(
            f"boundary_mode must be 'symmetric', 'reflect', or 'constant', got '{boundary_mode}'"
        )

    method = method.lower()
    if method not in ("auto", "fft", "direct"):
        raise ValueError(f"method must be 'auto', 'fft', or 'direct', got '{method}'")

    # Enforce unit normalization on kernel if not already normalized
    k_sum = float(np.sum(kern_arr))
    if not math.isclose(k_sum, 1.0, abs_tol=1e-6):
        if k_sum <= 0.0 or not math.isfinite(k_sum):
            raise ValueError(f"Kernel sum must be strictly positive and finite, got {k_sum}")
        kern_norm = kern_arr / k_sum
    else:
        kern_norm = kern_arr

    kh, kw = kern_norm.shape
    pad_h = kh // 2
    pad_w = kw // 2

    # Auto method selection based on operation count
    # Direct convolution cost ~ H * W * Kh * Kw; FFT cost ~ O((H+Kh)*(W+Kw)*log((H+Kh)*(W+Kw)))
    if method == "auto":
        total_ops = img_arr.shape[0] * img_arr.shape[1] * kh * kw
        chosen_method = "direct" if total_ops < 500000 else "fft"
    else:
        chosen_method = method

    def _pad_channel(ch_data: np.ndarray) -> np.ndarray:
        if boundary_mode == "symmetric":
            # Repeating reflection: edge sample is repeated
            return np.pad(ch_data, ((pad_h, pad_h), (pad_w, pad_w)), mode="symmetric")
        elif boundary_mode == "reflect":
            # Non-repeating reflection: edge sample is not repeated
            return np.pad(ch_data, ((pad_h, pad_h), (pad_w, pad_w)), mode="reflect")
        else:  # "constant"
            return np.pad(
                ch_data, ((pad_h, pad_h), (pad_w, pad_w)), mode="constant", constant_values=cval
            )

    def _convolve_2d_channel(ch_data: np.ndarray) -> np.ndarray:
        padded = _pad_channel(ch_data)
        if chosen_method == "direct":
            return convolve2d(padded, kern_norm, mode="valid")
        else:  # "fft"
            return fftconvolve(padded, kern_norm, mode="valid")

    if img_arr.ndim == 2:
        out_raw = _convolve_2d_channel(img_arr)
    else:
        # Multi-channel: convolve each channel independently
        channels = [
            _convolve_2d_channel(img_arr[:, :, c]) for c in range(img_arr.shape[2])
        ]
        out_raw = np.stack(channels, axis=-1)

    # Numerical diagnostics before clipping
    in_min = float(np.min(img_arr))
    in_max = float(np.max(img_arr))
    out_min_raw = float(np.min(out_raw))
    out_max_raw = float(np.max(out_raw))

    # Clipping detection with machine-precision tolerance (1e-12)
    # Prevents IEEE-754 epsilon rounding (e.g., 1.0 + 2.22e-16) from triggering false clipping
    tol = 1e-12
    out_of_bounds_mask = (out_raw < -tol) | (out_raw > 1.0 + tol)
    clipped_count = int(np.count_nonzero(out_of_bounds_mask))
    clipped_frac = float(clipped_count / out_raw.size)

    if clamp_output:
        out_final = np.clip(out_raw, 0.0, 1.0)
    else:
        out_final = out_raw

    shape_preserved = (out_final.shape == img_arr.shape)

    return ConvolutionResult(
        convolved_image=out_final,
        method_used=chosen_method,
        boundary_mode=boundary_mode,
        cval=float(cval),
        input_shape=img_arr.shape,
        output_shape=out_final.shape,
        input_min=in_min,
        input_max=in_max,
        output_min_raw=out_min_raw,
        output_max_raw=out_max_raw,
        clipped_pixels_count=clipped_count,
        clipped_pixels_fraction=clipped_frac,
        is_shape_preserved=shape_preserved,
    )


def compare_direct_vs_fft(
    image: np.ndarray,
    kernel: np.ndarray,
    boundary_mode: str = "symmetric",
    cval: float = 1.0,
) -> Tuple[bool, float]:
    """
    Compare direct spatial convolution against boundary-padded FFT convolution.

    Supports 'symmetric' (edge-repeating reflection), 'reflect' (non-repeating reflection),
    and 'constant' (background cval fill).

    Returns:
        (is_close, max_absolute_difference)
    """
    res_direct = convolve_linear_image(
        image, kernel, boundary_mode=boundary_mode, cval=cval, method="direct", clamp_output=False
    )
    res_fft = convolve_linear_image(
        image, kernel, boundary_mode=boundary_mode, cval=cval, method="fft", clamp_output=False
    )

    max_diff = float(np.max(np.abs(res_direct.convolved_image - res_fft.convolved_image)))
    is_close = max_diff < 1e-12
    return (is_close, max_diff)


def verify_constant_invariance(
    kernel: np.ndarray,
    constant_luminance: float = 0.75,
    boundary_mode: str = "symmetric",
    grid_size: int = 32,
) -> Tuple[bool, float]:
    """
    Verify that a constant uniform image I(x, y) = C remains strictly invariant under convolution.

    Returns:
        (is_invariant, max_absolute_error)
    """
    uniform_img = np.full((grid_size, grid_size), float(constant_luminance), dtype=np.float64)
    res = convolve_linear_image(
        uniform_img,
        kernel,
        boundary_mode=boundary_mode,
        cval=constant_luminance,
        method="fft",
        clamp_output=False,
    )
    max_err = float(np.max(np.abs(res.convolved_image - constant_luminance)))
    return (max_err < 1e-14, max_err)
