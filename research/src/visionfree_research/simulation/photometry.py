"""
photometry.py — Strict IEC 61966-2-1 Linear-Light Photometric Conversions
Part of VISIONFREE Phase 5.3: Forward Optical Blur Simulation Engine.

Provides exact forward and inverse electro-optical transfer functions (EOTF)
conforming to the international standard IEC 61966-2-1 (Default RGB Colour Space - sRGB).

Physical Principle:
-------------------
Standard digital benchmark images are stored as non-linear, gamma-encoded sRGB values
intended for display driving. However, optical wave diffraction and incoherent image
formation are strictly linear in physical radiant flux (photons / energy).

Applying optical spatial convolution directly to gamma-encoded non-linear code values
violates radiant energy conservation and produces severe photometric errors (dark ring
broadening, incorrect edge transitions, and false contrast shifts).

All forward optical blur operations must be computed strictly in linear-light luminance:
    sRGB Image -> [sRGB to Linear] -> Linear Convolution -> [Linear to sRGB] -> Blurred Image

Transfer Function Specifications (IEC 61966-2-1):
-------------------------------------------------
1. Normalized sRGB to Linear Luminance (S in [0, 1] -> L in [0, 1]):
       L = S / 12.92                        if S <= 0.04045
       L = ((S + 0.055) / 1.055) ** 2.4     if S > 0.04045

2. Linear Luminance to Normalized sRGB (L in [0, 1] -> S in [0, 1]):
       S = 12.92 * L                        if L <= 0.0031308
       S = 1.055 * (L ** (1 / 2.4)) - 0.055 if L > 0.0031308

Scientific Notice:
------------------
These functions currently operate under a monochromatic approximation.
Wavelength-dependent ocular chromatic dispersion (LCA and TCA) will be decomposed
across spectral color primaries in Phase 5.4+.
"""

from __future__ import annotations

import math
from typing import Tuple, Union

import numpy as np

# Exact threshold constants defined by IEC 61966-2-1
SRGB_LINEAR_THRESHOLD: float = 0.04045
LINEAR_SRGB_THRESHOLD: float = 0.0031308
SRGB_LINEAR_SLOPE: float = 12.92
SRGB_EXPONENT: float = 2.4
SRGB_OFFSET: float = 0.055
SRGB_SCALE: float = 1.055


def srgb_to_linear(
    srgb: Union[float, int, np.ndarray],
    input_is_255: bool = False,
    clamp_inputs: bool = True,
) -> Union[float, np.ndarray]:
    """
    Convert non-linear sRGB code values into linear-light relative luminance values.

    Formula (IEC 61966-2-1):
        For normalized S in [0.0, 1.0]:
        L = S / 12.92                      if S <= 0.04045
        L = ((S + 0.055) / 1.055) ** 2.4   if S > 0.04045

    Args:
        srgb: Normalized sRGB value in [0, 1] (or [0, 255] if input_is_255=True).
              Can be a Python scalar float/int or NumPy array of arbitrary shape.
        input_is_255: If True, inputs are scaled by 1/255.0 to normalize into [0, 1].
        clamp_inputs: If True, input values outside [0, 1] are clamped with finite validation.
                      If False, out-of-range inputs raise a ValueError.

    Returns:
        Linear relative luminance in range [0.0, 1.0] (matching input scalar or array type).
    """
    is_scalar = isinstance(srgb, (int, float, np.floating, np.integer))
    arr = np.array(srgb, dtype=np.float64)

    if not np.all(np.isfinite(arr)):
        raise ValueError("Input sRGB contains NaN or Infinite values.")

    if input_is_255:
        arr = arr / 255.0

    if clamp_inputs:
        arr = np.clip(arr, 0.0, 1.0)
    else:
        if np.any(arr < 0.0) or np.any(arr > 1.0):
            raise ValueError(
                f"Input sRGB values must be in [0.0, 1.0], found min={np.min(arr)}, max={np.max(arr)}"
            )

    # Piecewise IEC 61966-2-1 conversion
    linear = np.where(
        arr <= SRGB_LINEAR_THRESHOLD,
        arr / SRGB_LINEAR_SLOPE,
        ((arr + SRGB_OFFSET) / SRGB_SCALE) ** SRGB_EXPONENT,
    )

    if is_scalar:
        return float(linear.item())
    return linear


def linear_to_srgb(
    linear: Union[float, int, np.ndarray],
    output_as_255: bool = False,
    clamp_inputs: bool = True,
) -> Union[float, np.ndarray]:
    """
    Convert linear-light relative luminance values into non-linear sRGB code values.

    Formula (IEC 61966-2-1):
        For linear L in [0.0, 1.0]:
        S = 12.92 * L                             if L <= 0.0031308
        S = 1.055 * (L ** (1 / 2.4)) - 0.055      if L > 0.0031308

    Args:
        linear: Linear-light relative luminance in [0, 1].
                Can be a scalar float/int or NumPy array of arbitrary shape.
        output_as_255: If True, output is scaled to [0, 255] and rounded to uint8-compatible values.
        clamp_inputs: If True, input values outside [0, 1] are clamped with finite validation.
                      If False, out-of-range inputs raise a ValueError.

    Returns:
        sRGB code value in range [0.0, 1.0] (or [0.0, 255.0] if output_as_255=True).
    """
    is_scalar = isinstance(linear, (int, float, np.floating, np.integer))
    arr = np.array(linear, dtype=np.float64)

    if not np.all(np.isfinite(arr)):
        raise ValueError("Input linear luminance contains NaN or Infinite values.")

    if clamp_inputs:
        arr = np.clip(arr, 0.0, 1.0)
    else:
        if np.any(arr < 0.0) or np.any(arr > 1.0):
            raise ValueError(
                f"Input linear values must be in [0.0, 1.0], found min={np.min(arr)}, max={np.max(arr)}"
            )

    # Piecewise IEC 61966-2-1 conversion
    srgb = np.where(
        arr <= LINEAR_SRGB_THRESHOLD,
        arr * SRGB_LINEAR_SLOPE,
        SRGB_SCALE * (arr ** (1.0 / SRGB_EXPONENT)) - SRGB_OFFSET,
    )

    if output_as_255:
        srgb = np.clip(srgb * 255.0, 0.0, 255.0)

    if is_scalar:
        return float(srgb.item())
    return srgb


def verify_photometric_roundtrip(tolerance: float = 1e-7) -> Tuple[bool, float]:
    """
    Verify mathematical round-trip accuracy S -> L -> S across 10,000 test points in [0, 1].

    Returns:
        (is_valid, max_absolute_error)
    """
    s_test = np.linspace(0.0, 1.0, 10000, dtype=np.float64)
    l_test = srgb_to_linear(s_test)
    s_recon = linear_to_srgb(l_test)
    max_err = float(np.max(np.abs(s_test - s_recon)))
    return (max_err < tolerance, max_err)
