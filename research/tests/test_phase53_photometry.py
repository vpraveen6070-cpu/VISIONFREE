"""
test_phase53_photometry.py — Unit Tests for IEC 61966-2-1 Photometric Conversion Engine
Part of VISIONFREE Phase 5.3: Forward Optical Blur Simulation Engine.

Verifies:
1. Exact piecewise boundary thresholds and continuity.
2. Endpoint preservation (0.0 -> 0.0, 1.0 -> 1.0).
3. Exact known analytical intermediate values.
4. Numerical round-trip invertibility (|S - f^-1(f(S))| < 1e-7).
5. Scalar, 1D, 2D, and 3D array handling.
6. Clamping and error handling for out-of-range, NaN, and Inf inputs.
"""

from __future__ import annotations

import math
import numpy as np
import pytest

from visionfree_research.simulation.photometry import (
    srgb_to_linear,
    linear_to_srgb,
    verify_photometric_roundtrip,
    SRGB_LINEAR_THRESHOLD,
    LINEAR_SRGB_THRESHOLD,
    SRGB_LINEAR_SLOPE,
    SRGB_EXPONENT,
    SRGB_OFFSET,
    SRGB_SCALE,
)


class TestPhotometryIEC6196621:
    """Test suite validating strict adherence to IEC 61966-2-1 transfer functions."""

    def test_piecewise_threshold_constants(self) -> None:
        """Verify the exact IEC 61966-2-1 standard threshold and exponent constants."""
        assert math.isclose(SRGB_LINEAR_THRESHOLD, 0.04045, abs_tol=1e-7)
        assert math.isclose(LINEAR_SRGB_THRESHOLD, 0.0031308, abs_tol=1e-7)
        assert math.isclose(SRGB_LINEAR_SLOPE, 12.92, abs_tol=1e-7)
        assert math.isclose(SRGB_EXPONENT, 2.4, abs_tol=1e-7)
        assert math.isclose(SRGB_OFFSET, 0.055, abs_tol=1e-7)
        assert math.isclose(SRGB_SCALE, 1.055, abs_tol=1e-7)

    def test_endpoints_exact(self) -> None:
        """Verify that zero and unity endpoints map exactly to themselves without drift."""
        assert srgb_to_linear(0.0) == 0.0
        assert math.isclose(srgb_to_linear(1.0), 1.0, abs_tol=1e-14)
        assert linear_to_srgb(0.0) == 0.0
        assert math.isclose(linear_to_srgb(1.0), 1.0, abs_tol=1e-14)

    def test_forward_linear_threshold_continuity(self) -> None:
        """Verify continuity of sRGB -> Linear across S = 0.04045."""
        eps = 1e-8
        s_below = SRGB_LINEAR_THRESHOLD - eps
        s_at = SRGB_LINEAR_THRESHOLD
        s_above = SRGB_LINEAR_THRESHOLD + eps

        l_below = srgb_to_linear(s_below)
        l_at = srgb_to_linear(s_at)
        l_above = srgb_to_linear(s_above)

        # The function must be continuous across the junction
        assert math.isclose(l_below, l_at, abs_tol=1e-6)
        assert math.isclose(l_at, l_above, abs_tol=1e-6)
        # Expected value: 0.04045 / 12.92 ~= 0.003130805
        assert math.isclose(l_at, 0.04045 / 12.92, abs_tol=1e-7)

    def test_inverse_linear_threshold_continuity(self) -> None:
        """Verify continuity of Linear -> sRGB across L = 0.0031308."""
        eps = 1e-8
        l_below = LINEAR_SRGB_THRESHOLD - eps
        l_at = LINEAR_SRGB_THRESHOLD
        l_above = LINEAR_SRGB_THRESHOLD + eps

        s_below = linear_to_srgb(l_below)
        s_at = linear_to_srgb(l_at)
        s_above = linear_to_srgb(l_above)

        assert math.isclose(s_below, s_at, abs_tol=1e-6)
        assert math.isclose(s_at, s_above, abs_tol=1e-6)
        # Expected value: 12.92 * 0.0031308 ~= 0.040449936
        assert math.isclose(s_at, 12.92 * 0.0031308, abs_tol=1e-6)

    def test_known_analytical_value(self) -> None:
        """
        Verify known analytical intermediate value:
        For S = 0.5:
        L = ((0.5 + 0.055) / 1.055) ** 2.4 ~= 0.21404114048223255
        """
        s_val = 0.5
        expected_l = ((s_val + 0.055) / 1.055) ** 2.4
        computed_l = srgb_to_linear(s_val)
        assert math.isclose(computed_l, expected_l, rel_tol=1e-12)

        # Invert back to sRGB
        inverted_s = linear_to_srgb(computed_l)
        assert math.isclose(inverted_s, s_val, rel_tol=1e-9)

    def test_photometric_roundtrip_rigorous(self) -> None:
        """Verify round-trip accuracy S -> L -> S over 10,000 points spanning [0.0, 1.0]."""
        success, max_err = verify_photometric_roundtrip(tolerance=1e-7)
        assert success, f"Round-trip failed with max error {max_err}"
        assert max_err < 1e-7

    def test_shape_preservation(self) -> None:
        """Verify scalar, 1D, 2D, and 3D (H, W, 3) arrays retain exact shape and type."""
        # Scalar float
        assert isinstance(srgb_to_linear(0.7), float)
        assert isinstance(linear_to_srgb(0.7), float)

        # 1D array
        arr_1d = np.linspace(0.0, 1.0, 50)
        lin_1d = srgb_to_linear(arr_1d)
        assert isinstance(lin_1d, np.ndarray)
        assert lin_1d.shape == (50,)

        # 2D array (H, W)
        arr_2d = np.ones((64, 64), dtype=np.float64) * 0.5
        lin_2d = srgb_to_linear(arr_2d)
        assert lin_2d.shape == (64, 64)

        # 3D array (H, W, 3)
        arr_3d = np.zeros((32, 48, 3), dtype=np.float64)
        arr_3d[..., 0] = 0.2
        arr_3d[..., 1] = 0.5
        arr_3d[..., 2] = 0.8
        lin_3d = srgb_to_linear(arr_3d)
        assert lin_3d.shape == (32, 48, 3)

    def test_uint8_scaling_flags(self) -> None:
        """Verify input_is_255 and output_as_255 options."""
        # input_is_255
        lin = srgb_to_linear(128, input_is_255=True)
        expected = srgb_to_linear(128.0 / 255.0)
        assert math.isclose(lin, expected, rel_tol=1e-12)

        # output_as_255
        srgb_255 = linear_to_srgb(expected, output_as_255=True)
        assert math.isclose(srgb_255, 128.0, rel_tol=1e-6)

    def test_invalid_and_out_of_range_handling(self) -> None:
        """Verify clamping vs. exception behavior for out-of-range, NaN, and Inf."""
        # NaN must raise ValueError
        with pytest.raises(ValueError, match="NaN or Infinite"):
            srgb_to_linear(np.array([0.5, float("nan")]))
        with pytest.raises(ValueError, match="NaN or Infinite"):
            linear_to_srgb(float("inf"))

        # Out-of-bounds with clamp_inputs=False must raise ValueError
        with pytest.raises(ValueError, match="must be in"):
            srgb_to_linear(-0.01, clamp_inputs=False)
        with pytest.raises(ValueError, match="must be in"):
            srgb_to_linear(1.01, clamp_inputs=False)
        with pytest.raises(ValueError, match="must be in"):
            linear_to_srgb(-0.01, clamp_inputs=False)
        with pytest.raises(ValueError, match="must be in"):
            linear_to_srgb(1.05, clamp_inputs=False)

        # Out-of-bounds with clamp_inputs=True (default) clamps cleanly
        assert srgb_to_linear(-0.5, clamp_inputs=True) == 0.0
        assert math.isclose(srgb_to_linear(1.5, clamp_inputs=True), 1.0, abs_tol=1e-12)
        assert linear_to_srgb(-0.5, clamp_inputs=True) == 0.0
        assert math.isclose(linear_to_srgb(1.5, clamp_inputs=True), 1.0, abs_tol=1e-12)
