"""
test_phase53_convolution.py — Unit Tests for Physical Forward Image Convolution Engine
Part of VISIONFREE Phase 5.3: Forward Optical Blur Simulation Engine.

Verifies:
1. Machine-precision equivalence between direct spatial convolution and FFT convolution (< 1e-14).
2. Boundary handling: symmetric reflection ('reflect') and constant background ('constant').
3. Uniform illumination invariance: convolving a constant image preserves luminance exactly.
4. Impulse response fidelity: convolving a discrete delta function reproduces the blur kernel.
5. Exact 2D (H, W) and 3D (H, W, C) shape preservation.
6. Clipping diagnostics and out-of-range detection.
7. Strict input validation (odd kernel sizes, non-finite values, invalid modes).
"""

from __future__ import annotations

import math
import numpy as np
import pytest

from visionfree_research.simulation.convolution import (
    convolve_linear_image,
    compare_direct_vs_fft,
    verify_constant_invariance,
    ConvolutionResult,
)


@pytest.fixture
def synthetic_kernel() -> np.ndarray:
    """Create a 7x7 normalized synthetic 2D Gaussian blur kernel."""
    y, x = np.mgrid[-3:4, -3:4]
    k = np.exp(-(x**2 + y**2) / (2.0 * 1.5**2))
    return k / np.sum(k)


@pytest.fixture
def test_image_2d() -> np.ndarray:
    """Create a deterministic 32x32 test pattern with edges and gradations."""
    img = np.zeros((32, 32), dtype=np.float64)
    img[8:24, 8:24] = 0.8
    img[12:20, 12:20] = 0.2
    # Add gentle gradient
    grad = np.linspace(0.0, 0.1, 32)[:, None]
    return np.clip(img + grad, 0.0, 1.0)


@pytest.fixture
def test_image_3d() -> np.ndarray:
    """Create a deterministic 32x32x3 multi-channel linear image."""
    img = np.zeros((32, 32, 3), dtype=np.float64)
    img[..., 0] = 0.3
    img[..., 1] = 0.6
    img[..., 2] = 0.9
    img[10:22, 10:22, :] = 0.1
    return img


class TestConvolutionEngine:
    """Test suite validating 2D forward optical image convolution."""

    def test_direct_vs_fft_equivalence_symmetric(
        self, test_image_2d: np.ndarray, synthetic_kernel: np.ndarray
    ) -> None:
        """
        Verify that direct spatial convolution and FFT convolution with symmetric edge-repeating
        reflection agree to machine precision (< 1e-14).
        """
        is_close, diff_max = compare_direct_vs_fft(
            test_image_2d, synthetic_kernel, boundary_mode="symmetric"
        )
        assert is_close
        assert diff_max < 1e-14, f"Direct vs FFT symmetric max diff {diff_max} exceeded machine precision."

    def test_direct_vs_fft_equivalence_reflect(
        self, test_image_2d: np.ndarray, synthetic_kernel: np.ndarray
    ) -> None:
        """
        Verify that direct spatial convolution and FFT convolution with non-repeating reflection
        agree to machine precision (< 1e-14).
        """
        is_close, diff_max = compare_direct_vs_fft(
            test_image_2d, synthetic_kernel, boundary_mode="reflect"
        )
        assert is_close
        assert diff_max < 1e-14, f"Direct vs FFT reflect max diff {diff_max} exceeded machine precision."

    def test_direct_vs_fft_equivalence_constant(
        self, test_image_2d: np.ndarray, synthetic_kernel: np.ndarray
    ) -> None:
        """
        Verify that direct spatial convolution and FFT convolution with constant boundary
        agree to machine precision (< 1e-14).
        """
        is_close, diff_max = compare_direct_vs_fft(
            test_image_2d, synthetic_kernel, boundary_mode="constant", cval=1.0
        )
        assert is_close
        assert diff_max < 1e-14, f"Direct vs FFT constant max diff {diff_max} exceeded machine precision."

    def test_uniform_image_invariance_symmetric(self, synthetic_kernel: np.ndarray) -> None:
        """
        Verify Control F: Under symmetric repeating boundary, a uniform constant image
        I(x, y) = C must produce an output identical to C everywhere.
        """
        for cval in [0.0, 0.35, 0.72, 1.0]:
            is_inv, max_err = verify_constant_invariance(
                kernel=synthetic_kernel,
                constant_luminance=cval,
                boundary_mode="symmetric",
                grid_size=40,
            )
            assert is_inv, f"Uniform image invariance failed for symmetric cval={cval}"
            assert max_err < 1e-13

    def test_uniform_image_invariance_reflect(self, synthetic_kernel: np.ndarray) -> None:
        """
        Verify that non-repeating reflection also preserves uniform constant images.
        """
        for cval in [0.0, 0.50, 1.0]:
            is_inv, max_err = verify_constant_invariance(
                kernel=synthetic_kernel,
                constant_luminance=cval,
                boundary_mode="reflect",
                grid_size=40,
            )
            assert is_inv, f"Uniform image invariance failed for reflect cval={cval}"
            assert max_err < 1e-13

    def test_boundary_modes_distinction(
        self, test_image_2d: np.ndarray, synthetic_kernel: np.ndarray
    ) -> None:
        """
        Verify that symmetric (repeating) and reflect (non-repeating) boundary modes
        produce mathematically distinct boundary outputs on an image with border gradients.
        """
        res_symm = convolve_linear_image(test_image_2d, synthetic_kernel, boundary_mode="symmetric")
        res_refl = convolve_linear_image(test_image_2d, synthetic_kernel, boundary_mode="reflect")

        # Boundary samples must differ where gradient exists
        diff = np.max(np.abs(res_symm.convolved_image - res_refl.convolved_image))
        assert diff > 1e-5, "Symmetric and reflect boundary modes should produce distinct outputs at borders."
        # Central interior should be identical where kernel doesn't reach border
        kh, kw = synthetic_kernel.shape
        margin = max(kh, kw)
        interior_symm = res_symm.convolved_image[margin:-margin, margin:-margin]
        interior_refl = res_refl.convolved_image[margin:-margin, margin:-margin]
        assert np.allclose(interior_symm, interior_refl, atol=1e-14)

    def test_impulse_delta_response(self, synthetic_kernel: np.ndarray) -> None:
        """
        Verify Control G: Convolving a discrete Kronecker delta impulse image with a blur kernel
        must reproduce the exact blur kernel centered at the impulse location.
        """
        h, w = 31, 31
        delta_img = np.zeros((h, w), dtype=np.float64)
        cy, cx = 15, 15
        delta_img[cy, cx] = 1.0

        res = convolve_linear_image(
            image=delta_img,
            kernel=synthetic_kernel,
            boundary_mode="constant",
            cval=0.0,
        )

        kh, kw = synthetic_kernel.shape
        ky, kx = kh // 2, kw // 2

        # Extract subregion centered on the impulse
        extracted = res.convolved_image[cy - ky : cy + ky + 1, cx - kx : cx + kx + 1]

        # Region around the impulse must match the kernel exactly
        max_diff = np.max(np.abs(extracted - synthetic_kernel))
        assert max_diff < 1e-14, f"Impulse response differs from kernel by {max_diff}"

        # Outside the kernel support, values must be identically zero
        mask = np.ones((h, w), dtype=bool)
        mask[cy - ky : cy + ky + 1, cx - kx : cx + kx + 1] = False
        assert np.all(np.abs(res.convolved_image[mask]) < 1e-14)

    def test_shape_preservation_2d_and_3d(
        self,
        test_image_2d: np.ndarray,
        test_image_3d: np.ndarray,
        synthetic_kernel: np.ndarray,
    ) -> None:
        """Verify strict shape preservation for both 2D and 3D images."""
        res_2d = convolve_linear_image(test_image_2d, synthetic_kernel)
        assert res_2d.is_shape_preserved
        assert res_2d.convolved_image.shape == test_image_2d.shape

        res_3d = convolve_linear_image(test_image_3d, synthetic_kernel)
        assert res_3d.is_shape_preserved
        assert res_3d.convolved_image.shape == test_image_3d.shape

    def test_clipping_diagnostics(self, test_image_2d: np.ndarray) -> None:
        """Verify clipping diagnostics report zero clipping for well-formed linear images."""
        k = np.array([[0.0, 0.25, 0.0], [0.25, 0.0, 0.25], [0.0, 0.25, 0.0]])
        res = convolve_linear_image(test_image_2d, k)
        assert res.clipped_pixels_count == 0
        assert res.clipped_pixels_fraction == 0.0
        assert 0.0 <= res.output_min_raw <= res.output_max_raw <= 1.0

    def test_clipping_machine_epsilon_immunity(self) -> None:
        """
        Verify that floating-point rounding near 1.0 (e.g. 1.0 + 2e-16 from FFT convolution)
        does NOT falsely register as clipped pixels due to 1e-12 tolerance.
        """
        uniform_white = np.ones((20, 20), dtype=np.float64)
        k = np.ones((5, 5), dtype=np.float64) / 25.0
        res = convolve_linear_image(uniform_white, k, method="fft")
        assert res.clipped_pixels_count == 0
        assert res.clipped_pixels_fraction == 0.0

        # An array with genuine overshoot (> 1.0 + 1e-12) MUST be detected
        overshoot_img = uniform_white.copy()
        overshoot_img[10, 10] = 1.05
        res_over = convolve_linear_image(overshoot_img, k, method="fft")
        assert res_over.clipped_pixels_count > 0

    def test_invalid_parameters_rejection(self) -> None:
        """Verify validation errors for non-odd kernels, non-finite values, and invalid modes."""
        valid_img = np.ones((16, 16), dtype=np.float64)
        even_kernel = np.ones((4, 4), dtype=np.float64) / 16.0

        # Even kernel shape
        with pytest.raises(ValueError, match="odd dimensions"):
            convolve_linear_image(valid_img, even_kernel)

        # 1D kernel
        with pytest.raises(ValueError, match="Kernel must be a 2D array"):
            convolve_linear_image(valid_img, np.array([1.0, 2.0, 1.0]))

        # NaN in image
        nan_img = valid_img.copy()
        nan_img[0, 0] = float("nan")
        with pytest.raises(ValueError, match="NaN or Infinite"):
            convolve_linear_image(nan_img, np.ones((3, 3)) / 9.0)

        # Invalid boundary mode
        with pytest.raises(ValueError, match="boundary_mode"):
            convolve_linear_image(valid_img, np.ones((3, 3)) / 9.0, boundary_mode="periodic")

        # Invalid method
        with pytest.raises(ValueError, match="method"):
            convolve_linear_image(valid_img, np.ones((3, 3)) / 9.0, method="gpu")
