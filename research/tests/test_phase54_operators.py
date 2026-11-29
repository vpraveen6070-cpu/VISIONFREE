"""
test_phase54_operators.py — Unit tests for Forward and Adjoint Optical Blur Operators.
Part of VISIONFREE Phase 5.4: Inverse Optical Pre-Compensation Engine.
"""

from __future__ import annotations

import numpy as np
import pytest

from visionfree_research.simulation.inverse_operators import (
    ForwardBlurOperator,
    discrete_gradient,
    discrete_laplacian,
    verify_gradient_adjoint,
)


class TestForwardAndAdjointOperators:
    """Rigorous mathematical verification of linear forward and adjoint operators."""

    @pytest.fixture
    def test_kernel(self) -> np.ndarray:
        """Create a non-symmetric 5x5 test blur kernel."""
        rng = np.random.default_rng(12345)
        k = rng.uniform(0.1, 1.0, size=(5, 5))
        return k / np.sum(k)

    @pytest.fixture
    def identity_kernel(self) -> np.ndarray:
        """Create a 3x3 identity delta kernel."""
        k = np.zeros((3, 3), dtype=np.float64)
        k[1, 1] = 1.0
        return k

    def test_adjoint_dot_product_identity_symmetric(self, test_kernel: np.ndarray) -> None:
        """Verify <H(U), V> == <U, H*(V)> for 'symmetric' boundary mode."""
        op = ForwardBlurOperator(kernel=test_kernel, boundary_mode="symmetric")
        is_valid, abs_err, rel_err = op.verify_adjoint(shape=(36, 40), method="direct", tol=1e-12)
        assert is_valid, f"Symmetric direct adjoint failed: abs={abs_err:.3e}, rel={rel_err:.3e}"

        is_valid_fft, abs_err_fft, rel_err_fft = op.verify_adjoint(shape=(36, 40), method="fft", tol=1e-12)
        assert is_valid_fft, f"Symmetric FFT adjoint failed: abs={abs_err_fft:.3e}, rel={rel_err_fft:.3e}"

    def test_adjoint_dot_product_identity_reflect(self, test_kernel: np.ndarray) -> None:
        """Verify <H(U), V> == <U, H*(V)> for 'reflect' boundary mode."""
        op = ForwardBlurOperator(kernel=test_kernel, boundary_mode="reflect")
        is_valid, abs_err, rel_err = op.verify_adjoint(shape=(36, 40), method="direct", tol=1e-12)
        assert is_valid, f"Reflect direct adjoint failed: abs={abs_err:.3e}, rel={rel_err:.3e}"

        is_valid_fft, abs_err_fft, rel_err_fft = op.verify_adjoint(shape=(36, 40), method="fft", tol=1e-12)
        assert is_valid_fft, f"Reflect FFT adjoint failed: abs={abs_err_fft:.3e}, rel={rel_err_fft:.3e}"

    def test_adjoint_dot_product_identity_constant(self, test_kernel: np.ndarray) -> None:
        """Verify <H(U), V> == <U, H*(V)> for 'constant' zero-boundary mode."""
        op = ForwardBlurOperator(kernel=test_kernel, boundary_mode="constant", cval=0.0)
        is_valid, abs_err, rel_err = op.verify_adjoint(shape=(36, 40), method="direct", tol=1e-12)
        assert is_valid, f"Constant direct adjoint failed: abs={abs_err:.3e}, rel={rel_err:.3e}"

        is_valid_fft, abs_err_fft, rel_err_fft = op.verify_adjoint(shape=(36, 40), method="fft", tol=1e-12)
        assert is_valid_fft, f"Constant FFT adjoint failed: abs={abs_err_fft:.3e}, rel={rel_err_fft:.3e}"

    def test_identity_kernel_preserves_image(self, identity_kernel: np.ndarray) -> None:
        """An identity impulse kernel should act as the identity operator."""
        op = ForwardBlurOperator(kernel=identity_kernel, boundary_mode="symmetric")
        rng = np.random.default_rng(42)
        u = rng.uniform(0.0, 1.0, size=(24, 24))

        hu = op.forward(u)
        np.testing.assert_allclose(hu, u, atol=1e-14)

        ht_u = op.adjoint(u)
        np.testing.assert_allclose(ht_u, u, atol=1e-14)

    def test_uniform_image_invariance_symmetric(self, test_kernel: np.ndarray) -> None:
        """Uniform image should remain constant under forward blur with symmetric padding."""
        op = ForwardBlurOperator(kernel=test_kernel, boundary_mode="symmetric")
        u = np.full((32, 32), 0.75, dtype=np.float64)
        hu = op.forward(u)
        np.testing.assert_allclose(hu, 0.75, atol=1e-12)

    def test_multi_channel_support(self, test_kernel: np.ndarray) -> None:
        """Verify operator correctly handles 3D multi-channel arrays."""
        op = ForwardBlurOperator(kernel=test_kernel, boundary_mode="symmetric")
        rng = np.random.default_rng(99)
        u_rgb = rng.standard_normal((20, 20, 3))
        v_rgb = rng.standard_normal((20, 20, 3))

        hu = op.forward(u_rgb)
        assert hu.shape == (20, 20, 3)

        htv = op.adjoint(v_rgb)
        assert htv.shape == (20, 20, 3)

        dot1 = float(np.sum(hu * v_rgb))
        dot2 = float(np.sum(u_rgb * htv))
        rel_err = abs(dot1 - dot2) / max(abs(dot1), abs(dot2))
        assert rel_err < 1e-12

    def test_discrete_gradient_and_divergence_adjoint(self) -> None:
        """Verify <nabla U, G> == <U, discrete_divergence_adjoint(G)>."""
        is_valid, abs_err, rel_err = verify_gradient_adjoint(shape=(30, 35), tol=1e-12)
        assert is_valid, f"Gradient adjoint verification failed: abs={abs_err}, rel={rel_err}"

    def test_laplacian_properties(self) -> None:
        """Verify discrete Laplacian L(U) = nabla* nabla U satisfies ||nabla U||^2 == <U, L(U)>."""
        rng = np.random.default_rng(77)
        u = rng.standard_normal((25, 25))

        gx, gy = discrete_gradient(u)
        grad_norm_sq = float(np.sum(gx ** 2 + gy ** 2))

        lap = discrete_laplacian(u)
        inner = float(np.sum(u * lap))

        np.testing.assert_allclose(grad_norm_sq, inner, rtol=1e-12)

    def test_invalid_parameters_raise(self) -> None:
        """Operator must reject invalid kernel shapes, infinite values, or bad modes."""
        with pytest.raises(ValueError, match="must be 2D"):
            ForwardBlurOperator(np.ones(5))

        with pytest.raises(ValueError, match="odd dimensions"):
            ForwardBlurOperator(np.ones((4, 4)))

        with pytest.raises(ValueError, match="NaN or Infinite"):
            k = np.ones((3, 3))
            k[0, 0] = np.nan
            ForwardBlurOperator(k)

        with pytest.raises(ValueError, match="boundary_mode"):
            ForwardBlurOperator(np.ones((3, 3)) / 9.0, boundary_mode="unsupported")
