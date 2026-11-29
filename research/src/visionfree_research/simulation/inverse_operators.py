"""
Inverse optical convolution operators and adjoint transformations for VISIONFREE Phase 5.4.

Provides exact forward and adjoint operators for optical blur simulation, verifying:
    <H_linear(U), V> = <U, H*(V)>
to machine precision across 'symmetric', 'reflect', and 'constant' boundary modes.

Boundary & Linearity Conventions:
    - 'symmetric' and 'reflect': The padding operator P is strictly linear, so H(U) = C(P(U))
      is linear and H*(V) = P*(C*(V)) is its exact linear adjoint.
    - 'constant' with cval == 0.0: Zero-padding is strictly linear, so H(U) = H_0(U) is linear.
    - 'constant' with cval != 0.0: Exterior constant fill makes H(U) = H_0(U) + b(cval)
      an AFFINE operator, where H_0(U) is the zero-padded linear operator and b(cval) = H(0)
      is the constant background bias at the boundaries. The optimization derivative and
      adjoint apply strictly to the linear component H_0 and its adjoint H_0*.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
from scipy import fft as sp_fft
from scipy.signal import convolve2d


class ForwardBlurOperator:
    """
    Forward optical blur operator H and its exact mathematical linear adjoint H*.

    For an input image U in R^(H x W) and discrete paraxial retinal blur kernel K in R^(Kh x Kw):
        H(U) = H_linear(U) + boundary_bias
    where H_linear(U) = C(P_0(U)) for constant mode (or C(P(U)) for symmetric/reflect),
    C is valid 2D convolution, and P is boundary extension.

    By adjoint composition:
        H*(V) = P_0*(C*(V))
    where C*(V) is full 2D convolution with the reversed kernel K_rev = K[::-1, ::-1],
    and P_0* folds mirrored/padded samples back into the interior (H, W) coordinates.
    """

    def __init__(
        self,
        kernel: np.ndarray,
        boundary_mode: str = "symmetric",
        cval: float = 0.0,
    ) -> None:
        """
        Initialize the forward blur operator.

        Args:
            kernel: 2D numpy array with odd dimensions representing the retinal PSF kernel.
            boundary_mode: Boundary extension mode: 'symmetric', 'reflect', or 'constant'.
            cval: Exterior fill value for 'constant' mode (default 0.0 for purely linear operator).
        """
        kern_arr = np.asarray(kernel, dtype=np.float64)
        if kern_arr.ndim != 2:
            raise ValueError(f"Kernel must be 2D, got ndim={kern_arr.ndim}")
        if kern_arr.shape[0] % 2 == 0 or kern_arr.shape[1] % 2 == 0:
            raise ValueError(
                f"Kernel must have odd dimensions along both axes, got shape={kern_arr.shape}"
            )
        if not np.all(np.isfinite(kern_arr)):
            raise ValueError("Kernel contains NaN or Infinite values.")

        k_sum = float(np.sum(kern_arr))
        if not math.isclose(k_sum, 1.0, abs_tol=1e-6):
            if k_sum <= 0.0 or not math.isfinite(k_sum):
                raise ValueError(f"Kernel sum must be strictly positive and finite, got {k_sum}")
            self.kernel = kern_arr / k_sum
        else:
            self.kernel = kern_arr.copy()

        self.boundary_mode = boundary_mode.lower()
        if self.boundary_mode not in ("symmetric", "reflect", "constant"):
            raise ValueError(
                f"boundary_mode must be 'symmetric', 'reflect', or 'constant', got '{boundary_mode}'"
            )

        self.cval = float(cval)
        self.kh, self.kw = self.kernel.shape
        self.pad_h = self.kh // 2
        self.pad_w = self.kw // 2
        self.kernel_reversed = self.kernel[::-1, ::-1].copy()

        self._cached_spectral_norms: Dict[Tuple[int, int], float] = {}
        self._cached_rfft_kernels: Dict[Tuple[int, int], Tuple[Tuple[int, int], np.ndarray, np.ndarray]] = {}
        self._cached_biases: Dict[Tuple[int, int, str], np.ndarray] = {}

    @property
    def is_affine(self) -> bool:
        """True if boundary_mode == 'constant' with nonzero cval (affine rather than purely linear)."""
        return self.boundary_mode == "constant" and not math.isclose(self.cval, 0.0, abs_tol=1e-15)

    def _get_fft_plan(self, h: int, w: int) -> Tuple[Tuple[int, int], np.ndarray, np.ndarray]:
        """Cache fast-length RFFT2 transforms of forward and reversed kernels for (h, w) inputs."""
        key = (h, w)
        if key not in self._cached_rfft_kernels:
            # Padded input shape is (h + 2*pad_h, w + 2*pad_w); full shape for forward & adjoint:
            # forward full output: (h + 2*pad_h + kh - 1, w + 2*pad_w + kw - 1)
            # adjoint full output: (h + kh - 1, w + kw - 1), wait let's cache separately cleanly by input shape
            fh = sp_fft.next_fast_len(h + 2 * self.pad_h + self.kh - 1, real=True)
            fw = sp_fft.next_fast_len(w + 2 * self.pad_w + self.kw - 1, real=True)
            fshape = (fh, fw)
            k_fwd_fft = sp_fft.rfft2(self.kernel, s=fshape)
            k_adj_fft = sp_fft.rfft2(self.kernel_reversed, s=fshape)
            self._cached_rfft_kernels[key] = (fshape, k_fwd_fft, k_adj_fft)
        return self._cached_rfft_kernels[key]

    def _choose_method(self, h: int, w: int, method: str) -> str:
        """Select direct or FFT convolution."""
        m = method.lower()
        if m not in ("auto", "fft", "direct"):
            raise ValueError(f"method must be 'auto', 'fft', or 'direct', got '{method}'")
        if m == "auto":
            return "direct" if (h * w * self.kh * self.kw) < 500000 else "fft"
        return m

    def spectral_norm(self, shape: Tuple[int, int] = (48, 48), num_iters: int = 20) -> float:
        """
        Estimate the spectral norm ||H_linear* H_linear||_2 via power iteration.

        Operates strictly on the linear component H_linear (even when cval != 0.0).
        Caches per 2D shape tuple.

        For zero-padding, ||H_0* H_0||_2 <= 1.0.
        For symmetric and reflect padding, boundary sample repetition can cause
        ||H* H||_2 to slightly exceed 1.0 (typically 1.01 - 1.21).
        """
        shape_2d = (int(shape[0]), int(shape[1]))
        if shape_2d in self._cached_spectral_norms:
            return self._cached_spectral_norms[shape_2d]

        rng = np.random.default_rng(42)
        u = rng.standard_normal(shape_2d)
        u /= max(float(np.linalg.norm(u)), 1e-15)

        for _ in range(num_iters):
            htu = self.adjoint(self.forward_linear(u))
            nrm = float(np.linalg.norm(htu))
            if nrm < 1e-12:
                self._cached_spectral_norms[shape_2d] = 1.0
                return 1.0
            u = htu / nrm

        norm_sq = float(np.sum(u * self.adjoint(self.forward_linear(u))))
        # Guard with slight safety floor >= 1.0 for numerical safety unless bounded below
        est = max(norm_sq, 1.0)
        self._cached_spectral_norms[shape_2d] = est
        return est

    def _pad_channel_linear(self, img: np.ndarray) -> np.ndarray:
        """Apply purely linear boundary extension (cval=0.0 in constant mode)."""
        if self.boundary_mode == "symmetric":
            return np.pad(img, ((self.pad_h, self.pad_h), (self.pad_w, self.pad_w)), mode="symmetric")
        elif self.boundary_mode == "reflect":
            return np.pad(img, ((self.pad_h, self.pad_h), (self.pad_w, self.pad_w)), mode="reflect")
        else:  # "constant" linear component uses cval = 0.0
            return np.pad(
                img,
                ((self.pad_h, self.pad_h), (self.pad_w, self.pad_w)),
                mode="constant",
                constant_values=0.0,
            )

    def _pad_channel_affine(self, img: np.ndarray) -> np.ndarray:
        """Apply full boundary extension including non-zero cval when constant mode is used."""
        if self.boundary_mode != "constant" or not self.is_affine:
            return self._pad_channel_linear(img)
        return np.pad(
            img,
            ((self.pad_h, self.pad_h), (self.pad_w, self.pad_w)),
            mode="constant",
            constant_values=self.cval,
        )

    @staticmethod
    def _fold_1d(arr: np.ndarray, n: int, pad: int, mode: str, axis: int) -> np.ndarray:
        """Exact vectorized adjoint of 1D symmetric/reflect padding along one axis."""
        if pad == 0:
            return arr
        if pad > n:
            # General fallback when kernel half-width exceeds image dimension
            idx = np.pad(np.arange(n), pad, mode=mode)
            out_shape = list(arr.shape)
            out_shape[axis] = n
            out = np.zeros(out_shape, dtype=np.float64)
            slices = [slice(None)] * arr.ndim
            slices[axis] = idx
            np.add.at(out, tuple(slices), arr)
            return out

        sl_center = [slice(None)] * arr.ndim
        sl_center[axis] = slice(pad, pad + n)
        out = arr[tuple(sl_center)].copy()

        if mode == "symmetric":
            sl_l_src = [slice(None)] * arr.ndim
            sl_l_src[axis] = slice(pad - 1, None, -1)
            sl_l_dst = [slice(None)] * arr.ndim
            sl_l_dst[axis] = slice(0, pad)
            out[tuple(sl_l_dst)] += arr[tuple(sl_l_src)]

            sl_r_src = [slice(None)] * arr.ndim
            sl_r_src[axis] = slice(pad + n + pad - 1, pad + n - 1, -1)
            sl_r_dst = [slice(None)] * arr.ndim
            sl_r_dst[axis] = slice(n - pad, n)
            out[tuple(sl_r_dst)] += arr[tuple(sl_r_src)]
        else:  # "reflect"
            sl_l_src = [slice(None)] * arr.ndim
            sl_l_src[axis] = slice(pad - 1, None, -1)
            sl_l_dst = [slice(None)] * arr.ndim
            sl_l_dst[axis] = slice(1, pad + 1)
            out[tuple(sl_l_dst)] += arr[tuple(sl_l_src)]

            sl_r_src = [slice(None)] * arr.ndim
            sl_r_src[axis] = slice(pad + n + pad - 1, pad + n - 1, -1)
            sl_r_dst = [slice(None)] * arr.ndim
            sl_r_dst[axis] = slice(n - pad - 1, n - 1)
            out[tuple(sl_r_dst)] += arr[tuple(sl_r_src)]

        return out

    def _fold_adjoint_padding(self, full_conv: np.ndarray, h: int, w: int) -> np.ndarray:
        """
        Apply the exact adjoint of the linear padding operator P_0*(A).

        Folds full-convolution boundary values back into the (H, W) coordinate domain.
        """
        if self.boundary_mode == "constant":
            return full_conv[self.pad_h : self.pad_h + h, self.pad_w : self.pad_w + w].copy()

        mode = "symmetric" if self.boundary_mode == "symmetric" else "reflect"
        step1 = self._fold_1d(full_conv, w, self.pad_w, mode, axis=1)
        return self._fold_1d(step1, h, self.pad_h, mode, axis=0)

    def _convolve_valid_2d(self, padded: np.ndarray, h: int, w: int, chosen_method: str) -> np.ndarray:
        """Execute valid 2D convolution on a pre-padded 2D array."""
        if chosen_method == "direct":
            return convolve2d(padded, self.kernel, mode="valid")
        fshape, k_fwd_fft, _ = self._get_fft_plan(h, w)
        out_full = sp_fft.irfft2(sp_fft.rfft2(padded, s=fshape) * k_fwd_fft, s=fshape)
        return out_full[self.kh - 1 : self.kh - 1 + h, self.kw - 1 : self.kw - 1 + w].copy()

    def _convolve_full_adjoint_2d(self, ch: np.ndarray, h: int, w: int, chosen_method: str) -> np.ndarray:
        """Execute full 2D convolution with reversed kernel for the adjoint."""
        if chosen_method == "direct":
            return convolve2d(ch, self.kernel_reversed, mode="full")
        fshape, _, k_adj_fft = self._get_fft_plan(h, w)
        out_full = sp_fft.irfft2(sp_fft.rfft2(ch, s=fshape) * k_adj_fft, s=fshape)
        return out_full[: h + self.kh - 1, : w + self.kw - 1].copy()

    def boundary_bias(self, shape: Tuple[int, ...], method: str = "auto") -> np.ndarray:
        """
        Compute the affine exterior constant background offset H(0) for shape.

        Returns an all-zeros array for 'symmetric', 'reflect', or 'constant' with cval == 0.0.
        """
        h, w = int(shape[0]), int(shape[1])
        if not self.is_affine:
            return np.zeros(shape, dtype=np.float64)

        chosen_method = self._choose_method(h, w, method)
        key = (h, w, chosen_method)
        if key not in self._cached_biases:
            zeros_pad = self._pad_channel_affine(np.zeros((h, w), dtype=np.float64))
            bias_2d = self._convolve_valid_2d(zeros_pad, h, w, chosen_method)
            self._cached_biases[key] = bias_2d

        bias_2d = self._cached_biases[key]
        if len(shape) == 2:
            return bias_2d.copy()
        return np.repeat(bias_2d[:, :, None], shape[2], axis=2)

    def forward_linear(self, u: np.ndarray, method: str = "auto") -> np.ndarray:
        """
        Evaluate strictly the LINEAR forward blur component H_0(U).

        For 'symmetric', 'reflect', and 'constant' (cval=0.0), this is identical to forward(U).
        For 'constant' with cval != 0.0, this omits the exterior affine offset H(0).
        """
        u_arr = np.asarray(u, dtype=np.float64)
        is_2d = u_arr.ndim == 2
        if not is_2d and u_arr.ndim != 3:
            raise ValueError(f"Input must be 2D or 3D array, got ndim={u_arr.ndim}")

        h, w = u_arr.shape[:2]
        chosen_method = self._choose_method(h, w, method)

        def _fwd_2d(ch: np.ndarray) -> np.ndarray:
            padded = self._pad_channel_linear(ch)
            return self._convolve_valid_2d(padded, h, w, chosen_method)

        if is_2d:
            return _fwd_2d(u_arr)
        channels = [_fwd_2d(u_arr[:, :, c]) for c in range(u_arr.shape[2])]
        return np.stack(channels, axis=-1)

    def forward(self, u: np.ndarray, method: str = "auto") -> np.ndarray:
        """
        Evaluate the forward blur operator H(U) = H_linear(U) + boundary_bias(U.shape).

        Matches Phase 5.3 convolve_linear_image(..., clamp_output=False) identically across
        all boundary modes including affine non-zero constant surrounds.
        """
        u_arr = np.asarray(u, dtype=np.float64)
        is_2d = u_arr.ndim == 2
        if not is_2d and u_arr.ndim != 3:
            raise ValueError(f"Input must be 2D or 3D array, got ndim={u_arr.ndim}")

        h, w = u_arr.shape[:2]
        chosen_method = self._choose_method(h, w, method)

        if not self.is_affine:
            return self.forward_linear(u_arr, method=chosen_method)

        def _fwd_aff_2d(ch: np.ndarray) -> np.ndarray:
            padded = self._pad_channel_affine(ch)
            return self._convolve_valid_2d(padded, h, w, chosen_method)

        if is_2d:
            return _fwd_aff_2d(u_arr)
        channels = [_fwd_aff_2d(u_arr[:, :, c]) for c in range(u_arr.shape[2])]
        return np.stack(channels, axis=-1)

    def adjoint(self, v: np.ndarray, method: str = "auto") -> np.ndarray:
        """
        Evaluate the exact mathematical linear adjoint operator H*(V).

        Satisfies <H_linear(U), V> == <U, H*(V)> and <H(U) - H(0), V> == <U, H*(V)>.
        """
        v_arr = np.asarray(v, dtype=np.float64)
        is_2d = v_arr.ndim == 2
        if not is_2d and v_arr.ndim != 3:
            raise ValueError(f"Input must be 2D or 3D array, got ndim={v_arr.ndim}")

        h, w = v_arr.shape[:2]
        chosen_method = self._choose_method(h, w, method)

        def _adj_2d(ch: np.ndarray) -> np.ndarray:
            full_conv = self._convolve_full_adjoint_2d(ch, h, w, chosen_method)
            return self._fold_adjoint_padding(full_conv, h, w)

        if is_2d:
            return _adj_2d(v_arr)
        channels = [_adj_2d(v_arr[:, :, c]) for c in range(v_arr.shape[2])]
        return np.stack(channels, axis=-1)

    def verify_adjoint(
        self,
        shape: Tuple[int, int] = (48, 48),
        method: str = "auto",
        rng: Optional[np.random.Generator] = None,
        tol: float = 1e-12,
    ) -> Tuple[bool, float, float]:
        """
        Verify the adjoint dot-product identity <H_linear(U), V> == <U, H*(V)>
        and affine decomposition <H(U) - H(0), V> == <U, H*(V)>.

        Returns:
            (is_valid, absolute_difference, relative_difference)
        """
        if rng is None:
            rng = np.random.default_rng(42)

        u = rng.standard_normal(shape)
        v = rng.standard_normal(shape)

        # Evaluate linear component via H(U) - H(0) so both forward & bias paths are tested
        hu_linear = self.forward(u, method=method) - self.boundary_bias(shape, method=method)
        htv = self.adjoint(v, method=method)

        inner_hu_v = float(np.sum(hu_linear * v))
        inner_u_htv = float(np.sum(u * htv))

        abs_diff = abs(inner_hu_v - inner_u_htv)
        denom = max(abs(inner_hu_v), abs(inner_u_htv), 1e-15)
        rel_diff = abs_diff / denom

        is_valid = bool(rel_diff < tol)
        return is_valid, abs_diff, rel_diff


# ---------------------------------------------------------------------------
# Discrete Differential Operators and Exact Adjoints
# ---------------------------------------------------------------------------


def discrete_gradient(u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute forward discrete spatial gradients with Neumann boundary conditions.

    Gx[i, j] = U[i, j+1] - U[i, j]  for j < W - 1; 0 at j = W - 1
    Gy[i, j] = U[i+1, j] - U[i, j]  for i < H - 1; 0 at i = H - 1
    """
    gx = np.zeros_like(u)
    gy = np.zeros_like(u)
    gx[:, :-1] = u[:, 1:] - u[:, :-1]
    gy[:-1, :] = u[1:, :] - u[:-1, :]
    return gx, gy


def discrete_divergence_adjoint(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """
    Compute the exact adjoint of the discrete forward gradient operator.

    Satisfies: <nabla U, (Gx, Gy)> == <U, discrete_divergence_adjoint(Gx, Gy)>.
    """
    h, w = gx.shape
    adj_x = np.zeros_like(gx)
    if w >= 2:
        adj_x[:, 0] = -gx[:, 0]
        if w > 2:
            adj_x[:, 1:-1] = gx[:, :-2] - gx[:, 1:-1]
        adj_x[:, -1] = gx[:, -2]

    adj_y = np.zeros_like(gy)
    if h >= 2:
        adj_y[0, :] = -gy[0, :]
        if h > 2:
            adj_y[1:-1, :] = gy[:-2, :] - gy[1:-1, :]
        adj_y[-1, :] = gy[-2, :]

    return adj_x + adj_y


def discrete_laplacian(u: np.ndarray) -> np.ndarray:
    """
    Compute discrete negative Laplacian L(U) = nabla* nabla U.

    Satisfies: ||nabla U||_2^2 == <U, L(U)>.
    """
    gx, gy = discrete_gradient(u)
    return discrete_divergence_adjoint(gx, gy)


def verify_gradient_adjoint(
    shape: Tuple[int, int] = (48, 48),
    rng: Optional[np.random.Generator] = None,
    tol: float = 1e-12,
) -> Tuple[bool, float, float]:
    """Verify the adjoint identity for the discrete spatial gradient."""
    if rng is None:
        rng = np.random.default_rng(42)

    u = rng.standard_normal(shape)
    gx_test = rng.standard_normal(shape)
    gy_test = rng.standard_normal(shape)
    gx_test[:, -1] = 0.0
    gy_test[-1, :] = 0.0

    gx, gy = discrete_gradient(u)
    adj = discrete_divergence_adjoint(gx_test, gy_test)

    inner1 = float(np.sum(gx * gx_test) + np.sum(gy * gy_test))
    inner2 = float(np.sum(u * adj))

    abs_diff = abs(inner1 - inner2)
    denom = max(abs(inner1), abs(inner2), 1e-15)
    rel_diff = abs_diff / denom

    return bool(rel_diff < tol), abs_diff, rel_diff
