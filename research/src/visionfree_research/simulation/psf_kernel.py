"""
psf_kernel.py — Physical PSF-to-Image Discrete Convolution Kernel Mapping
Part of VISIONFREE Phase 5.3: Forward Optical Blur Simulation Engine.

Maps the continuous retinal Point Spread Function (PSFResult) computed in Phase 5.2
into a discrete, normalized image-space blur kernel K[u, v] defined over display pixels.

Physical Integration Principle:
-------------------------------
The Point Spread Function represents an optical intensity distribution (irradiance).
For a digital image whose pixels project onto the retina with physical cell dimensions
(Delta_x_retinal, Delta_y_retinal), each discrete kernel weight must approximate the
optical energy integrated over that pixel's physical area:

    K[u, v] = iint_{pixel cell (u, v)} PSF(x, y) dx dy

To avoid discretization artifacts (such as aliasing the central Airy core or severe defocus rings),
this module computes cell integrals using vectorized subpixel numerical quadrature:
    - Each image pixel cell is partitioned into an M x M subpixel grid (default M = 5).
    - The continuous PSF is evaluated via regular-grid 2D interpolation.
    - Subpixel values are integrated across the pixel cell area.

Kernel Geometry & Origin Conventions:
-------------------------------------
- Kernel support is strictly odd-dimensional: shape (2k + 1, 2k + 1).
- The optical axis (0.0, 0.0) meters is identically located at the central index (k, k).
- Coordinates (u, v) correspond to relative pixel shifts along the horizontal (x) and vertical (y) axes.
- All kernel weights are strictly non-negative (K[u, v] >= 0.0).

Energy Retention & Support Diagnostics:
---------------------------------------
- The kernel radius k is dynamically determined to capture a configurable fraction of the
  total optical energy (default target: 99.9% = 0.999).
- If the available PSF array boundaries truncate before reaching the target energy, the module
  flags insufficient support (`is_support_sufficient = False`) and records the exact truncated energy.
- Pre-normalization energy and discrete sum are preserved alongside the unit-normalized convolution kernel.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from visionfree_research.optics.fourier_optics import PSFResult
from visionfree_research.simulation.display_geometry import DisplayGeometry

# Default target fraction of total optical energy retained in the discrete kernel (99.9%)
DEFAULT_RETAINED_ENERGY_FRACTION: float = 0.999
# Default subpixel quadrature resolution (7x7 evaluation points per image pixel cell, verified in Phase 5.3.2)
DEFAULT_SUBPIXEL_QUADRATURE: int = 7
# Maximum permissible kernel radius in pixels to prevent unbounded memory allocation
MAX_KERNEL_RADIUS_PIXELS: int = 127


def _validate_positive_finite(val: float, name: str) -> None:
    """Validate numeric parameter is finite and > 0."""
    if not isinstance(val, (int, float, np.floating, np.integer)):
        raise TypeError(f"Parameter '{name}' must be numeric, got {type(val).__name__}")
    if not math.isfinite(float(val)):
        raise ValueError(f"Parameter '{name}' must be finite, got {val}")
    if float(val) <= 0.0:
        raise ValueError(f"Parameter '{name}' must be strictly positive (> 0), got {val}")


@dataclass(frozen=True)
class PSFKernelResult:
    """
    Immutable container holding a discrete image-space convolution kernel and diagnostics.

    Attributes:
        kernel (np.ndarray): 2D normalized kernel array with sum == 1.0, shape (2k+1, 2k+1).
        unnormalized_kernel (np.ndarray): 2D raw integrated kernel array before normalization.
        kernel_radius_pixels (int): Half-width k such that kernel shape is (2k+1, 2k+1).
        center_index (Tuple[int, int]): Exact coordinate index (k, k) representing the optical origin.
        retinal_sample_pitch (float): Physical image-pixel pitch on the retina in meters.
        kernel_radius_retinal_m (float): Physical half-width of the kernel on the retina in meters.
        kernel_radius_arcmin (float): Angular half-width of the kernel in visual arcminutes.
        target_energy_fraction (float): Requested energy retention threshold (e.g., 0.999).
        retained_energy_fraction (float): Fraction of available PSF energy captured in raw kernel.
        discarded_tail_energy (float): Fraction of optical energy outside the kernel support.
        original_psf_energy (float): Total integrated energy of the input Phase 5.2 PSF.
        pre_normalization_sum (float): Discrete sum of raw kernel weights before unit-normalization.
        is_support_sufficient (bool): True if retained_energy_fraction >= target_energy_fraction.
        peak_weight (float): Maximum weight in the normalized kernel (at or near center).
        centroid_pixel (Tuple[float, float]): Subpixel center of mass (x_c, y_c) relative to center (k, k).
        quadrature_samples_per_cell (int): Number of subpixel evaluation points per axis (M).
        display_scenario (str): Label of the display geometry used for mapping.
    """

    kernel: np.ndarray
    unnormalized_kernel: np.ndarray
    kernel_radius_pixels: int
    center_index: Tuple[int, int]
    retinal_sample_pitch: float
    kernel_radius_retinal_m: float
    kernel_radius_arcmin: float
    target_energy_fraction: float
    retained_energy_fraction: float
    discarded_tail_energy: float
    original_psf_energy: float
    pre_normalization_sum: float
    is_support_sufficient: bool
    peak_weight: float
    centroid_pixel: Tuple[float, float]
    quadrature_samples_per_cell: int
    display_scenario: str

    @property
    def kernel_shape(self) -> Tuple[int, int]:
        """Dimensions of the 2D kernel array."""
        return self.kernel.shape

    @property
    def kernel_width_pixels(self) -> int:
        """Total width of the kernel (2k + 1)."""
        return 2 * self.kernel_radius_pixels + 1

    def to_dict(self) -> Dict[str, Any]:
        """Serialize kernel diagnostics into a JSON-compatible dictionary."""
        return {
            "kernel_shape": list(self.kernel_shape),
            "kernel_radius_pixels": self.kernel_radius_pixels,
            "kernel_width_pixels": self.kernel_width_pixels,
            "center_index": list(self.center_index),
            "retinal_sample_pitch_um": self.retinal_sample_pitch * 1e6,
            "kernel_radius_retinal_um": self.kernel_radius_retinal_m * 1e6,
            "kernel_radius_arcmin": self.kernel_radius_arcmin,
            "target_energy_fraction": self.target_energy_fraction,
            "retained_energy_fraction": self.retained_energy_fraction,
            "discarded_tail_energy": self.discarded_tail_energy,
            "original_psf_energy": self.original_psf_energy,
            "pre_normalization_sum": self.pre_normalization_sum,
            "is_support_sufficient": self.is_support_sufficient,
            "peak_weight": self.peak_weight,
            "centroid_pixel": list(self.centroid_pixel),
            "quadrature_samples_per_cell": self.quadrature_samples_per_cell,
            "display_scenario": self.display_scenario,
        }


def _integrate_psf_cells(
    interpolator: RegularGridInterpolator,
    kernel_radius_k: int,
    dx_retinal: float,
    subpixel_quadrature_m: int,
) -> np.ndarray:
    """
    Vectorized integration of the continuous PSF over discrete pixel cells.

    Args:
        interpolator: 2D RegularGridInterpolator mapping (y, x) -> PSF intensity.
        kernel_radius_k: Half-width k (kernel has shape (2k+1, 2k+1)).
        dx_retinal: Image pixel pitch projected on the retina (meters).
        subpixel_quadrature_m: Number of evaluation points per axis within each cell (M).

    Returns:
        2D unnormalized integrated kernel array K of shape (2k+1, 2k+1).
    """
    k = kernel_radius_k
    m = subpixel_quadrature_m
    w = 2 * k + 1

    # 1D subpixel coordinates along one axis
    u_indices = np.arange(-k, k + 1, dtype=np.float64)  # shape (w,)
    sub_offsets = (np.arange(m, dtype=np.float64) + 0.5) / float(m) - 0.5  # shape (m,)
    # Grid of all subpixel 1D sample points: shape (w * m,)
    all_coords = (u_indices[:, None] + sub_offsets[None, :]).ravel() * dx_retinal

    # 2D coordinate mesh (y along rows, x along cols)
    grid_y, grid_x = np.meshgrid(all_coords, all_coords, indexing="ij")
    pts = np.stack([grid_y.ravel(), grid_x.ravel()], axis=-1)

    # Sample interpolator and reshape into (w, m, w, m)
    sampled_psf = interpolator(pts).reshape((w, m, w, m))

    # Average over subpixel axes 1 and 3, then scale by cell area
    cell_area = dx_retinal ** 2
    raw_kernel = np.mean(sampled_psf, axis=(1, 3)) * cell_area

    # Enforce non-negativity
    return np.maximum(raw_kernel, 0.0)


def create_image_psf_kernel(
    psf_result: PSFResult,
    display_geometry: DisplayGeometry,
    target_retained_energy: float = DEFAULT_RETAINED_ENERGY_FRACTION,
    kernel_radius_pixels: Optional[int] = None,
    subpixel_quadrature_samples: int = DEFAULT_SUBPIXEL_QUADRATURE,
    max_radius_pixels: int = MAX_KERNEL_RADIUS_PIXELS,
) -> PSFKernelResult:
    """
    Construct a discrete, normalized image-space convolution kernel from a Phase 5.2 PSF.

    Methodology:
        1. Validates inputs and creates a 2D interpolator over the retinal PSF field.
        2. Determines the physical retinal sampling pitch Delta_x_retinal from display geometry.
        3. If kernel_radius_pixels is None, dynamically finds the minimum half-width k such
           that the integrated energy captures at least target_retained_energy (or hits PSF bounds).
        4. Evaluates pixel cell area integrals via vectorized subpixel numerical quadrature.
        5. Computes energy retention, tail truncation, centroid, and peak weight.
        6. Normalizes kernel weights to sum == 1.0 for image convolution.

    Args:
        psf_result: PSFResult dataclass computed by visionfree_research.optics.fourier_optics.
        display_geometry: DisplayGeometry specifying display pitch and viewing distance.
        target_retained_energy: Energy retention fraction threshold in (0.0, 1.0], default 0.999.
        kernel_radius_pixels: Optional explicit half-width k. If provided, overrides auto-sizing.
        subpixel_quadrature_samples: Quadrature points M along each cell axis (default 5).
        max_radius_pixels: Maximum allowed half-width k (default 127).

    Returns:
        PSFKernelResult containing the normalized kernel and complete numerical diagnostics.
    """
    _validate_positive_finite(target_retained_energy, "target_retained_energy")
    if target_retained_energy > 1.0:
        raise ValueError(f"target_retained_energy cannot exceed 1.0, got {target_retained_energy}")
    if subpixel_quadrature_samples < 1:
        raise ValueError(
            f"subpixel_quadrature_samples must be integer >= 1, got {subpixel_quadrature_samples}"
        )
    if max_radius_pixels < 1:
        raise ValueError(f"max_radius_pixels must be integer >= 1, got {max_radius_pixels}")

    # Retinal sampling pitch
    dx_retinal = float(display_geometry.retinal_sample_pitch)
    total_psf_energy = float(psf_result.total_integrated_energy)
    if total_psf_energy <= 0.0 or not math.isfinite(total_psf_energy):
        raise ValueError(f"Input PSFResult has invalid total integrated energy: {total_psf_energy}")

    # Maximum physical radius available in the input PSFResult array
    max_psf_extent_x = float(np.max(np.abs(psf_result.x)))
    max_psf_extent_y = float(np.max(np.abs(psf_result.y)))
    max_physical_psf_radius = min(max_psf_extent_x, max_psf_extent_y)

    # Maximum pixel radius supported by the PSF domain
    max_available_k = max(1, int(math.floor(max_physical_psf_radius / dx_retinal)))
    k_upper_bound = min(max_available_k, max_radius_pixels)

    # Construct continuous 2D regular grid interpolator
    # Note: RegularGridInterpolator expects coordinates (y, x) matching matrix indices (row, col)
    interpolator = RegularGridInterpolator(
        (psf_result.y, psf_result.x),
        psf_result.psf,
        method="linear",
        bounds_error=False,
        fill_value=0.0,
    )

    m = int(subpixel_quadrature_samples)

    if kernel_radius_pixels is not None:
        if kernel_radius_pixels < 1:
            raise ValueError(
                f"kernel_radius_pixels must be an integer >= 1, got {kernel_radius_pixels}"
            )
        k_selected = min(int(kernel_radius_pixels), max_radius_pixels)
    else:
        # Dynamic search for minimum k satisfying target_retained_energy
        # Start search from a small candidate radius (at least k=1)
        k_candidate = 1
        k_selected = k_upper_bound

        # Step exponentially, then refine
        while k_candidate <= k_upper_bound:
            raw_k = _integrate_psf_cells(interpolator, k_candidate, dx_retinal, m)
            retained_ratio = float(np.sum(raw_k) / total_psf_energy)
            if retained_ratio >= target_retained_energy:
                k_selected = k_candidate
                break
            # Increase candidate
            if k_candidate < 4:
                k_candidate += 1
            else:
                k_candidate = min(int(math.ceil(k_candidate * 1.5)), k_candidate + 10)

        # Binary search refinement if needed
        if k_selected > 1 and k_candidate > 1 and k_candidate <= k_upper_bound:
            low = 1
            high = k_selected
            while low < high:
                mid = (low + high) // 2
                raw_k = _integrate_psf_cells(interpolator, mid, dx_retinal, m)
                retained_ratio = float(np.sum(raw_k) / total_psf_energy)
                if retained_ratio >= target_retained_energy:
                    high = mid
                else:
                    low = mid + 1
            k_selected = low

    # Final integration at k_selected
    unnormalized_kernel = _integrate_psf_cells(interpolator, k_selected, dx_retinal, m)
    raw_sum = float(np.sum(unnormalized_kernel))

    if raw_sum <= 0.0 or not math.isfinite(raw_sum):
        raise ValueError(
            "Constructed PSF kernel has zero or non-finite total energy. "
            "Check that display geometry and PSF scales overlap."
        )

    retained_fraction = float(raw_sum / total_psf_energy)
    discarded_tail = max(0.0, float(1.0 - retained_fraction))
    is_sufficient = bool(retained_fraction >= (target_retained_energy - 1e-6))

    # Reject severely truncated kernels where less than 50% of PSF energy is captured
    if retained_fraction < 0.50:
        raise ValueError(
            f"PSF kernel is severely truncated: captured energy fraction is only {retained_fraction*100:.2f}% "
            f"(target: {target_retained_energy*100:.2f}%). The PSF extent ({max_physical_psf_radius*1e6:.1f} um) "
            f"is insufficient for the image pixel pitch ({dx_retinal*1e6:.1f} um) and optical power."
        )

    # Unit normalization for image convolution
    normalized_kernel = unnormalized_kernel / raw_sum
    peak_weight = float(np.max(normalized_kernel))

    # Centroid calculation relative to center (k, k)
    w = 2 * k_selected + 1
    u_coords = np.arange(-k_selected, k_selected + 1, dtype=np.float64)
    v_coords = np.arange(-k_selected, k_selected + 1, dtype=np.float64)
    grid_u, grid_v = np.meshgrid(u_coords, v_coords, indexing="xy")
    c_x = float(np.sum(grid_u * normalized_kernel))
    c_y = float(np.sum(grid_v * normalized_kernel))

    # Angular radius in visual arcminutes
    kernel_radius_retinal_m = float(k_selected * dx_retinal)
    kernel_radius_arcmin = float(k_selected * display_geometry.pixel_angular_subtense_arcmin)

    return PSFKernelResult(
        kernel=normalized_kernel,
        unnormalized_kernel=unnormalized_kernel,
        kernel_radius_pixels=k_selected,
        center_index=(k_selected, k_selected),
        retinal_sample_pitch=dx_retinal,
        kernel_radius_retinal_m=kernel_radius_retinal_m,
        kernel_radius_arcmin=kernel_radius_arcmin,
        target_energy_fraction=float(target_retained_energy),
        retained_energy_fraction=retained_fraction,
        discarded_tail_energy=discarded_tail,
        original_psf_energy=total_psf_energy,
        pre_normalization_sum=raw_sum,
        is_support_sufficient=is_sufficient,
        peak_weight=peak_weight,
        centroid_pixel=(c_x, c_y),
        quadrature_samples_per_cell=m,
        display_scenario=display_geometry.scenario_name,
    )
