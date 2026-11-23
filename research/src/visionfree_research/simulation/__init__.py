"""
visionfree_research.simulation — Forward Optical Blur Simulation Package
Part of VISIONFREE Phase 5.3: Forward Optical Blur Simulation Engine.

Provides modules to model paraxial display geometry, IEC 61966-2-1 photometric linearization,
resampling of Phase 5.2 Point Spread Functions into discrete image-space convolution kernels,
physical 2D spatial convolution, and descriptive image fidelity metrics.
"""

from __future__ import annotations

from .convolution import (
    ConvolutionResult,
    compare_direct_vs_fft,
    convolve_linear_image,
    verify_constant_invariance,
)
from .display_geometry import (
    DisplayGeometry,
    SCENARIO_DESKTOP_STANDARD,
    SCENARIO_LAPTOP_HIGHDPI,
    SCENARIO_MOBILE_SMARTPHONE,
    STANDARD_DISPLAY_SCENARIOS,
)
from .forward_model import (
    SimulationMetrics,
    SimulationResult,
    save_simulation_result,
    simulate_forward_blur,
)
from .photometry import (
    linear_to_srgb,
    srgb_to_linear,
    verify_photometric_roundtrip,
)
from .psf_kernel import (
    PSFKernelResult,
    create_image_psf_kernel,
)

__all__ = [
    # Display Geometry
    "DisplayGeometry",
    "SCENARIO_DESKTOP_STANDARD",
    "SCENARIO_LAPTOP_HIGHDPI",
    "SCENARIO_MOBILE_SMARTPHONE",
    "STANDARD_DISPLAY_SCENARIOS",
    # Photometry
    "srgb_to_linear",
    "linear_to_srgb",
    "verify_photometric_roundtrip",
    # PSF Kernel
    "PSFKernelResult",
    "create_image_psf_kernel",
    # Convolution
    "ConvolutionResult",
    "convolve_linear_image",
    "compare_direct_vs_fft",
    "verify_constant_invariance",
    # Forward Model Pipeline
    "SimulationMetrics",
    "SimulationResult",
    "simulate_forward_blur",
    "save_simulation_result",
]
