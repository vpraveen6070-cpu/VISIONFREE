"""
visionfree_research.simulation — Forward Optical Simulation & Inverse Pre-Compensation Package.
Part of VISIONFREE Phase 5.3 (Forward Optical Blur) & Phase 5.4 (Inverse Optical Pre-Compensation).

Provides modules to model paraxial display geometry, IEC 61966-2-1 photometric linearization,
resampling of Phase 5.2 Point Spread Functions into discrete image-space convolution kernels,
physical 2D spatial and Fourier convolution, exact adjoint operators, Wiener deconvolution,
Tikhonov regularization, and display-constrained bounded convex optimization.
"""

from __future__ import annotations

from .constrained_precomp import (
    ConstrainedPrecompResult,
    ConstrainedSolverConfig,
    solve_constrained_precompensation,
)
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
from .inverse_operators import (
    ForwardBlurOperator,
    discrete_divergence_adjoint,
    discrete_gradient,
    discrete_laplacian,
    verify_gradient_adjoint,
)
from .inverse_problem import (
    InverseOpticalProblem,
    InverseProblemConfig,
    ObjectiveDiagnostics,
    laplacian_spectral_norm_bound,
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
from .richardson_lucy import (
    RichardsonLucyResult,
    solve_richardson_lucy,
)
from .tikhonov import (
    TikhonovResult,
    solve_tikhonov_cg,
    solve_tikhonov_fourier,
)
from .wiener_precomp import (
    WienerResult,
    compute_otf_2d,
    compute_wiener_precompensation,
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
    # Phase 5.4 Inverse Operators
    "ForwardBlurOperator",
    "discrete_gradient",
    "discrete_divergence_adjoint",
    "discrete_laplacian",
    "verify_gradient_adjoint",
    # Phase 5.4 Inverse Problem
    "InverseProblemConfig",
    "ObjectiveDiagnostics",
    "InverseOpticalProblem",
    "laplacian_spectral_norm_bound",
    # Phase 5.4 Solvers
    "WienerResult",
    "compute_otf_2d",
    "compute_wiener_precompensation",
    "TikhonovResult",
    "solve_tikhonov_fourier",
    "solve_tikhonov_cg",
    "ConstrainedSolverConfig",
    "ConstrainedPrecompResult",
    "solve_constrained_precompensation",
    "RichardsonLucyResult",
    "solve_richardson_lucy",
]
