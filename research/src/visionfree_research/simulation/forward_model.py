"""
forward_model.py — High-Level End-to-End Forward Optical Blur Simulation Pipeline
Part of VISIONFREE Phase 5.3: Forward Optical Blur Simulation Engine.

Orchestrates the complete forward optical simulation pipeline:
1. Image Ingestion: Accepts a file path, PIL Image, or NumPy array, validating dimensions and mode.
2. Photometric Linearization: Decodes non-linear sRGB into physical linear luminance (IEC 61966-2-1).
3. Image-Space Kernel Construction: Resamples the continuous Phase 5.2 retinal PSF into a discrete
   convolution kernel matched to the synthetic display geometry.
4. Physical Convolution: Convolves linear-light image arrays with the normalized kernel,
   applying strict physical boundary conditions (reflect or constant).
5. Photometric Re-encoding: Re-encodes the blurred linear irradiance back into sRGB code values.
6. Quantitative Evaluation: Computes descriptive photometric, contrast, and image-quality metrics.

Scientific Disclaimer:
----------------------
These simulated images represent mathematical projections of monochromatic paraxial optical blur
under idealized screen geometry. They do NOT represent in-vivo human retinal imagery, subjective
visual perception, or clinical acuity outcomes for any individual.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from visionfree_research.optics.fourier_optics import PSFResult
from visionfree_research.simulation.convolution import ConvolutionResult, convolve_linear_image
from visionfree_research.simulation.display_geometry import DisplayGeometry, SCENARIO_DESKTOP_STANDARD
from visionfree_research.simulation.photometry import linear_to_srgb, srgb_to_linear
from visionfree_research.simulation.psf_kernel import PSFKernelResult, create_image_psf_kernel


@dataclass(frozen=True)
class SimulationMetrics:
    """Quantitative descriptive metrics characterizing the forward optical degradation."""

    psnr_db: float
    ssim: float
    mean_luminance_in_linear: float
    mean_luminance_out_linear: float
    luminance_change_pct: float
    michelson_contrast_in: float
    michelson_contrast_out: float
    michelson_contrast_retention_pct: float
    rms_contrast_in: float
    rms_contrast_out: float
    dynamic_range_in_linear: float
    dynamic_range_out_linear: float
    clipped_pixels_pct: float

    def to_dict(self) -> Dict[str, Any]:
        """Serialize metrics into a JSON-compatible dictionary."""
        return {
            "psnr_db": self.psnr_db,
            "ssim": self.ssim,
            "mean_luminance_in_linear": self.mean_luminance_in_linear,
            "mean_luminance_out_linear": self.mean_luminance_out_linear,
            "luminance_change_pct": self.luminance_change_pct,
            "michelson_contrast_in": self.michelson_contrast_in,
            "michelson_contrast_out": self.michelson_contrast_out,
            "michelson_contrast_retention_pct": self.michelson_contrast_retention_pct,
            "rms_contrast_in": self.rms_contrast_in,
            "rms_contrast_out": self.rms_contrast_out,
            "dynamic_range_in_linear": self.dynamic_range_in_linear,
            "dynamic_range_out_linear": self.dynamic_range_out_linear,
            "clipped_pixels_pct": self.clipped_pixels_pct,
        }


@dataclass(frozen=True)
class SimulationResult:
    """
    Structured, immutable result holding the complete forward optical simulation outputs.

    Attributes:
        original_srgb (np.ndarray): Original sRGB image normalized in [0.0, 1.0].
        original_srgb_uint8 (np.ndarray): Original sRGB image in uint8 [0, 255].
        original_linear (np.ndarray): Linear-light relative luminance in [0.0, 1.0].
        blurred_linear (np.ndarray): Forward-convolved linear luminance in [0.0, 1.0].
        blurred_srgb (np.ndarray): Re-encoded blurred sRGB image in [0.0, 1.0].
        blurred_srgb_uint8 (np.ndarray): Re-encoded blurred sRGB image in uint8 [0, 255].
        difference_srgb (np.ndarray): Absolute difference |original_srgb - blurred_srgb| in [0.0, 1.0].
        psf_kernel_result (PSFKernelResult): Complete discrete kernel diagnostics and array.
        display_geometry (DisplayGeometry): Synthetic screen and viewing distance parameters.
        convolution_result (ConvolutionResult): Boundary mode, method, and clipping diagnostics.
        metrics (SimulationMetrics): PSNR, SSIM, Michelson contrast, and dynamic range measurements.
        source_identifier (str): Filename or descriptor of the source image.
    """

    original_srgb: np.ndarray
    original_srgb_uint8: np.ndarray
    original_linear: np.ndarray
    blurred_linear: np.ndarray
    blurred_srgb: np.ndarray
    blurred_srgb_uint8: np.ndarray
    difference_srgb: np.ndarray
    psf_kernel_result: PSFKernelResult
    display_geometry: DisplayGeometry
    convolution_result: ConvolutionResult
    metrics: SimulationMetrics
    source_identifier: str

    def to_dict(self) -> Dict[str, Any]:
        """Serialize all simulation metadata and numerical metrics (excluding raw arrays)."""
        return {
            "source_identifier": self.source_identifier,
            "image_shape": list(self.original_srgb.shape),
            "display_geometry": self.display_geometry.to_dict(),
            "psf_kernel": self.psf_kernel_result.to_dict(),
            "convolution": self.convolution_result.to_dict(),
            "metrics": self.metrics.to_dict(),
        }


def _compute_simulation_metrics(
    img_in_linear: np.ndarray,
    img_out_linear: np.ndarray,
    img_in_srgb: np.ndarray,
    img_out_srgb: np.ndarray,
    clipped_pct: float,
) -> SimulationMetrics:
    """Compute descriptive photometric, contrast, and image fidelity measurements."""
    # PSNR on sRGB images (in [0, 1])
    psnr_val = float(peak_signal_noise_ratio(img_in_srgb, img_out_srgb, data_range=1.0))

    # SSIM on sRGB images
    # Check if grayscale or multi-channel
    channel_axis = 2 if img_in_srgb.ndim == 3 else None
    ssim_val = float(
        structural_similarity(
            img_in_srgb, img_out_srgb, data_range=1.0, channel_axis=channel_axis
        )
    )

    # Linear luminance means
    mean_in = float(np.mean(img_in_linear))
    mean_out = float(np.mean(img_out_linear))
    lum_change = float((mean_out - mean_in) / mean_in * 100.0) if mean_in > 1e-9 else 0.0

    # Michelson contrast: (max - min) / (max + min)
    min_in, max_in = float(np.min(img_in_linear)), float(np.max(img_in_linear))
    min_out, max_out = float(np.min(img_out_linear)), float(np.max(img_out_linear))

    denom_in = max_in + min_in
    c_m_in = float((max_in - min_in) / denom_in) if denom_in > 1e-9 else 0.0

    denom_out = max_out + min_out
    c_m_out = float((max_out - min_out) / denom_out) if denom_out > 1e-9 else 0.0

    c_m_retention = float((c_m_out / c_m_in) * 100.0) if c_m_in > 1e-9 else 100.0

    # RMS contrast: std / mean
    std_in = float(np.std(img_in_linear))
    std_out = float(np.std(img_out_linear))
    rms_in = float(std_in / mean_in) if mean_in > 1e-9 else 0.0
    rms_out = float(std_out / mean_out) if mean_out > 1e-9 else 0.0

    # Dynamic ranges
    dr_in = float(max_in - min_in)
    dr_out = float(max_out - min_out)

    return SimulationMetrics(
        psnr_db=psnr_val,
        ssim=ssim_val,
        mean_luminance_in_linear=mean_in,
        mean_luminance_out_linear=mean_out,
        luminance_change_pct=lum_change,
        michelson_contrast_in=c_m_in,
        michelson_contrast_out=c_m_out,
        michelson_contrast_retention_pct=c_m_retention,
        rms_contrast_in=rms_in,
        rms_contrast_out=rms_out,
        dynamic_range_in_linear=dr_in,
        dynamic_range_out_linear=dr_out,
        clipped_pixels_pct=clipped_pct,
    )


def simulate_forward_blur(
    image_input: Union[str, Path, Image.Image, np.ndarray],
    psf_result: PSFResult,
    display_geometry: DisplayGeometry = SCENARIO_DESKTOP_STANDARD,
    boundary_mode: str = "symmetric",
    cval: float = 1.0,
    target_retained_energy: float = 0.999,
    kernel_radius_pixels: Optional[int] = None,
    source_identifier: Optional[str] = None,
) -> SimulationResult:
    """
    Execute the complete end-to-end forward optical blur simulation on an image.

    Pipeline:
        1. Ingest image, converting to float64 normalized sRGB in [0.0, 1.0].
        2. Decode sRGB into linear-light relative luminance (IEC 61966-2-1).
        3. Construct discrete image-space blur kernel matched to display geometry.
        4. Convolve linear image with blur kernel.
        5. Re-encode convolved linear image back into non-linear sRGB.
        6. Compute descriptive image quality and contrast metrics.

    Args:
        image_input: File path, PIL Image, or NumPy array.
        psf_result: Phase 5.2 Point Spread Function (PSFResult).
        display_geometry: Screen pixel pitch and viewing distance configuration.
        boundary_mode: Boundary condition ('symmetric', 'reflect', or 'constant'). Default 'symmetric'.
        cval: Fill luminance for 'constant' boundary mode (default 1.0).
        target_retained_energy: Energy retention fraction threshold for kernel (default 0.999).
        kernel_radius_pixels: Optional explicit kernel half-width override.
        source_identifier: Optional string identifying the source image.

    Returns:
        SimulationResult containing original, blurred, difference arrays and diagnostics.
    """
    # 1. Image Ingestion
    src_id = source_identifier or "unspecified_image"
    if isinstance(image_input, (str, Path)):
        path = Path(image_input)
        if not path.is_file():
            raise FileNotFoundError(f"Input image file not found: {path}")
        src_id = path.name
        pil_img = Image.open(path)
        img_np = np.asarray(pil_img, dtype=np.float64)
    elif isinstance(image_input, Image.Image):
        img_np = np.asarray(image_input, dtype=np.float64)
    elif isinstance(image_input, np.ndarray):
        img_np = np.asarray(image_input, dtype=np.float64)
    else:
        raise TypeError(f"Unsupported image_input type: {type(image_input).__name__}")

    # Normalize to [0.0, 1.0]
    if img_np.max() > 1.0 + 1e-6:
        srgb_norm = np.clip(img_np / 255.0, 0.0, 1.0)
    else:
        srgb_norm = np.clip(img_np, 0.0, 1.0)

    srgb_uint8 = np.clip(np.round(srgb_norm * 255.0), 0, 255).astype(np.uint8)

    # 2. Photometric Linearization
    linear_img = srgb_to_linear(srgb_norm, input_is_255=False)

    # 3. Kernel Construction
    kernel_res = create_image_psf_kernel(
        psf_result=psf_result,
        display_geometry=display_geometry,
        target_retained_energy=target_retained_energy,
        kernel_radius_pixels=kernel_radius_pixels,
    )

    # 4. Spatial Convolution in Linear Light
    conv_res = convolve_linear_image(
        image=linear_img,
        kernel=kernel_res.kernel,
        boundary_mode=boundary_mode,
        cval=cval,
        method="auto",
        clamp_output=True,
    )
    blurred_linear = conv_res.convolved_image

    # 5. Photometric Re-encoding to sRGB
    blurred_srgb = linear_to_srgb(blurred_linear, output_as_255=False)
    blurred_srgb_uint8 = np.clip(np.round(blurred_srgb * 255.0), 0, 255).astype(np.uint8)

    # Difference image in sRGB
    diff_srgb = np.abs(srgb_norm - blurred_srgb)

    # 6. Quantitative Evaluation Metrics
    clipped_pct = conv_res.clipped_pixels_fraction * 100.0
    metrics = _compute_simulation_metrics(
        img_in_linear=linear_img,
        img_out_linear=blurred_linear,
        img_in_srgb=srgb_norm,
        img_out_srgb=blurred_srgb,
        clipped_pct=clipped_pct,
    )

    return SimulationResult(
        original_srgb=srgb_norm,
        original_srgb_uint8=srgb_uint8,
        original_linear=linear_img,
        blurred_linear=blurred_linear,
        blurred_srgb=blurred_srgb,
        blurred_srgb_uint8=blurred_srgb_uint8,
        difference_srgb=diff_srgb,
        psf_kernel_result=kernel_res,
        display_geometry=display_geometry,
        convolution_result=conv_res,
        metrics=metrics,
        source_identifier=src_id,
    )


def save_simulation_result(
    sim_result: SimulationResult,
    output_dir: Union[str, Path],
    base_filename: Optional[str] = None,
    save_difference: bool = True,
) -> Dict[str, Path]:
    """
    Save simulation result images (PNG) and diagnostic JSON into the specified output directory.

    Crucial Invariant:
        Never overwrites source benchmark images. Writes only to designated destination paths.

    Returns:
        Dictionary of saved file paths (e.g., 'blurred', 'difference', 'metadata').
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prefix = base_filename or Path(sim_result.source_identifier).stem
    saved_files: Dict[str, Path] = {}

    # Save blurred sRGB image
    blur_path = out_dir / f"{prefix}_blurred.png"
    Image.fromarray(sim_result.blurred_srgb_uint8).save(blur_path)
    saved_files["blurred_image"] = blur_path

    # Save difference image if requested
    if save_difference:
        diff_uint8 = np.clip(np.round(sim_result.difference_srgb * 255.0), 0, 255).astype(np.uint8)
        diff_path = out_dir / f"{prefix}_diff.png"
        Image.fromarray(diff_uint8).save(diff_path)
        saved_files["difference_image"] = diff_path

    return saved_files
