"""
visualize_forward.py — Publication-Quality Diagnostic Visualization of Forward Optical Blur
Part of VISIONFREE Phase 5.3: Forward Optical Blur Simulation Engine.

Generates an 8-panel comprehensive scientific visualization comparing:
1. Original synthetic benchmark target (sRGB code values in [0, 255]).
2. Continuous physical retinal Point Spread Function (PSF) in physical coordinates (um).
3. Discrete image-space convolution kernel K[u, v] in pixel units.
4. Forward-blurred image output under modeled ocular refraction.
5. Absolute difference image |Original - Blurred| resolving degraded structures.
6. Horizontal photometric line profiles (Original vs. Blurred) in linear relative luminance.
7. Multi-case optical degradation comparison (Diffraction-limited, Astigmatic, Defocused).
8. Contrast attenuation and PSNR degradation summary across optical conditions.

Output:
    research/results/phase53/phase53_forward_simulation_demo.png (Git-ignored)

Scientific Notice:
    These images represent synthetic mathematical forward blur simulations.
    They do NOT represent clinical retinal fundus photographs or subjective visual perception.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Headless backend
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from visionfree_research.optics.power_vectors import PowerVector
from visionfree_research.simulation.display_geometry import SCENARIO_DESKTOP_STANDARD
from visionfree_research.simulation.experiments import CANONICAL_SIMULATION_CASES, compute_optical_case_psf
from visionfree_research.simulation.forward_model import simulate_forward_blur


def run_forward_visualization(
    benchmark_image_path: str = "research/data/benchmarks/targets/text_sans_14pt_regular_bow.png",
    output_path: str = "research/results/phase53/phase53_forward_simulation_demo.png",
    dpi: int = 300,
) -> Path:
    """
    Generate the 8-panel technical diagnostic figure illustrating forward optical blur.

    Returns:
        Path to the saved PNG figure.
    """
    src_file = Path(benchmark_image_path)
    if not src_file.is_file():
        raise FileNotFoundError(f"Source benchmark image not found: {src_file}")

    fig_file = Path(output_path)
    fig_file.parent.mkdir(parents=True, exist_ok=True)

    img_pil = Image.open(src_file)

    # Optical cases to evaluate
    case_diff = CANONICAL_SIMULATION_CASES[0]  # Diffraction-limited
    case_defocus = CANONICAL_SIMULATION_CASES[2]  # Moderate defocus (+1.50 DS)
    case_astig = CANONICAL_SIMULATION_CASES[7]  # Mixed astigmatism (+1.50 / -3.00 x 75 deg)

    psf_diff = compute_optical_case_psf(case_diff)
    psf_defocus = compute_optical_case_psf(case_defocus)
    psf_astig = compute_optical_case_psf(case_astig)

    geom = SCENARIO_DESKTOP_STANDARD

    # Run simulations
    sim_diff = simulate_forward_blur(img_pil, psf_diff, geom, boundary_mode="symmetric")
    sim_defocus = simulate_forward_blur(img_pil, psf_defocus, geom, boundary_mode="symmetric")
    sim_astig = simulate_forward_blur(img_pil, psf_astig, geom, boundary_mode="symmetric")

    # Primary demonstration case: Astigmatic case (+1.50 / -3.00 x 75 deg)
    sim_primary = sim_astig
    kernel_prim = sim_primary.psf_kernel_result

    # Setup 4x2 grid of subplots
    fig, axes = plt.subplots(4, 2, figsize=(16, 22), constrained_layout=True)

    # -------------------------------------------------------------
    # Panel 1: Original Benchmark Target Image
    # -------------------------------------------------------------
    ax1 = axes[0, 0]
    im1 = ax1.imshow(sim_primary.original_srgb_uint8, cmap="gray", vmin=0, vmax=255)
    ax1.set_title(
        f"(1) Original Synthetic Benchmark Target\n"
        f"File: '{src_file.name}' (512x512 Grayscale sRGB)",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_xlabel("Horizontal Image Pixels", fontsize=10)
    ax1.set_ylabel("Vertical Image Pixels", fontsize=10)
    cbar1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    cbar1.set_label("sRGB Code Value [0, 255]", fontsize=9)

    # -------------------------------------------------------------
    # Panel 2: Continuous Retinal Point Spread Function (PSF)
    # -------------------------------------------------------------
    ax2 = axes[0, 1]
    crop_um = 35.0
    x_um = psf_astig.x * 1e6
    y_um = psf_astig.y * 1e6
    mask_x = np.abs(x_um) <= crop_um
    mask_y = np.abs(y_um) <= crop_um
    psf_crop = psf_astig.psf[np.ix_(mask_y, mask_x)]
    extent_psf = [-crop_um, crop_um, -crop_um, crop_um]

    im2 = ax2.imshow(
        psf_crop / np.max(psf_crop),
        extent=extent_psf,
        origin="lower",
        cmap="inferno",
        vmin=0.0,
        vmax=1.0,
    )
    ax2.set_title(
        f"(2) Continuous Retinal Point Spread Function (PSF)\n"
        f"Mixed Astigmatism (+1.50/-3.00 x 75 deg, f=17 mm, lambda=550 nm)",
        fontsize=11,
        fontweight="bold",
    )
    ax2.set_xlabel(r"Retinal $x_i$ ($\mu$m)", fontsize=10)
    ax2.set_ylabel(r"Retinal $y_i$ ($\mu$m)", fontsize=10)
    cbar2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    cbar2.set_label("Normalized Irradiance", fontsize=9)

    # -------------------------------------------------------------
    # Panel 3: Discrete Image-Space Convolution Kernel
    # -------------------------------------------------------------
    ax3 = axes[1, 0]
    k_arr = kernel_prim.kernel
    kr = kernel_prim.kernel_radius_pixels
    extent_k = [-kr - 0.5, kr + 0.5, -kr - 0.5, kr + 0.5]

    im3 = ax3.imshow(
        k_arr / np.max(k_arr),
        extent=extent_k,
        origin="lower",
        cmap="magma",
        vmin=0.0,
        vmax=1.0,
    )
    ax3.set_title(
        f"(3) Discrete Image-Space Convolution Kernel $K[u, v]$\n"
        f"Support: {k_arr.shape[0]}x{k_arr.shape[1]} pixels (Retained Energy: {kernel_prim.retained_energy_fraction*100:.2f}%)",
        fontsize=11,
        fontweight="bold",
    )
    ax3.set_xlabel("Relative Horizontal Pixels ($u$)", fontsize=10)
    ax3.set_ylabel("Relative Vertical Pixels ($v$)", fontsize=10)
    cbar3 = fig.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04)
    cbar3.set_label("Relative Weight (Peak=1.0)", fontsize=9)

    # -------------------------------------------------------------
    # Panel 4: Forward-Blurred Image Output
    # -------------------------------------------------------------
    ax4 = axes[1, 1]
    im4 = ax4.imshow(sim_primary.blurred_srgb_uint8, cmap="gray", vmin=0, vmax=255)
    ax4.set_title(
        f"(4) Forward-Blurred Image Output (Linear Convolution + sRGB Re-encode)\n"
        f"Scenario: '{geom.scenario_name}' (PSNR: {sim_primary.metrics.psnr_db:.2f} dB, SSIM: {sim_primary.metrics.ssim:.3f})",
        fontsize=11,
        fontweight="bold",
    )
    ax4.set_xlabel("Horizontal Image Pixels", fontsize=10)
    ax4.set_ylabel("Vertical Image Pixels", fontsize=10)
    cbar4 = fig.colorbar(im4, ax=ax4, fraction=0.046, pad=0.04)
    cbar4.set_label("Blurred sRGB Code Value", fontsize=9)

    # -------------------------------------------------------------
    # Panel 5: Absolute Difference Image
    # -------------------------------------------------------------
    ax5 = axes[2, 0]
    diff_uint8 = np.clip(np.round(sim_primary.difference_srgb * 255.0), 0, 255).astype(np.uint8)
    im5 = ax5.imshow(diff_uint8, cmap="viridis", vmin=0, vmax=np.max(diff_uint8))
    ax5.set_title(
        f"(5) Absolute Degradation Difference $|I_{{\\mathrm{{orig}}}} - I_{{\\mathrm{{blur}}}}|$\n"
        f"Peak Difference: {np.max(diff_uint8)}/255, Mean Error: {np.mean(diff_uint8):.2f}/255",
        fontsize=11,
        fontweight="bold",
    )
    ax5.set_xlabel("Horizontal Image Pixels", fontsize=10)
    ax5.set_ylabel("Vertical Image Pixels", fontsize=10)
    cbar5 = fig.colorbar(im5, ax=ax5, fraction=0.046, pad=0.04)
    cbar5.set_label("Absolute Error Code Value", fontsize=9)

    # -------------------------------------------------------------
    # Panel 6: Linear Luminance Horizontal Line Profile
    # -------------------------------------------------------------
    ax6 = axes[2, 1]
    center_row = sim_primary.original_linear.shape[0] // 2
    row_in_linear = sim_primary.original_linear[center_row, :]
    row_out_linear = sim_primary.blurred_linear[center_row, :]
    pixels_x = np.arange(len(row_in_linear))

    ax6.plot(pixels_x, row_in_linear, "k-", linewidth=1.5, label="Original Linear Luminance")
    ax6.plot(pixels_x, row_out_linear, "r-", linewidth=1.8, label="Forward-Blurred Linear Luminance")
    ax6.set_xlim(180, 340)  # Zoom in on central text characters
    ax6.set_ylim(-0.05, 1.05)
    ax6.set_title(
        f"(6) Linear-Light Photometric Profile (Central Row $y={center_row}$)\n"
        f"Michelson Contrast: In={sim_primary.metrics.michelson_contrast_in:.3f} -> Out={sim_primary.metrics.michelson_contrast_out:.3f} ({sim_primary.metrics.michelson_contrast_retention_pct:.1f}% Retained)",
        fontsize=11,
        fontweight="bold",
    )
    ax6.set_xlabel("Horizontal Pixel Position", fontsize=10)
    ax6.set_ylabel(r"Linear Relative Luminance $L \in [0, 1]$", fontsize=10)
    ax6.legend(loc="upper right", fontsize=8.5)
    ax6.grid(True, linestyle=":", alpha=0.6)

    # -------------------------------------------------------------
    # Panel 7: Multi-Case Optical Blur Comparison (Cropped 128x128)
    # -------------------------------------------------------------
    ax7 = axes[3, 0]
    # Create side-by-side composite of central 128x128 crops
    c_y, c_x = 256, 256
    hw = 64
    crop_orig = sim_diff.original_srgb_uint8[c_y - hw : c_y + hw, c_x - hw : c_x + hw]
    crop_diff = sim_diff.blurred_srgb_uint8[c_y - hw : c_y + hw, c_x - hw : c_x + hw]
    crop_defocus = sim_defocus.blurred_srgb_uint8[c_y - hw : c_y + hw, c_x - hw : c_x + hw]
    crop_astig = sim_astig.blurred_srgb_uint8[c_y - hw : c_y + hw, c_x - hw : c_x + hw]

    # Stitch 2x2 composite
    top_row = np.hstack([crop_orig, crop_diff])
    bot_row = np.hstack([crop_defocus, crop_astig])
    composite_2x2 = np.vstack([top_row, bot_row])

    im7 = ax7.imshow(composite_2x2, cmap="gray", vmin=0, vmax=255)
    ax7.axvline(128, color="yellow", linewidth=1.2, linestyle="--")
    ax7.axhline(128, color="yellow", linewidth=1.2, linestyle="--")
    ax7.text(5, 20, "Original (0 D)", color="yellow", fontsize=9, fontweight="bold")
    ax7.text(133, 20, f"Diffraction (PSNR={sim_diff.metrics.psnr_db:.1f}dB)", color="yellow", fontsize=9, fontweight="bold")
    ax7.text(5, 148, f"Defocus +1.5D (PSNR={sim_defocus.metrics.psnr_db:.1f}dB)", color="yellow", fontsize=9, fontweight="bold")
    ax7.text(133, 148, f"Astig +1.5/-3D (PSNR={sim_astig.metrics.psnr_db:.1f}dB)", color="yellow", fontsize=9, fontweight="bold")

    ax7.set_title(
        "(7) Central 128x128 Crop Across Optical Cases\n"
        "Comparison of Structural Loss under Pure Defocus vs. Mixed Astigmatism",
        fontsize=11,
        fontweight="bold",
    )
    ax7.axis("off")

    # -------------------------------------------------------------
    # Panel 8: Quantitative Degradation Summary
    # -------------------------------------------------------------
    ax8 = axes[3, 1]
    case_labels = ["Diffraction", "Defocus +1.5D", "Astig +1.5/-3D"]
    psnr_vals = [sim_diff.metrics.psnr_db, sim_defocus.metrics.psnr_db, sim_astig.metrics.psnr_db]
    ssim_vals = [sim_diff.metrics.ssim, sim_defocus.metrics.ssim, sim_astig.metrics.ssim]
    contrast_ret = [
        sim_diff.metrics.michelson_contrast_retention_pct,
        sim_defocus.metrics.michelson_contrast_retention_pct,
        sim_astig.metrics.michelson_contrast_retention_pct,
    ]

    x_bar = np.arange(len(case_labels))
    w = 0.28
    ax8.bar(x_bar - w, psnr_vals, width=w, color="royalblue", label="PSNR (dB)")
    ax8.bar(x_bar, [s * 50.0 for s in ssim_vals], width=w, color="forestgreen", label="SSIM x 50")
    ax8.bar(x_bar + w, [c * 0.5 for c in contrast_ret], width=w, color="coral", label="Contrast Retention (%) / 2")

    ax8.set_xticks(x_bar)
    ax8.set_xticklabels(case_labels, fontsize=9.5)
    ax8.set_ylabel("Metric Value (Scaled for Comparison)", fontsize=10)
    ax8.set_title(
        "(8) Quantitative Image Degradation Metrics\n"
        "Numerical PSNR, SSIM, and Michelson Contrast Attenuation",
        fontsize=11,
        fontweight="bold",
    )
    ax8.legend(loc="upper right", fontsize=8.5)
    ax8.grid(True, linestyle=":", alpha=0.6)

    # Global title
    fig.suptitle(
        "VISIONFREE Phase 5.3 — Forward Optical Blur Simulation Engine\n"
        r"Paraxial Screen-to-Retina Geometry, Linear-Light Photometry & Physical Discrete Spatial Convolution",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )

    fig.savefig(fig_file, dpi=dpi)
    plt.close(fig)

    print(f"Phase 5.3 forward simulation visualization saved successfully at: {fig_file}")
    return fig_file


if __name__ == "__main__":
    run_forward_visualization()
