"""
visualize_precomp.py — Publication-Quality Visualization of Inverse Pre-Compensation.
Part of VISIONFREE Phase 5.4: Inverse Optical Pre-Compensation Engine.

Generates reproducible 300 DPI figures illustrating:
    1. Multi-method comparative grid (Target, Uncompensated, Wiener, Tikhonov, Constrained, RL).
    2. 1D horizontal edge intensity profiles illustrating ringing, overshoot, and bound clamping.
    3. Regularization parameter sensitivity curves (BOTH Tikhonov & Constrained MFISTA).
    4. Display boundary saturation spatial maps (pixels pinned at 0.0 and 1.0).
    5. Documented failed/ineffective pre-compensation scenarios (Strong Defocus +3.00 D,
       Nyquist Crosshatch Lines, Unconstrained Wiener Clipping Failure).

All outputs are saved strictly under `research/results/phase54/` (Git-ignored).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")  # Headless backend
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from visionfree_research.simulation.constrained_precomp import (
    ConstrainedSolverConfig,
    solve_constrained_precompensation,
)
from visionfree_research.simulation.display_geometry import SCENARIO_DESKTOP_STANDARD
from visionfree_research.simulation.experiments import (
    CANONICAL_SIMULATION_CASES,
    compute_optical_case_psf,
)
from visionfree_research.simulation.inverse_operators import ForwardBlurOperator
from visionfree_research.simulation.inverse_problem import InverseProblemConfig
from visionfree_research.simulation.photometry import linear_to_srgb, srgb_to_linear
from visionfree_research.simulation.psf_kernel import create_image_psf_kernel
from visionfree_research.simulation.richardson_lucy import solve_richardson_lucy
from visionfree_research.simulation.tikhonov import solve_tikhonov_fourier
from visionfree_research.simulation.wiener_precomp import compute_wiener_precompensation


def _srgb_psnr(ref_lin: np.ndarray, rec_lin: np.ndarray) -> float:
    """Compute PSNR in encoded sRGB domain [0, 1]."""
    ref_s = linear_to_srgb(np.clip(ref_lin, 0.0, 1.0))
    rec_s = linear_to_srgb(np.clip(rec_lin, 0.0, 1.0))
    rmse = float(np.sqrt(np.mean((rec_s - ref_s) ** 2)))
    return float(20.0 * np.log10(1.0 / rmse)) if rmse > 1e-12 else 99.0


def generate_all_phase54_visualizations(
    target_path: str = "research/data/benchmarks/targets/text_sans_18pt_regular_bow.png",
    output_dir: str = "research/results/phase54",
) -> Dict[str, Path]:
    """Generate all reproducible 300 DPI figures for Phase 5.4 and return output paths."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, Path] = {}

    t_srgb = np.asarray(Image.open(target_path).convert("L"), dtype=np.float64) / 255.0
    t_linear = srgb_to_linear(t_srgb)

    # Moderate defocus case (+1.50 DS)
    case_cfg = CANONICAL_SIMULATION_CASES[2]
    psf = compute_optical_case_psf(case_cfg)
    kernel_res = create_image_psf_kernel(psf, SCENARIO_DESKTOP_STANDARD, subpixel_quadrature_samples=7)
    K = kernel_res.kernel
    op = ForwardBlurOperator(K, boundary_mode="symmetric")

    ret_uncomp = op.forward(t_linear)
    wiener_res = compute_wiener_precompensation(t_linear, K, snr_param=1e-3, boundary_mode="symmetric")
    tikhonov_res = solve_tikhonov_fourier(t_linear, K, lambda_reg=1e-3, reg_type="gradient", boundary_mode="symmetric")
    p_cfg = InverseProblemConfig(lambda_smooth=1e-4, lambda_deviation=1e-4, boundary_mode="symmetric")
    s_cfg = ConstrainedSolverConfig(method="fista", max_iter=150, tol_step=1e-5, tol_obj=1e-6)
    constrained_res = solve_constrained_precompensation(t_linear, K, p_cfg, s_cfg)
    rl_res = solve_richardson_lucy(t_linear, K, num_iterations=30, boundary_mode="symmetric")

    ch, cw = t_linear.shape
    r0, r1 = ch // 2 - 60, ch // 2 + 60
    c0, c1 = cw // 2 - 60, cw // 2 + 60

    # -----------------------------------------------------------------------
    # Figure 1: Comparative Pre-Compensation Grid
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(3, 4, figsize=(16, 12), dpi=300)
    fig.patch.set_facecolor("white")

    axes[0, 0].imshow(linear_to_srgb(t_linear[r0:r1, c0:c1]), cmap="gray", vmin=0, vmax=1)
    axes[0, 0].set_title("(a) Target T (Pristine)", fontsize=11, fontweight="bold")

    psnr_un_lin = float(20.0 * np.log10(1.0 / np.sqrt(np.mean((ret_uncomp - t_linear) ** 2))))
    psnr_un_srgb = _srgb_psnr(t_linear, ret_uncomp)
    axes[0, 1].imshow(linear_to_srgb(ret_uncomp[r0:r1, c0:c1]), cmap="gray", vmin=0, vmax=1)
    axes[0, 1].set_title(
        f"(b) Forward Blur H(T)\nLin: {psnr_un_lin:.2f} dB | sRGB: {psnr_un_srgb:.2f} dB",
        fontsize=10, fontweight="bold",
    )

    im_diff = axes[0, 2].imshow(np.abs(ret_uncomp - t_linear)[r0:r1, c0:c1], cmap="inferno", vmin=0, vmax=0.5)
    axes[0, 2].set_title("(c) |H(T) - T| Error Map (Linear)", fontsize=10, fontweight="bold")
    plt.colorbar(im_diff, ax=axes[0, 2], fraction=0.046, pad=0.04)

    axes[0, 3].imshow(K, cmap="viridis")
    axes[0, 3].set_title(
        f"(d) Discrete Kernel K\n(+1.50 DS, k={kernel_res.kernel_radius_pixels}px)",
        fontsize=10, fontweight="bold",
    )

    axes[1, 0].imshow(linear_to_srgb(wiener_res.stimulus_clipped[r0:r1, c0:c1]), cmap="gray", vmin=0, vmax=1)
    axes[1, 0].set_title(f"(e) Wiener Stimulus U_W\nRaw OOB: {wiener_res.clipped_pixels_pct:.1f}%", fontsize=10, fontweight="bold")

    axes[1, 1].imshow(linear_to_srgb(tikhonov_res.stimulus_clipped[r0:r1, c0:c1]), cmap="gray", vmin=0, vmax=1)
    axes[1, 1].set_title(f"(f) Tikhonov Stimulus U_T\nRaw OOB: {tikhonov_res.clipped_pixels_pct:.1f}%", fontsize=10, fontweight="bold")

    axes[1, 2].imshow(linear_to_srgb(constrained_res.stimulus[r0:r1, c0:c1]), cmap="gray", vmin=0, vmax=1)
    axes[1, 2].set_title(
        f"(g) Constrained MFISTA U_C\n{constrained_res.iterations_run} iters ({constrained_res.convergence_status})",
        fontsize=10, fontweight="bold",
    )

    axes[1, 3].imshow(linear_to_srgb(rl_res.stimulus_clipped[r0:r1, c0:c1]), cmap="gray", vmin=0, vmax=1)
    axes[1, 3].set_title(f"(h) Richardson-Lucy U_RL\nIter=30 (Raw OOB: {rl_res.clipped_pixels_pct:.1f}%)", fontsize=10, fontweight="bold")

    axes[2, 0].imshow(linear_to_srgb(wiener_res.retinal_reconstruction[r0:r1, c0:c1]), cmap="gray", vmin=0, vmax=1)
    axes[2, 0].set_title(
        f"(i) Retinal H(U_W)\nLin: {wiener_res.psnr_db:.2f} | sRGB: {_srgb_psnr(t_linear, wiener_res.retinal_reconstruction):.2f} dB",
        fontsize=10, fontweight="bold",
    )

    axes[2, 1].imshow(linear_to_srgb(tikhonov_res.retinal_reconstruction[r0:r1, c0:c1]), cmap="gray", vmin=0, vmax=1)
    axes[2, 1].set_title(
        f"(j) Retinal H(U_T)\nLin: {tikhonov_res.psnr_db:.2f} | sRGB: {_srgb_psnr(t_linear, tikhonov_res.retinal_reconstruction):.2f} dB",
        fontsize=10, fontweight="bold",
    )

    axes[2, 2].imshow(linear_to_srgb(constrained_res.retinal_reconstruction[r0:r1, c0:c1]), cmap="gray", vmin=0, vmax=1)
    axes[2, 2].set_title(
        f"(k) Retinal H(U_C)\nLin: {constrained_res.psnr_db:.2f} | sRGB: {_srgb_psnr(t_linear, constrained_res.retinal_reconstruction):.2f} dB",
        fontsize=10, fontweight="bold",
    )

    axes[2, 3].imshow(linear_to_srgb(rl_res.retinal_reconstruction[r0:r1, c0:c1]), cmap="gray", vmin=0, vmax=1)
    axes[2, 3].set_title(
        f"(l) Retinal H(U_RL)\nLin: {rl_res.psnr_db:.2f} | sRGB: {_srgb_psnr(t_linear, rl_res.retinal_reconstruction):.2f} dB",
        fontsize=10, fontweight="bold",
    )

    for ax in axes.flat:
        ax.axis("off")

    fig.suptitle(
        "VISIONFREE Phase 5.4 — Inverse Optical Pre-Compensation Comparison\n"
        "[Synthetic Computational Simulation — Not Human Perceptual or Clinical Data]",
        fontsize=13, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig1_path = out_path / "phase54_precomp_comparison.png"
    plt.savefig(fig1_path, dpi=300)
    plt.close()
    saved["comparison"] = fig1_path

    # -----------------------------------------------------------------------
    # Figure 2: 1D Horizontal Edge Intensity Profiles
    # -----------------------------------------------------------------------
    slice_row = ch // 2
    x_range = np.arange(c0, c1)

    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    ax.plot(x_range, t_linear[slice_row, c0:c1], "k-", linewidth=2.5, label="Target T (Pristine)")
    ax.plot(x_range, ret_uncomp[slice_row, c0:c1], "r--", linewidth=1.8, label="Uncompensated H(T)")
    ax.plot(x_range, wiener_res.retinal_reconstruction[slice_row, c0:c1], "m:", linewidth=1.5, label="Clipped Wiener H(U_W)")
    ax.plot(x_range, tikhonov_res.retinal_reconstruction[slice_row, c0:c1], "c-.", linewidth=1.5, label="Clipped Tikhonov H(U_T)")
    ax.plot(x_range, constrained_res.retinal_reconstruction[slice_row, c0:c1], "g-", linewidth=2.0, label="Constrained MFISTA H(U_C)")

    ax.axhline(0.0, color="gray", linestyle="--", alpha=0.5)
    ax.axhline(1.0, color="gray", linestyle="--", alpha=0.5)
    ax.set_ylim(-0.08, 1.15)
    ax.set_xlabel("Horizontal Pixel Coordinate", fontsize=11)
    ax.set_ylabel("Linear Relative Luminance", fontsize=11)
    ax.set_title(
        "1D Horizontal Intensity Profiles Across Text Stroke (+1.50 DS)\n"
        "[Synthetic Computational Model — Demonstrating Halos vs. Bounded Convergence]",
        fontsize=12, fontweight="bold",
    )
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", framealpha=0.9)

    fig2_path = out_path / "phase54_edge_profiles.png"
    plt.savefig(fig2_path, dpi=300)
    plt.close()
    saved["edge_profiles"] = fig2_path

    # -----------------------------------------------------------------------
    # Figure 3: Regularization Sensitivity Sweep (Tikhonov & Constrained)
    # -----------------------------------------------------------------------
    lambdas = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    tik_psnrs_lin, con_psnrs_lin, tik_oob_pcts = [], [], []

    for lam in lambdas:
        t_res = solve_tikhonov_fourier(t_linear, K, lambda_reg=lam, reg_type="gradient", boundary_mode="symmetric")
        tik_psnrs_lin.append(t_res.psnr_db)
        tik_oob_pcts.append(t_res.clipped_pixels_pct)

        c_res = solve_constrained_precompensation(
            t_linear, K,
            InverseProblemConfig(lambda_smooth=lam, lambda_deviation=lam, boundary_mode="symmetric"),
            ConstrainedSolverConfig(method="fista", max_iter=150, tol_step=1e-5, tol_obj=1e-6),
        )
        con_psnrs_lin.append(c_res.psnr_db)

    fig, ax1 = plt.subplots(figsize=(9.5, 5.5), dpi=300)
    ax1.set_xlabel("Regularization Parameter lambda (log scale)", fontsize=11)
    ax1.set_ylabel("Retinal Linear-Light PSNR (dB)", color="tab:blue", fontsize=11)
    l1 = ax1.semilogx(lambdas, tik_psnrs_lin, "o-", color="tab:blue", linewidth=2.0, label="Clipped Tikhonov (Fourier)")
    l2 = ax1.semilogx(lambdas, con_psnrs_lin, "D-", color="tab:green", linewidth=2.0, label="Constrained MFISTA (Projected)")
    l3 = ax1.axhline(psnr_un_lin, color="black", linestyle="--", linewidth=1.4, label=f"Uncompensated H(T) ({psnr_un_lin:.2f} dB)")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.set_ylabel("Unconstrained Tikhonov Out-of-Bounds (%)", color="tab:red", fontsize=11)
    l4 = ax2.semilogx(lambdas, tik_oob_pcts, "s--", color="tab:red", linewidth=1.8, label="Tikhonov Clipped Pixels (%)")
    ax2.tick_params(axis="y", labelcolor="tab:red")

    lines = l1 + l2 + [l3] + l4
    labels = [ln.get_label() for ln in lines]
    ax1.legend(lines, labels, loc="center right", fontsize=9)

    plt.title(
        "Regularization Sensitivity Study (18pt Text, +1.50 DS Defocus)\n"
        "Clipped Unconstrained Tikhonov vs. Display-Constrained MFISTA",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    fig3_path = out_path / "phase54_regularization_sweep.png"
    plt.savefig(fig3_path, dpi=300)
    plt.close()
    saved["regularization_sweep"] = fig3_path

    # -----------------------------------------------------------------------
    # Figure 4: Display Bound Saturation Map
    # -----------------------------------------------------------------------
    stim_c = constrained_res.stimulus[r0:r1, c0:c1]
    sat_rgb = np.stack([linear_to_srgb(stim_c)] * 3, axis=-1)
    sat_rgb[stim_c <= 1e-4] = [0.1, 0.35, 0.95]       # Lower bound (0.0) in blue
    sat_rgb[stim_c >= 1.0 - 1e-4] = [0.9, 0.2, 0.2]   # Upper bound (1.0) in red

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), dpi=300)
    axes[0].imshow(linear_to_srgb(stim_c), cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("(a) Emitted Constrained Stimulus U_C (sRGB)", fontsize=11, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(sat_rgb)
    axes[1].set_title(
        f"(b) Active Display Bounds Map\nBlue = 0.0 ({constrained_res.lower_bound_saturation_pct:.1f}%), "
        f"Red = 1.0 ({constrained_res.upper_bound_saturation_pct:.1f}%)",
        fontsize=11, fontweight="bold",
    )
    axes[1].axis("off")

    plt.tight_layout()
    fig4_path = out_path / "phase54_saturation_maps.png"
    plt.savefig(fig4_path, dpi=300)
    plt.close()
    saved["saturation_maps"] = fig4_path

    # -----------------------------------------------------------------------
    # Figure 5: Documented Failure / Unsuitable Cases
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(14, 9), dpi=300)
    fail_specs = [
        ("text_sans_18pt_regular_bow.png", CANONICAL_SIMULATION_CASES[3], "Strong Defocus (+3.00 DS)"),
        ("line_crosshatch_w1_s8.png", CANONICAL_SIMULATION_CASES[2], "Nyquist Crosshatch (+1.50 DS)"),
        ("geom_checkerboard_med_16px.png", CANONICAL_SIMULATION_CASES[1], "Binary Checkerboard (+0.50 DS)"),
    ]
    for idx, (fname, fcase, label) in enumerate(fail_specs):
        fpath = Path("research/data/benchmarks/targets") / fname
        f_lin = srgb_to_linear(np.asarray(Image.open(fpath).convert("L"), dtype=np.float64) / 255.0)
        f_psf = compute_optical_case_psf(fcase)
        f_kern = create_image_psf_kernel(f_psf, SCENARIO_DESKTOP_STANDARD, subpixel_quadrature_samples=7).kernel
        f_op = ForwardBlurOperator(f_kern, boundary_mode="symmetric")
        f_un = f_op.forward(f_lin)
        f_con = solve_constrained_precompensation(
            f_lin, f_kern,
            InverseProblemConfig(1e-4, 1e-4, boundary_mode="symmetric"),
            ConstrainedSolverConfig("fista", max_iter=150),
        )
        p_un = _srgb_psnr(f_lin, f_un)
        p_con = _srgb_psnr(f_lin, f_con.retinal_reconstruction)

        axes[0, idx].imshow(linear_to_srgb(f_un[r0:r1, c0:c1]), cmap="gray", vmin=0, vmax=1)
        axes[0, idx].set_title(f"{label}\nUncompensated H(T)\nsRGB PSNR: {p_un:.2f} dB", fontsize=10, fontweight="bold")
        axes[0, idx].axis("off")

        axes[1, idx].imshow(linear_to_srgb(f_con.retinal_reconstruction[r0:r1, c0:c1]), cmap="gray", vmin=0, vmax=1)
        axes[1, idx].set_title(
            f"Constrained H(U_C)\nsRGB PSNR: {p_con:.2f} dB (Gain: {p_con - p_un:+.2f} dB)",
            fontsize=10, fontweight="bold",
        )
        axes[1, idx].axis("off")

    fig.suptitle(
        "Documented Failure / Unsuitable Compensation Scenarios\n"
        "[OTF Null Erasure & Binary Boundary Gamut Saturation Prevent Effective Recovery]",
        fontsize=12, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig5_path = out_path / "phase54_failure_cases.png"
    plt.savefig(fig5_path, dpi=300)
    plt.close()
    saved["failure_cases"] = fig5_path

    return saved


if __name__ == "__main__":
    outs = generate_all_phase54_visualizations()
    for name, path in outs.items():
        print(f"Generated {name}: {path}")
