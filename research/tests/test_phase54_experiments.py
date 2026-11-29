"""
test_phase54_experiments.py — Integration tests for Phase 5.4 Pre-Compensation Experiments.
Part of VISIONFREE Phase 5.4: Inverse Optical Pre-Compensation Engine.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from visionfree_research.simulation.constrained_precomp import (
    ConstrainedSolverConfig,
    solve_constrained_precompensation,
)
from visionfree_research.simulation.display_geometry import SCENARIO_DESKTOP_STANDARD
from visionfree_research.simulation.experiments import (
    CANONICAL_SIMULATION_CASES,
    compute_optical_case_psf,
)
from visionfree_research.simulation.experiments_precomp import (
    compute_comprehensive_metrics,
    run_precompensation_experiments,
)
from visionfree_research.simulation.inverse_operators import ForwardBlurOperator
from visionfree_research.simulation.inverse_problem import InverseProblemConfig
from visionfree_research.simulation.psf_kernel import create_image_psf_kernel


class TestPhase54ExperimentsIntegration:
    """Integration and benchmark immutability tests for Phase 5.4."""

    def test_benchmark_targets_immutability(self) -> None:
        """Verify that all 42 source benchmark targets remain bit-for-bit pristine."""
        manifest_path = Path("research/data/benchmarks/dataset_manifest.json")
        assert manifest_path.exists(), "Benchmark dataset manifest is missing"

        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        targets = manifest["images"]
        assert len(targets) == 42, f"Expected 42 benchmark targets, found {len(targets)}"

        for item in targets:
            fname = item["filename"]
            expected_hash = item["sha256"]
            img_path = Path("research/data/benchmarks/targets") / fname
            assert img_path.exists(), f"Target image missing: {fname}"

            hasher = hashlib.sha256()
            with open(img_path, "rb") as f:
                while chunk := f.read(65536):
                    hasher.update(chunk)
            actual_hash = hasher.hexdigest()
            assert actual_hash == expected_hash, f"SHA-256 hash mismatch for {fname}!"

    def test_constrained_precompensation_improves_retinal_fidelity(self) -> None:
        """
        Verify that on mild/moderate defocus (+1.50 DS), display-constrained
        pre-compensation achieves higher retinal PSNR and lower RMSE than uncompensated forward blur.
        """
        case_cfg = CANONICAL_SIMULATION_CASES[2]  # +1.50 DS
        psf = compute_optical_case_psf(case_cfg)
        kernel_res = create_image_psf_kernel(psf, SCENARIO_DESKTOP_STANDARD, subpixel_quadrature_samples=7)
        K = kernel_res.kernel
        op = ForwardBlurOperator(K, boundary_mode="symmetric")

        # Synthetic target: black box on white background
        target = np.ones((48, 48), dtype=np.float64)
        target[16:32, 16:32] = 0.0

        # Uncompensated retinal blur
        ret_uncomp = op.forward(target)
        metrics_uncomp = compute_comprehensive_metrics(target, ret_uncomp, target)

        # Constrained pre-compensation
        p_cfg = InverseProblemConfig(lambda_smooth=1e-4, lambda_deviation=1e-4, boundary_mode="symmetric")
        s_cfg = ConstrainedSolverConfig(method="fista", max_iter=40)
        res_c = solve_constrained_precompensation(target, K, p_cfg, s_cfg)
        metrics_c = compute_comprehensive_metrics(target, res_c.retinal_reconstruction, res_c.stimulus)

        # Verify constrained reconstruction achieves strictly lower RMSE and higher PSNR
        assert metrics_c["rmse_linear"] < metrics_uncomp["rmse_linear"], (
            f"Constrained RMSE ({metrics_c['rmse_linear']:.4f}) not better than uncompensated ({metrics_uncomp['rmse_linear']:.4f})"
        )
        assert metrics_c["psnr_linear_db"] > metrics_uncomp["psnr_linear_db"], (
            f"Constrained linear PSNR ({metrics_c['psnr_linear_db']:.2f}dB) not higher than uncompensated ({metrics_uncomp['psnr_linear_db']:.2f}dB)"
        )
        assert metrics_c["psnr_srgb_db"] > metrics_uncomp["psnr_srgb_db"]
        # Verify stimulus strictly obeys display bounds
        assert np.min(res_c.stimulus) >= 0.0
        assert np.max(res_c.stimulus) <= 1.0

    def test_small_experiment_harness_run(self, tmp_path: Path) -> None:
        """Run the pre-compensation harness over 1 target and 1 optical case."""
        manifest = run_precompensation_experiments(
            targets_dir="research/data/benchmarks/targets",
            output_dir=tmp_path / "phase54_test",
            selected_targets=["text_sans_10pt_regular_bow.png"],
            optical_cases=[CANONICAL_SIMULATION_CASES[0]],  # Case 0
            verbose=False,
        )
        assert manifest["total_experiments_count"] == 1
        assert (tmp_path / "phase54_test" / "phase54_benchmark_results.csv").exists()
        assert (tmp_path / "phase54_test" / "phase54_benchmark_manifest.json").exists()
        res = manifest["results"][0]
        assert "metrics_uncompensated" in res
        assert "psnr_linear_db" in res["metrics_uncompensated"]
        assert "psnr_srgb_db" in res["metrics_uncompensated"]
        assert "metrics_wiener" in res
        assert "metrics_tikhonov" in res
        assert "metrics_constrained" in res
        assert "metrics_richardson_lucy" in res
