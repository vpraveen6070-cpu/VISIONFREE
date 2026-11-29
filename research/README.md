# VISIONFREE Research Workspace
## Phase 5: Computational Optics, Forward Simulation & Inverse Pre-Compensation

**Parent Project:** VISIONFREE (`Chrome Extension v0.4.1` + `Phase 5.0–5.4 Computational Optics Research`)  
**Directory:** `VISIONFREE/research/`  
**Scope:** Strictly offline computational optics modeling and deterministic synthetic benchmarks. **Not a medical device or clinical tool.**

---

## 1. Purpose of the Research Workspace

This isolated Python workspace hosts offline computational optics, Fourier diffraction modeling, forward blur simulation, inverse pre-compensation optimization, and reproducible benchmark harnesses for the VISIONFREE project.

Its scientific objective in Phase 5 is to evaluate whether display-constrained image pre-compensation on ordinary 2D displays can improve retinal-plane contrast reconstruction under paraxial defocus and astigmatism, and to map the physical, dynamic-range, and optical cutoff limits of 2D screen pre-filtering.

### Key Architectural Boundaries:
- **Strictly Offline & Decoupled:** Zero runtime dependency on or modification to Chrome extension files (`manifest.json`, `background/`, `core/`, `content/`, `options/`).
- **Zero Personal Prescription Access:** All experiments use canonical synthetic optical prescriptions and generated `512x512` synthetic targets.
- **Reproducible Science:** Fixed seed (`seed=42`), deterministic dataset manifests with SHA-256 checksums, and explicit distinction between computational array metrics and human perceptual or clinical outcomes.

---

## 2. Implemented Modules (`research/src/visionfree_research/`)

- **Dataset Generation & Integrity (Phase 5.0):**
  - [`dataset_generator.py`](src/visionfree_research/dataset_generator.py) — Deterministic generator producing 42 `512x512` 8-bit grayscale sRGB PNG targets.
  - [`dataset_manifest.py`](src/visionfree_research/dataset_manifest.py) — SHA-256 verification and manifest management.
- **Wavefront & Fourier Optics Engine (`optics/`, Phases 5.1–5.2):**
  - [`power_vectors.py`](src/visionfree_research/optics/power_vectors.py) — Sphero-cylindrical transposition and Thibos $(M, J_0, J_{45})$ power vectors.
  - [`wavefront.py`](src/visionfree_research/optics/wavefront.py) & [`pupil.py`](src/visionfree_research/optics/pupil.py) — Quadratic wavefront OPD and complex exit pupil coordinates.
  - [`sampling.py`](src/visionfree_research/optics/sampling.py) & [`fourier_optics.py`](src/visionfree_research/optics/fourier_optics.py) — Nyquist pupil grid selection and Fraunhofer PSF/OTF/MTF/PTF propagation.
  - [`synthetic_cases.py`](src/visionfree_research/optics/synthetic_cases.py), [`visualize_wavefront.py`](src/visionfree_research/optics/visualize_wavefront.py), [`visualize_fourier.py`](src/visionfree_research/optics/visualize_fourier.py).
- **Forward Simulation & Inverse Pre-Compensation (`simulation/`, Phases 5.3–5.4):**
  - [`photometry.py`](src/visionfree_research/simulation/photometry.py) — Exact piecewise IEC 61966-2-1 sRGB $\leftrightarrow$ linear luminance transforms.
  - [`display_geometry.py`](src/visionfree_research/simulation/display_geometry.py) — Paraxial display-to-retina sampling pitch scaling.
  - [`psf_kernel.py`](src/visionfree_research/simulation/psf_kernel.py) — $7 \times 7$ subpixel midpoint quadrature PSF kernel integration.
  - [`convolution.py`](src/visionfree_research/simulation/convolution.py) & [`forward_model.py`](src/visionfree_research/simulation/forward_model.py) — Forward optical blur simulation pipeline (`symmetric`, `reflect`, `constant`).
  - [`inverse_operators.py`](src/visionfree_research/simulation/inverse_operators.py) & [`inverse_problem.py`](src/visionfree_research/simulation/inverse_problem.py) — Verified linear/affine forward operators, boundary fold-back adjoints, discrete gradient/divergence operators, and analytical Lipschitz bounds.
  - [`wiener_precomp.py`](src/visionfree_research/simulation/wiener_precomp.py), [`tikhonov.py`](src/visionfree_research/simulation/tikhonov.py), [`richardson_lucy.py`](src/visionfree_research/simulation/richardson_lucy.py) — Reference deconvolution baselines.
  - [`constrained_precomp.py`](src/visionfree_research/simulation/constrained_precomp.py) — Display-constrained bounded convex optimization (PGD & Monotone FISTA, $0 \le U \le 1$).
  - [`experiments.py`](src/visionfree_research/simulation/experiments.py), [`experiments_precomp.py`](src/visionfree_research/simulation/experiments_precomp.py), [`visualize_forward.py`](src/visionfree_research/simulation/visualize_forward.py), [`visualize_precomp.py`](src/visionfree_research/simulation/visualize_precomp.py).

---

## 3. Dual Python Research Environments

Both environments are excluded in [`research/.gitignore`](.gitignore) and preserved cleanly:

1. **Primary Python 3.14 Environment (`research/.venv314/`):** Python `3.14.10` (`arm64`), lockfile [`requirements-py314-lock.txt`](requirements-py314-lock.txt) (`numpy==2.5.5`, `scipy==1.18.1`, `matplotlib==3.11.2`, `pillow==13.0.0`, `scikit-image==0.26.0`, `pytest==9.2.0`).
2. **Legacy Python 3.9 Environment (`research/.venv/`):** Python `3.9.6` (`arm64`), lockfile [`requirements-lock.txt`](requirements-lock.txt) (`numpy==2.0.2`, `scipy==1.13.1`, `matplotlib==3.9.4`, `pillow==11.3.0`, `scikit-image==0.24.0`, `pytest==8.4.2`).

### Activation & Test Commands:

```bash
# macOS / Linux (Python 3.14 recommended)
PYTHONPATH=research/src research/.venv314/bin/pytest research/tests/ -v

# macOS / Linux (Legacy Python 3.9)
PYTHONPATH=research/src research/.venv/bin/pytest research/tests/ -v
```

```powershell
# Windows setup (PowerShell)
py -3.14 -m venv research\.venv314
.\research\.venv314\Scripts\Activate.ps1
pip install -r research\requirements-py314-lock.txt
$env:PYTHONPATH="research\src"
pytest research\tests\ -v
```

---

## 4. Reproducing Benchmarks & Visualizations

All benchmark results and figures are saved under `research/results/` (Git-ignored):

```bash
# Run complete Phase 5.4 benchmark (all 42 targets x 6 optical cases + regularization sweep)
PYTHONPATH=research/src research/.venv314/bin/python -m visionfree_research.simulation.experiments_precomp

# Generate Phase 5.4 300-DPI figures
PYTHONPATH=research/src research/.venv314/bin/python -m visionfree_research.simulation.visualize_precomp
```

Configuration is controlled by [`research/configs/phase54_benchmark_config.json`](configs/phase54_benchmark_config.json).

---

## 5. Research Documentation

- [`research/docs/PHASE51_MATHEMATICAL_FOUNDATIONS.md`](docs/PHASE51_MATHEMATICAL_FOUNDATIONS.md)
- [`research/docs/PHASE52_DIFFRACTION_AND_FOURIER_OPTICS.md`](docs/PHASE52_DIFFRACTION_AND_FOURIER_OPTICS.md)
- [`research/docs/PHASE53_FORWARD_BLUR_SIMULATION.md`](docs/PHASE53_FORWARD_BLUR_SIMULATION.md)
- [`research/docs/PHASE54_INVERSE_PRECOMPENSATION.md`](docs/PHASE54_INVERSE_PRECOMPENSATION.md)
- Top-level reports in `docs/`: [`FINAL_SYSTEM_ARCHITECTURE.md`](../docs/FINAL_SYSTEM_ARCHITECTURE.md), [`FINAL_RESEARCH_REPORT.md`](../docs/FINAL_RESEARCH_REPORT.md), [`FINAL_VALIDATION_REPORT.md`](../docs/FINAL_VALIDATION_REPORT.md), [`SCIENTIFIC_LIMITATIONS_AND_SAFETY.md`](../docs/SCIENTIFIC_LIMITATIONS_AND_SAFETY.md).
