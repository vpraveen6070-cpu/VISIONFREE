# VISIONFREE — Final System Architecture

**Version:** Release v1.0 Architecture (Chrome Extension v0.4.1 + Research Engine Phases 5.0–5.4)  
**Repository:** `VISIONFREE`  

---

## 1. High-Level Architectural Separation

VISIONFREE is engineered with a strict **two-tier decoupled architecture**:
1. **Tier A — Chrome Extension (`manifest.json`, `background/`, `core/`, `options/`, `content/`)**: Pure client-side HTML/CSS/JS running Manifest V3. Applies reversible DOM typographic adaptation, isolated profile storage, manual screen calibration, and experimental self-assessment tasks.
2. **Tier B — Offline Computational Optics Research Platform (`research/`)**: Isolated scientific Python stack (3.14.10 & 3.9.6) implementing refractive power vectors, Fourier wave optics, paraxial display-to-retina forward blur simulation, and display-constrained inverse optical pre-compensation.

```mermaid
flowchart TD
    subgraph TierA["Tier A: Chrome Extension (Manifest V3 - Offline Browser Client)"]
        UI["Options Tab Workspace\n(options.html / options.js)"]
        Storage["Local Storage + Sanitizer\n(core/storage.js, core/profiles.js)"]
        Assess["Calibration & Tasks\n(core/assessment.js)"]
        SW["Background Service Worker\n(background/service-worker.js)"]
        DOM["In-Page Content Engine\n(content/content.js, styler.js, observer.js)"]
        UI <--> Storage
        UI <--> Assess
        Storage -->|"sanitizeDisplayPreferences()\nONLY CSS spacing/contrast"| SW
        SW -->|"Tabs Messaging (No Rx Data)"| DOM
    end

    subgraph TierB["Tier B: Offline Computational Optics Research (Python 3.14 / 3.9)"]
        Data["42 Synthetic Targets\n(512x512 sRGB PNG + SHA-256)"]
        P51["Phase 5.1: Power Vectors & Wavefront\n(optics/power_vectors.py, wavefront.py, pupil.py)"]
        P52["Phase 5.2: Fraunhofer Diffraction\n(optics/sampling.py, fourier_optics.py)"]
        P53["Phase 5.3: Forward Optical Blur\n(simulation/photometry.py, display_geometry.py,\npsf_kernel.py, convolution.py, forward_model.py)"]
        P54["Phase 5.4: Inverse Pre-Compensation\n(simulation/inverse_operators.py, inverse_problem.py,\nwiener_precomp.py, tikhonov.py, constrained_precomp.py)"]
        Eval["Reproducible Benchmark & Plots\n(simulation/experiments_precomp.py, visualize_precomp.py)"]

        P51 --> P52 --> P53 --> P54
        Data --> P53
        Data --> P54
        P54 --> Eval
    end
```

Notice the **air-gapped boundary**: Tier B contains **zero** imports or runtime access to Tier A, personal prescription records, or live webpage DOMs, and Tier A contains **no** inverse image filtering or WebGL canvas interception.

---

## 2. Chrome Extension Component Architecture (Phases 1–4.1)

### 2.1 Module Responsibilities

| File | Phase | Role |
| :--- | :---: | :--- |
| [`manifest.json`](../manifest.json) | 1 | Manifest V3 config (`v0.4.1`); requests only `storage`, `activeTab`, `scripting`; sets `open_in_tab: true` with zero `default_popup`. |
| [`background/service-worker.js`](../background/service-worker.js) | 1–3 | Handles `chrome.action.onClicked`, per-tab state via `chrome.storage.session`, URL safety filtering (`isInjectableUrl`), programmatic script injection, and live preference broadcasting. |
| [`core/profiles.js`](../core/profiles.js) | 2 | Vision profile schema v2.0.0, SPH/CYL/Axis ophthalmic validation rules, and four neutral display presets. |
| [`core/storage.js`](../core/storage.js) | 2–4 | Access control (`TRUSTED_CONTEXTS`), profile/assessment CRUD, schema migration, and strict outbound `sanitizeDisplayPreferences()` whitelist. |
| [`core/assessment.js`](../core/assessment.js) | 4–4.1 | Manual 100 mm ruler calibration math (`px/mm`), visual angle trigonometry, 5×5 experimental Tumbling E SVG builder, IEC 61966-2-1 sRGB contrast encoder, and 86-word passage WPM/comprehension logic. |
| [`content/styler.js`](../content/styler.js) | 3 | Injects `#visionfree-engine-style` scoped under `:root[data-visionfree-active="true"]` with CSS variables and interactive/code/media exemptions; guarantees complete cleanup on `remove()`. |
| [`content/observer.js`](../content/observer.js) | 3 | Debounced (150 ms) `MutationObserver` maintaining styling across SPA client-side route transitions without self-mutation loops. |
| [`content/content.js`](../content/content.js) | 3 | In-page message coordinator (`PING`, `ACTIVATE`, `DEACTIVATE`, `UPDATE_SETTINGS`, `GET_STATUS`). |
| [`options/options.html`](../options/options.html) / [`options.js`](../options/options.js) / [`options.css`](../options/options.css) | 2–4 | Full-page tab workspace: Tab 1 (Profile Management & Typographic Preferences) and Tab 2 (Calibration & Visual Tasks). |

### 2.2 Privacy & Trust Boundary Data Flow

```mermaid
sequenceDiagram
    participant Options as Options Tab (Trusted Context)
    participant Local as chrome.storage.local (TRUSTED_CONTEXTS)
    participant SW as Service Worker (Trusted Context)
    participant Page as Content Scripts (Host Webpage Context)

    Options->>Local: Save Profile (Preferences + Optional Rx SPH/CYL/Axis)
    Options->>Local: Save Assessment Records (Calibration, Tasks)
    Local-->>SW: Storage change event or Toolbar click
    SW->>SW: sanitizeDisplayPreferences() strips Rx & Assessments
    SW->>Page: sendMessage({ action: "ACTIVATE", settings: { lineSpacing, letterSpacing, fontWeightDelta, highContrastText } })
    Page->>Page: VisionFreeStyler.apply(settings) + VisionFreeObserver.start()
```

---

## 3. Computational Optics Research Architecture (Phases 5.0–5.4)

### 3.1 Package Structure (`research/src/visionfree_research/`)

1. **Benchmark Dataset (`dataset_generator.py`, `dataset_manifest.json`):**
   - Deterministically generates 42 synthetic `512x512` 8-bit grayscale sRGB PNG images across 5 target categories (`text`, `line`, `geom`, `contrast`, `edge`) with `seed=42`, verified by SHA-256 checksums in [`research/data/benchmarks/dataset_manifest.json`](../research/data/benchmarks/dataset_manifest.json).
2. **Optical Mathematics & Diffraction (`optics/`):**
   - [`power_vectors.py`](../research/src/visionfree_research/optics/power_vectors.py): Converts synthetic prescriptions (`SPH`, `CYL`, `Axis`) into Thibos $(M, J_0, J_{45})$ power vectors and $2 \times 2$ symmetric dioptric power matrices $F$.
   - [`wavefront.py`](../research/src/visionfree_research/optics/wavefront.py): Evaluates quadratic wavefront OPD $W(x_p, y_p) = \frac{1}{2} \mathbf{x}_p^T F \mathbf{x}_p$ in meters.
   - [`pupil.py`](../research/src/visionfree_research/optics/pupil.py) & [`sampling.py`](../research/src/visionfree_research/optics/sampling.py): Constructs exit pupil grids and selects power-of-two FFT sizes obeying Nyquist phase-gradient bounds $\Delta x_p < \frac{\lambda}{2 r_p |\Delta D|}$.
   - [`fourier_optics.py`](../research/src/visionfree_research/optics/fourier_optics.py): Computes Fraunhofer propagation, integrated energy-normalized PSF, OTF, MTF, and PTF with zero-padding.
   - [`synthetic_cases.py`](../research/src/visionfree_research/optics/synthetic_cases.py), [`visualize_wavefront.py`](../research/src/visionfree_research/optics/visualize_wavefront.py), [`visualize_fourier.py`](../research/src/visionfree_research/optics/visualize_fourier.py): Canonical test configurations and technical figure generation.
3. **Forward Blur & Inverse Pre-Compensation (`simulation/`):**
   - [`photometry.py`](../research/src/visionfree_research/simulation/photometry.py): Vectorized exact IEC 61966-2-1 sRGB $\leftrightarrow$ linear luminance transforms.
   - [`display_geometry.py`](../research/src/visionfree_research/simulation/display_geometry.py): Paraxial screen-to-retina pitch scaling $\Delta x_{\text{retinal}} = \Delta x_{\text{screen}} \cdot (f_{\text{eye}} / d_{\text{view}})$.
   - [`psf_kernel.py`](../research/src/visionfree_research/simulation/psf_kernel.py): $7 \times 7$ subpixel midpoint quadrature cell integration and dynamic radius selection ($\ge 99.9\%$ computational window energy).
   - [`convolution.py`](../research/src/visionfree_research/simulation/convolution.py) & [`forward_model.py`](../research/src/visionfree_research/simulation/forward_model.py): Linear-light 2D convolution (`symmetric`, `reflect`, `constant`), direct-vs-FFT equivalence ($< 10^{-14}$), and end-to-end Phase 5.3 forward simulation.
   - [`inverse_operators.py`](../research/src/visionfree_research/simulation/inverse_operators.py): `ForwardBlurOperator` with exact linear vs. affine decomposition (`cval != 0`), cached FFT/direct evaluation, vectorized exact boundary-fold adjoints ($< 10^{-14}$), spectral norm power iteration, and exact discrete gradient/divergence adjoints.
   - [`inverse_problem.py`](../research/src/visionfree_research/simulation/inverse_problem.py): Constrained optimization formulation $J(U)$ and verified Lipschitz constant $L \le \|H^* H\|_2 \|W\|_\infty^2 + 2\lambda_s \|\nabla^* \nabla\|_2 + 2\lambda_d$.
   - [`wiener_precomp.py`](../research/src/visionfree_research/simulation/wiener_precomp.py), [`tikhonov.py`](../research/src/visionfree_research/simulation/tikhonov.py), [`richardson_lucy.py`](../research/src/visionfree_research/simulation/richardson_lucy.py): Frequency-domain Wiener, Fourier/CG Tikhonov (`identity`, `gradient`, `laplacian`), and $H^*(\mathbf{1})$-normalized Richardson–Lucy comparison baselines.
   - [`constrained_precomp.py`](../research/src/visionfree_research/simulation/constrained_precomp.py): Bounded solver (`PGD` & Monotone `FISTA`) with per-iteration projection $\Pi_{[0, 1]}$, KKT gradient mapping norm, runtime, and peak memory diagnostics.
   - [`experiments.py`](../research/src/visionfree_research/simulation/experiments.py), [`experiments_precomp.py`](../research/src/visionfree_research/simulation/experiments_precomp.py), [`visualize_forward.py`](../research/src/visionfree_research/simulation/visualize_forward.py), [`visualize_precomp.py`](../research/src/visionfree_research/simulation/visualize_precomp.py): Reproducible experimental runners and 300 DPI plotting suites configured by [`research/configs/phase54_benchmark_config.json`](../research/configs/phase54_benchmark_config.json).

### 3.2 Mathematical Processing Pipeline

```mermaid
flowchart LR
    T_srgb["Target T (sRGB 8-bit)"] -->|"IEC 61966-2-1 Inverse"| T_lin["Target T (Linear [0, 1])"]
    Rx["Synthetic Rx (S, C, Axis)"] -->|"Thibos (M, J0, J45)"| WF["Quadratic Wavefront OPD"]
    WF -->|"Phase + Nyquist Grid"| PSF["Fourier PSF(x, y)"]
    Geom["Display Pitch & Distance"] -->|"Paraxial Ratio f/d"| Kern["7x7 Quadrature Kernel K"]
    PSF --> Kern
    Kern --> Op["Forward/Adjoint Operator H, H*"]
    T_lin --> Opt["Bounded MFISTA Solver\n0 <= U <= 1"]
    Op --> Opt
    Opt -->|"Stimulus U [0, 1]"| Fwd["Retinal Simulation H(U)"]
    Fwd -->|"IEC 61966-2-1 Forward"| Eval["Linear & sRGB Metrics\n(PSNR, SSIM, Saturation, Halo)"]
```

---

## 4. Dependency & Toolchain Overview

| Component | Environment / Runtime | Pinned Dependencies | Verification Tools |
| :--- | :--- | :--- | :--- |
| **Chrome Extension** | Chromium MV3 + Node `v22.23.1` | Zero external NPM packages (pure vanilla JS/CSS/HTML) | `node tests/test_all_phases.js`, `node tests/test_phase4.js` |
| **Research Primary** | `research/.venv314/` (`Python 3.14.10`, `arm64`) | `numpy==2.5.5`, `scipy==1.18.1`, `matplotlib==3.11.2`, `pillow==13.0.0`, `scikit-image==0.26.0`, `pytest==9.2.0` | [`requirements-py314-lock.txt`](../research/requirements-py314-lock.txt) |
| **Research Legacy** | `research/.venv/` (`Python 3.9.6`, `arm64`) | `numpy==2.0.2`, `scipy==1.13.1`, `matplotlib==3.9.4`, `pillow==11.3.0`, `scikit-image==0.24.0`, `pytest==8.4.2` | [`requirements-lock.txt`](../research/requirements-lock.txt) |
