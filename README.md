# VISIONFREE

**Accessible Web Typography Chrome Extension (`v0.4.1`, Phases 1–4.1) & Offline Computational Optics Research Platform (Phases 5.0–5.4)**

> [!WARNING]
> **EXPERIMENTAL RESEARCH PROTOTYPE — NOT A MEDICAL DEVICE OR CLINICAL TOOL**  
> VISIONFREE does **not** diagnose ocular pathology, cure or treat myopia/astigmatism/presbyopia, replace prescribed spectacles or contact lenses, or guarantee improved human visual acuity or reading speed. All Phase 5 optical simulations evaluate synthetic monochromatic computational models on `512x512` test images (`seed=42`), not human participants. See [`docs/SCIENTIFIC_LIMITATIONS_AND_SAFETY.md`](docs/SCIENTIFIC_LIMITATIONS_AND_SAFETY.md).

---

## 1. Project Overview & Problem Statement

Digital screens force readers with varied visual preferences and refractive errors into uniform default typography and optical viewing conditions. At the same time, computational display literature frequently proposes software "blur pre-compensation" without rigorously bounding pixel luminance ($0 \le U \le 1$) or auditing mathematical adjoints, boundary padding, and linear-light photometry.

VISIONFREE addresses both domains safely across a **strictly decoupled two-tier architecture**:
1. **Tier A — Chrome Extension (`v0.4.1`, Manifest V3):** Gives users reversible, in-page typographic readability controls (line spacing, letter spacing, font-weight adjustments, contrast toggling), isolated profile storage, manual physical display calibration (`100 mm` ruler), and non-clinical self-observation tasks.
2. **Tier B — Offline Computational Optics Engine (`research/`, Phases 5.0–5.4):** Evaluates mathematically from first principles whether bounded ($0 \le U \le 1$) inverse optical pre-compensation on ordinary 2D displays can improve retinal-plane contrast reconstruction under paraxial defocus and astigmatism—and maps exact physical OTF nulls and hardware gamut limits where compensation fails.

---

## 2. Two-Tier System Architecture

- **Chrome Extension (Client Browser, Phases 1–4.1):** Pure vanilla HTML/CSS/JS running offline with minimal permissions (`storage`, `activeTab`, `scripting`). User profiles stay isolated in `TRUSTED_CONTEXTS`; host webpages receive only four CSS typography fields.
- **Offline Research Platform (`research/`, Phases 5.0–5.4):** Completely air-gapped from browser APIs, webpage DOMs, and personal user storage. Consumes only deterministic synthetic `512x512` targets and canonical synthetic prescriptions.

Read the full architectural specification and Mermaid diagrams in [`docs/FINAL_SYSTEM_ARCHITECTURE.md`](docs/FINAL_SYSTEM_ARCHITECTURE.md).

---

## 3. Chrome Extension Functionality (Phases 1–4.1)

| Component | Module(s) | Capabilities Implemented |
| :--- | :--- | :--- |
| **Extension Manifest** | [`manifest.json`](manifest.json) | Manifest V3 (`v0.4.1`), zero external CDN/network calls, full-tab Options Workspace (`open_in_tab: true`). |
| **Profile & Validation Schema** | [`core/profiles.js`](core/profiles.js) | Profile Schema `v2.0.0`, optional SPH/CYL/Axis ophthalmic validation, and four neutral display presets (`Standard Reading`, `Spacious Reading`, `High Contrast`, `Compact Reading`). |
| **Storage & Trust Sanitizer** | [`core/storage.js`](core/storage.js) | Configures `chrome.storage.local` to `TRUSTED_CONTEXTS`, migrates legacy schemas safely, and filters all outbound DOM messages through `sanitizeDisplayPreferences()`. |
| **Service Worker** | [`background/service-worker.js`](background/service-worker.js) | Per-tab session state (`chrome.storage.session`), URL safety gating (`isInjectableUrl`), programmatic script injection, and live preference syncing. |
| **Reversible DOM Engine** | [`content/styler.js`](content/styler.js), [`content/observer.js`](content/observer.js), [`content/content.js`](content/content.js) | Scoped CSS stylesheet (`#visionfree-engine-style`) preserving interactive UI, code blocks, SVG/media, plus debounced (`150 ms`) SPA `MutationObserver` and instant cleanup on disable. |
| **Calibration & Tasks Workspace** | [`options/options.html`](options/options.html), [`options/options.js`](options/options.js), [`core/assessment.js`](core/assessment.js) | Manual `100 mm` ruler screen scaling (`px/mm`), zoom/resolution change warnings, non-clinical `5x5` Tumbling E SVG visual threshold check, IEC 61966-2-1 sRGB contrast step task, and an **86-word** timed reading passage with comprehension questions (`WPM`, accuracy). |

---

## 4. Offline Computational Optics Research Engine (Phases 5.0–5.4)

- **Phase 5.0 (`dataset_generator.py`, `dataset_manifest.json`):** Deterministic `seed=42` benchmark suite of **42 synthetic `512x512` 8-bit grayscale sRGB PNGs** verified by SHA-256 checksums across 5 image categories (`text`: 13, `line`: 9, `contrast`: 8, `geometric`: 7, `edge`: 5).
- **Phase 5.1 (`optics/`):** Thibos $(M, J_0, J_{45})$ power vectors, $2 \times 2$ dioptric power matrix $F$, and quadratic exit-pupil wavefront OPD (`power_vectors.py`, `wavefront.py`, `pupil.py`).
- **Phase 5.2 (`optics/sampling.py`, `optics/fourier_optics.py`):** Nyquist phase-gradient pupil sampling and Fraunhofer PSF/OTF/MTF/PTF propagation; Airy first dark ring verified at `2.8509783708354544 µm` with `0.0044%`–`0.0062%` cubic-spline error, and Duffieux MTF max error `< 8.0e-4`.
- **Phase 5.3 (`simulation/photometry.py`, `display_geometry.py`, `psf_kernel.py`, `convolution.py`, `forward_model.py`):** Exact IEC 61966-2-1 sRGB $\leftrightarrow$ linear-light conversion, paraxial screen-to-retina scaling (`desktop_standard`, `laptop_highdpi`, `mobile_smartphone`), $7 \times 7$ subpixel midpoint quadrature PSF kernel integration ($\ge 99.9\%$ computational window energy), and verified direct/FFT convolution (`< 1e-14`).
- **Phase 5.4 & 5.4.1 Audit (`simulation/inverse_operators.py`, `inverse_problem.py`, `wiener_precomp.py`, `tikhonov.py`, `richardson_lucy.py`, `constrained_precomp.py`, `experiments_precomp.py`):**
  - Exact linear/affine decomposition $H(U) = H_0(U) + b$ with vectorized fold-back adjoints (`< 1e-14`), per-shape spectral norms, exact global Lipschitz constant (`< 16 * lambda_s` smoothness term), $H_0^*(\mathbf{1})$-normalized Richardson–Lucy, and **Monotone FISTA (`MFISTA`)** enforcing $0.0 \le U \le 1.0$ inside every iteration.

---

## 5. Technology Stack

| Layer | Technologies & Pinned Versions |
| :--- | :--- |
| **Chrome Extension** | Chrome Manifest V3, Vanilla JavaScript (ES6+), HTML5, CSS3, Node.js `v22.23.1` (test runner, zero runtime NPM dependencies) |
| **Python 3.14 (Primary Research)** | `Python 3.14.10` (`arm64`), `numpy==2.5.5`, `scipy==1.18.1`, `matplotlib==3.11.2`, `pillow==13.0.0`, `scikit-image==0.26.0`, `pytest==9.2.0` |
| **Python 3.9 (Legacy Compat.)** | `Python 3.9.6` (`arm64`), `numpy==2.0.2`, `scipy==1.13.1`, `matplotlib==3.9.4`, `pillow==11.3.0`, `scikit-image==0.24.0`, `pytest==8.4.2` |

---

## 6. Repository Structure

```text
VISION FREE/
├── manifest.json                         # Chrome Manifest V3 descriptor (v0.4.1)
├── README.md                             # Project overview, setup, and usage guide
├── PHASE5_RESEARCH_PLAN.md               # Original Phase 5 research governance & plan
├── assets/icons/                         # Extension icons (16, 48, 128 px)
├── background/service-worker.js          # MV3 background service worker & injection coordinator
├── content/                              # In-page DOM styler, SPA MutationObserver, controller
├── core/                                 # Profiles (v2.0.0), TRUSTED_CONTEXTS storage, assessment math
├── options/                              # Full-tab Workspace UI (Profiles & Calibration/Tasks)
├── tests/                                # Node.js Chrome extension automated tests (Phases 1–4.1)
│   ├── test_all_phases.js
│   └── test_phase4.js
├── docs/                                 # Release engineering, architecture, science & validation docs
│   ├── FINAL_SYSTEM_ARCHITECTURE.md
│   ├── FINAL_RESEARCH_REPORT.md
│   ├── FINAL_VALIDATION_REPORT.md
│   └── SCIENTIFIC_LIMITATIONS_AND_SAFETY.md
└── research/                             # Isolated offline computational optics workspace
    ├── README.md
    ├── configs/phase54_benchmark_config.json
    ├── data/benchmarks/                  # dataset_manifest.json + 42 deterministic 512x512 targets
    ├── docs/                             # PHASE51..54 detailed technical documentation
    ├── src/visionfree_research/          # optics/, simulation/, dataset_generator.py, dataset_manifest.py
    ├── tests/                            # 22 pytest modules (183 tests across Phases 5.0–5.4.1)
    ├── requirements-py314-lock.txt       # Exact Python 3.14 lockfile
    └── requirements-lock.txt             # Exact Python 3.9 lockfile
```

---

## 7. Installation & Setup Guide

### 7.1 Loading the Chrome Extension (macOS & Windows)
1. Clone or open the repository folder (`VISION FREE` / `VISIONFREE`).
2. Open Google Chrome or Chromium and navigate to `chrome://extensions`.
3. Enable **Developer mode** (toggle in the top-right corner).
4. Click **Load unpacked** and select the root repository directory containing [`manifest.json`](manifest.json).
5. Click the **VISIONFREE** toolbar icon on any `http://` or `https://` page to toggle typography adaptation, or open the extension **Options** page to manage profiles and run manual calibration or reading tasks.

### 7.2 Setting Up the Python Research Environments

#### macOS / Linux (`bash` / `zsh`)
```bash
# Option A: Primary Python 3.14 environment
python3.14 -m venv research/.venv314
source research/.venv314/bin/activate
pip install --upgrade pip
pip install -r research/requirements-py314-lock.txt

# Option B: Legacy Python 3.9 compatibility environment
python3.9 -m venv research/.venv
source research/.venv/bin/activate
pip install --upgrade pip
pip install -r research/requirements-lock.txt
```

#### Windows (PowerShell)
```powershell
# Primary Python 3.14 environment
py -3.14 -m venv research\.venv314
.\research\.venv314\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r research\requirements-py314-lock.txt
```

#### Windows (`cmd.exe`)
```cmd
py -3.14 -m venv research\.venv314
research\.venv314\Scripts\activate.bat
pip install -r research\requirements-py314-lock.txt
```

---

## 8. Running Tests & Reproducing Experiments

### 8.1 Chrome Extension Test Suite (Node.js)
```bash
node tests/test_all_phases.js
node tests/test_phase4.js
```

### 8.2 Offline Computational Optics Suite (`pytest`)
```bash
# macOS / Linux — Primary Python 3.14
PYTHONPATH=research/src research/.venv314/bin/pytest research/tests/ -v

# macOS / Linux — Legacy Python 3.9
PYTHONPATH=research/src research/.venv/bin/pytest research/tests/ -v
```
On Windows PowerShell:
```powershell
$env:PYTHONPATH="research\src"
.\research\.venv314\Scripts\pytest.exe research\tests\ -v
```

### 8.3 Reproducing the Phase 5.4 Benchmark (`252` Trials + Sweep + Figures)
Outputs are written under `research/results/phase54/` (excluded from Git via [`research/.gitignore`](research/.gitignore)):
```bash
# Run full 42-target x 6-case benchmark (252 trials) + regularization sensitivity sweep
PYTHONPATH=research/src research/.venv314/bin/python -m visionfree_research.simulation.experiments_precomp

# Generate 300-DPI comparative, edge-profile, sweep, saturation, and failure figures
PYTHONPATH=research/src research/.venv314/bin/python -m visionfree_research.simulation.visualize_precomp
```

---

## 9. Dataset Summary & Verified Experimental Results

### 9.1 Synthetic Benchmark Dataset
[`research/data/benchmarks/dataset_manifest.json`](research/data/benchmarks/dataset_manifest.json) catalogs **42 `512x512` 8-bit grayscale sRGB PNG targets** generated deterministically with `seed=42` (`13` `text`, `9` `line`, `8` `contrast`, `7` `geometric`, `5` `edge`), all integrity-verified via SHA-256 hashes. Original benchmark targets are strictly immutable.

### 9.2 Key Phase 5.4 Empirical Outcomes (252 Trials on Desktop `24" FHD`, `65 cm`)

| Metric Across All 252 Trials | Uncompensated Blur | Wiener (`1e-3`) | Tikhonov (`1e-3`) | Richardson–Lucy (`30 it`) | **Constrained MFISTA (`[0, 1]`)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Mean Linear PSNR (dB)** | $23.26$ | $19.33$ | $19.39$ | $23.35$ | **$25.68$** |
| **Mean sRGB PSNR (dB)** | $20.66$ | $17.83$ | $17.82$ | $22.93$ | **$22.76$** |
| **Mean Linear RMSE** | $0.1444$ | $0.2264$ | $0.2333$ | $0.1823$ | **$0.1389$** |
| **Mean Out-of-Bounds Raw (%)** | $0.00\%$ | $55.59\%$ | $59.39\%$ | $22.23\%$ | **$0.00\%$** |

- **Monotonic Linear Safety:** Constrained MFISTA never degraded linear-light PSNR on any of the $252$ trials ($\min \Delta \text{PSNR}_{\text{lin}} = 0.00\text{ dB}$, median $+0.22\text{ dB}$, mean $+2.43\text{ dB}$) and met all operational computational acceptance criteria in **$139 / 252$ trials (`55.2%`)** (`87.2%` of `text`, `81.2%` of `contrast`, `0.0%` of binary `edge` targets).
- **Physical Dynamic-Range Constraint:** Interior-contrast bars (`contrast_bars_michelson_25.png`, $L \in [0.376, 0.624]$) gained **$+6.93\text{ dB}$ linear / $+6.83\text{ dB}$ sRGB** at $+0.50\text{ DS}$, whereas binary step edges and white-on-black text hit physical $0/1$ bounds immediately (`edge`: `0/30` pass; `text_sans_14pt_regular_wob.png` drops `-0.09` to `-0.60 dB` in sRGB due to the IEC 61966-2-1 near-black $12.92\times$ slope).
- **No Universal Regularizer:** Sweeps across $\lambda \in [10^{-5}, 1.0]$ confirm optimal regularization depends on scene dynamic range and optical blur severity.

Full methodology, case-by-case tables, and limitations appear in [`docs/FINAL_RESEARCH_REPORT.md`](docs/FINAL_RESEARCH_REPORT.md) and [`research/docs/PHASE54_INVERSE_PRECOMPENSATION.md`](research/docs/PHASE54_INVERSE_PRECOMPENSATION.md).

---

## 10. Privacy, Safety & Limitations

- **Browser Storage Privacy:** Profiles and assessments remain local inside `chrome.storage.local` protected by `TRUSTED_CONTEXTS`; [`core/storage.js`](core/storage.js) enforces `sanitizeDisplayPreferences()` so prescription data and assessment history are never injected into webpages or transmitted over networks. **`chrome.storage.local` is standard browser-local storage, not an encrypted medical-record vault.**
- **Optical & Hardware Constraints:** Modeling assumes static `4.0 mm` pupils, monochromatic $550\text{ nm}$ illumination (excluding $\sim 2.0\text{ D}$ LCA), square flat pixels, fixed viewing distances, and scalar single-eye wavefronts (ordinary 2D displays cannot optically compensate bilateral anisometropia).
- **CPU Runtime:** Iterative `512x512` MFISTA optimization required `81.7–1750.5 ms` (`494.6 ms` median) and `220.7 MB` peak Python memory, establishing that unconstrained CPU solvers are not yet $60\text{ Hz}$ real-time.
- **Verification Record:** Complete post-edit Python 3.14, Python 3.9, Node.js, and dataset SHA-256 results are documented in [`docs/FINAL_VALIDATION_REPORT.md`](docs/FINAL_VALIDATION_REPORT.md).
- **Future Perceptual Work:** Any human study evaluating actual visual comfort or legibility must follow non-clinical perceptual research protocols with formal ethics review, informed consent, and qualified vision-science oversight.
