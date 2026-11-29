# VISIONFREE — Final Computational Optics Research Report

**Scope:** Phases 5.0–5.4 Offline Computational Optics, Forward Blur Simulation & Inverse Pre-Compensation  
**Status:** Reproducible Synthetic Research Benchmark Complete (**Not Clinically Validated / Not a Medical Device**)  
**Primary Benchmark Config:** [`research/configs/phase54_benchmark_config.json`](../research/configs/phase54_benchmark_config.json)  

---

## 1. Executive Summary & Core Research Question

**Central Research Question:**  
*Under physically realistic electronic display luminance bounds ($0.0 \le U \le 1.0$), to what extent can wave-optics forward simulation and bounded convex inverse optimization compensate for refractive defocus and astigmatism on an ordinary planar 2D display — and where do physical diffraction limits, optical transfer function (OTF) zeros, and gamut clipping make compensation ineffective or counterproductive?*

**Key Conclusions (Verified Across 252 Reproducible Trials on 42 Synthetic `512x512` Targets):**
1. **Unconstrained Deconvolution Fails Catastrophically on Physical Displays:** Classic Wiener filtering ($55.59\%$ mean out-of-bounds pixels across 252 trials) and unconstrained Fourier Tikhonov regularization ($59.39\%$ mean OOB) demand severe negative light and super-white emission (e.g., $[-34.80, +19.92]$ for 18pt black-on-white text under $+1.50\text{ DS}$). Post-hoc clipping destroys phase cancellation, lowering overall linear PSNR from $23.26\text{ dB}$ uncompensated down to $19.33\text{ dB}$ (Wiener) and $19.39\text{ dB}$ (Tikhonov).
2. **Display-Constrained Optimization (MFISTA) Guarantees Non-Negative Linear Fidelity:** Enforcing $0.0 \le U \le 1.0$ inside every iteration via Monotone FISTA yields **$0.00\%$ out-of-bounds pixels**, increases overall mean linear PSNR from **$23.26\text{ dB}$ to $25.68\text{ dB}$**, reduces mean linear RMSE ($0.1444 \to 0.1389$), lowers mean halo RMS ($0.1019 \to 0.1001$), and never degrades linear-light PSNR across any of the $252$ trials ($\min \Delta \text{PSNR}_{\text{lin}} = 0.00\text{ dB}$).
3. **Gamut Headroom Dominates Compensation Feasibility:** Across categories, interior-contrast targets (`contrast`: $39/48 = 81.2\%$ operational pass rate; `+6.93 dB` linear / `+6.83 dB` sRGB on $25\%$ Michelson bars at $+0.50\text{ DS}$) and dark-on-light text (`text`: $68/78 = 87.2\%$) benefit meaningfully, whereas full-gamut step edges (`edge`: $0/30 = 0.0\%$) and symmetric binary checkerboards sit at immediate first-order KKT saturation bounds.
4. **No Clinical Efficacy Claims:** All measurements quantify computational array metrics on a discrete paraxial retinal-plane lattice using synthetic monochromatic targets—not human legibility, reading speed, or clinical visual acuity.

---

## 2. Modeling Assumptions & Theoretical Optical Foundation (Phases 5.1–5.2)

| Stage | Mathematical Model | Core Assumptions | Key Modules |
| :--- | :--- | :--- | :--- |
| **Power Vectors (5.1)** | Thibos Fourier vector $(M, J_0, J_{45})$ & symmetric $2\times 2$ power matrix $F$ | Synthetic sphero-cylindrical `(SPH, CYL, Axis)` only; excludes HOAs, scatter, vertex distance, accommodation drift | [`power_vectors.py`](../research/src/visionfree_research/optics/power_vectors.py) |
| **Wavefront OPD (5.1)** | Quadratic phase error $W(x_p, y_p) = \frac{1}{2} \mathbf{x}_p^T F \mathbf{x}_p$ in meters | Reduced paraxial schematic eye ($f_{\text{eye}} = 17.0\text{ mm}$), no off-axis oblique or polychromatic ray trace | [`wavefront.py`](../research/src/visionfree_research/optics/wavefront.py) |
| **Pupil & Sampling (5.1–5.2)** | Binary circular exit pupil ($D = 4.0\text{ mm}$, $r_p = 2.0\text{ mm}$), Nyquist bound $\Delta x_p < \frac{\lambda}{2 r_p |\Delta D|}$ | Static $4.0\text{ mm}$ pupil; omits dynamic pupil reflex and Stiles–Crawford apodization | [`pupil.py`](../research/src/visionfree_research/optics/pupil.py), [`sampling.py`](../research/src/visionfree_research/optics/sampling.py) |
| **Fraunhofer Diffraction (5.2)** | Scalar FFT propagation $\text{PSF} \propto |\mathcal{F}\{P(x_p,y_p) e^{i\frac{2\pi}{\lambda} W}\}|^2$, $\text{OTF} = \mathcal{F}\{\text{PSF}\}$ | Monochromatic $\lambda = 550\text{ nm}$ (with $555\text{ nm}$ analytical checks); omits chromatic aberrations ($\sim 2.0\text{ D}$ LCA); zero-padding refines sampling only | [`fourier_optics.py`](../research/src/visionfree_research/optics/fourier_optics.py) |

**Phase 5.2 Numerical Verification Results:**
- **Analytical Airy Reference ($\lambda = 550\text{ nm}$, $f = 17\text{ mm}$, $D = 4\text{ mm}$):** Exact first dark ring $r_1 = 1.2196698912665045 \cdot \frac{\lambda f}{D} = \mathbf{2.8509783708354544\ \mu\text{m}}$.
- **Sub-Pixel Cubic Spline Localization Error:** **$0.0044\%$** (Study 1: $N = 512$, padded $2048$) and **$0.0062\%$** (Study 2: $N = 256$, padded $4096$).
- **Duffieux Circular Pupil Autocorrelation MTF:** Maximum analytical-vs-FFT discrepancy **$< 8.0 \times 10^{-4}$** (RMSE **$2.16 \times 10^{-4}$**).

---

## 3. Forward Optical Blur Pipeline (Phase 5.3)

Forward retinal-plane simulation bridges physical displays and wave optics via four verified components documented in [`PHASE53_FORWARD_BLUR_SIMULATION.md`](../research/docs/PHASE53_FORWARD_BLUR_SIMULATION.md):
1. **Linear-Light Photometry ([`photometry.py`](../research/src/visionfree_research/simulation/photometry.py)):** Vectorized IEC 61966-2-1 sRGB $\leftrightarrow$ relative linear luminance $[0.0, 1.0]$ transformation ensuring incoherent optical superposition in energy space rather than gamma-encoded pixels.
2. **Paraxial Display Scaling ([`display_geometry.py`](../research/src/visionfree_research/simulation/display_geometry.py)):** $\Delta x_{\text{retinal}} = \Delta x_{\text{screen}} \cdot (f_{\text{eye}} / d_{\text{view}})$ across three calibrated synthetic scenarios:
   - `desktop_standard` (`24" FHD`): `0.2745 mm` pitch, `65 cm` viewing distance $\implies \Delta x_{\text{ret}} \approx 7.18\ \mu\text{m}$ (`20.7 cpd` Nyquist)
   - `laptop_highdpi` (`14" Retina-class`): `0.1154 mm` pitch, `50 cm` viewing distance $\implies \Delta x_{\text{ret}} \approx 3.92\ \mu\text{m}$ (`37.8 cpd` Nyquist)
   - `mobile_smartphone` (`6.1" OLED`): `0.0552 mm` pitch, `35 cm` viewing distance $\implies \Delta x_{\text{ret}} \approx 2.68\ \mu\text{m}$ (`55.3 cpd` Nyquist)
3. **Subpixel Quadrature Kernel Integration ([`psf_kernel.py`](../research/src/visionfree_research/simulation/psf_kernel.py)):** $7 \times 7$ midpoint subpixel integration per detector pixel inside odd kernels $(2k+1)\times(2k+1)$ targeting $\ge 99.9\%$ computational window energy (`max radius = 127 px`), normalized to $\sum K = 1$.
4. **Spatial & Fourier Convolution ([`convolution.py`](../research/src/visionfree_research/simulation/convolution.py)):** Verified direct-vs-FFT numerical equivalence **$< 10^{-14}$**, zero uniform-field drift (`1.73e-18`), linear superposition (`1.55e-15`), and defocus invariance (`3.33e-16`) across `168` Phase 5.3 forward simulation runs.

On representative `text_sans_14pt_regular_bow.png` (`standard_desktop_24in_fhd`, `M=7`, `symmetric`), forward blur degrades sRGB PSNR monotonically across optical severity: **$31.05\text{ dB}$** (Case 0 diffraction-limited, $\text{SSIM}_{\text{sRGB}}=0.9955$, Michelson retention $93.19\%$) $\to$ **$20.88\text{ dB}$** (Case 1 $+0.50\text{ DS}$, $0.9230$) $\to$ **$19.71\text{ dB}$** (Case 2 $+1.50\text{ DS}$, $0.8896$) $\to$ **$19.13\text{ dB}$** (Case 3 $+3.00\text{ DS}$, $0.8947$, Michelson retention $11.58\%$).

---

## 4. Inverse Optical Pre-Compensation & Phase 5.4.1 Mathematical Audit

### 4.1 Display-Constrained Convex Formulation
We solve the bounded optimization objective implemented in [`inverse_problem.py`](../research/src/visionfree_research/simulation/inverse_problem.py) and [`constrained_precomp.py`](../research/src/visionfree_research/simulation/constrained_precomp.py):

$$\min_{0 \le U \le 1} J(U) = \frac{1}{2} \| W \odot (H_0(U) + b - T) \|_2^2 + \lambda_s \| \nabla U \|_2^2 + \lambda_d \| U - T \|_2^2$$

where $H(U) = H_0(U) + b$ decomposes any boundary-padded blur operator into its strictly linear map $H_0$ and boundary constant bias $b$ (`0` for `symmetric`, `reflect`, and `cval=0.0` `constant`; non-zero only when `constant` `cval != 0.0`).

### 4.2 Phase 5.4.1 Audited Mathematical Corrections
Every mathematical invariant verified during the independent Phase 5.4.1 audit is enforced in code and covered by [`test_phase54_audit.py`](../research/tests/test_phase54_audit.py):
1. **Per-Shape Exact Linear Operator & Adjoint ([`inverse_operators.py`](../research/src/visionfree_research/simulation/inverse_operators.py)):** Vectorized separable boundary fold-back adjoints satisfy $|\langle H_0(U), V \rangle - \langle U, H_0^*(V) \rangle| / \max < 10^{-14}$ across all three boundary modes (`symmetric`, `reflect`, `constant`), both direct and FFT paths. Spectral norms $\|H_0^* H_0\|_2$ are cached per `(H, W)` shape via power iteration, capturing sample-duplication inflation above $1.0$ (`~1.036` for `symmetric`, `~1.208` for `reflect`).
2. **Exact Analytical Lipschitz Bound:** With discrete Neumann Laplacian bound $\lambda_{\max}(\nabla^*\nabla) < 8.0$ and gradient factor $2$ from $\nabla (\lambda_s \|\nabla U\|_2^2) = 2\lambda_s \nabla^*\nabla U$, the global Lipschitz constant is bounded by $L \le \|H_0^* H_0\|_2 \|W\|_\infty^2 + 2\lambda_s \|\nabla^*\nabla\|_2 + 2\lambda_d$ ($< 16\lambda_s$ smoothness contribution rather than the earlier erroneous $8\lambda_s$ expression).
3. **Monotone FISTA (MFISTA) Safeguarding:** Momentum steps violating $J(Z^{(k)}) \le J(U^{(k)})$ fall back immediately to a projected gradient step from $U^{(k)}$ and reset momentum, guaranteeing strict non-increasing objective descent and reporting KKT stationarity via projected-gradient mapping norm $\|G_\gamma(U)\|_2$.
4. **Richardson–Lucy Boundary Normalization ([`richardson_lucy.py`](../research/src/visionfree_research/simulation/richardson_lucy.py)):** Includes the exact $H_0^*(\mathbf{1})$ denominator so uniform constant fields stay invariant across all boundary modes (`symmetric`, `reflect`, `constant`), rather than collapsing/exploding at borders under non-symmetric padding.
5. **Dual-Domain Reporting & Periodic Wiener Diagnostics ([`wiener_precomp.py`](../research/src/visionfree_research/simulation/wiener_precomp.py)):** Exposes `dc_gain`, `retinal_reconstruction_periodic`, `retinal_rmse_periodic`, `psnr_periodic_db`, and `noise_amplification_rms`, while all benchmark metrics separate linear-light and sRGB domains explicitly.

---

## 5. Experimental Methodology

- **Benchmark Configuration:** [`research/configs/phase54_benchmark_config.json`](../research/configs/phase54_benchmark_config.json)
- **Dataset:** All **$42$ deterministic synthetic `512x512` 8-bit grayscale sRGB PNG targets** generated with `random_seed = 42` across 5 categories (`text`: 13, `line`: 9, `contrast`: 8, `geometric`: 7, `edge`: 5), SHA-256 verified against [`dataset_manifest.json`](../research/data/benchmarks/dataset_manifest.json).
- **Optical Conditions ($6$ cases $\times$ $42$ targets $= 252$ trials):** `case0_diffraction_limited` ($0.00\text{ D}$, $k=9\text{ px}$), `case1_mild_defocus` ($+0.50\text{ DS}$, $k=10$), `case2_moderate_defocus` ($+1.50\text{ DS}$, $k=19$), `case3_strong_defocus` ($+3.00\text{ DS}$, $k=35$), `case4_wtr_astigmatism` ($0.00 / -2.00 \times 0^\circ$, $k=10$), `case6_oblique_astigmatism` ($0.00 / -2.00 \times 45^\circ$, $k=19$).
- **Display & PSF Parameters:** `standard_desktop_24in_fhd` (`desktop_standard`), $7\times 7$ subpixel PSF quadrature, `boundary_mode = "symmetric"`.
- **Method Hyperparameters:** Wiener ($\alpha = 10^{-3}$, clamped output), Fourier Gradient Tikhonov ($\lambda = 10^{-3}$, clamped output), Richardson–Lucy ($30$ iterations, clamped output), Constrained MFISTA (`lambda_smooth = 1e-4`, `lambda_deviation = 1e-4`, `max_iter = 150`, `tol_step = 1e-5`, `tol_obj = 1e-6`, strict $[0, 1]$ projection per step).
- **Operational Computational Acceptance Criteria:** `psnr_srgb_gain >= +0.1 dB`, strictly lower linear RMSE than uncompensated blur, and `halo_ringing_rms` increase $\le 0.02$.

---

## 6. Reproducible Quantitative Results

Execution in `research/.venv314/` (`Python 3.14.10`, `macOS arm64`) completed all **$252$ benchmark trials** in **$348.73\text{ s}$** (`220.7 MB` peak Python memory), followed by the **$12$-record regularization sweep**. Outputs reside in `research/results/phase54/` (Git-ignored; reproducible anytime from config).

### 6.1 Overall Comparative Means ($N = 252$ Trials)

| Solver Method | Mean $\text{PSNR}_{\text{lin}}$ (dB) | Mean $\text{PSNR}_{\text{sRGB}}$ (dB) | Mean $\text{SSIM}_{\text{lin}}$ | Mean $\text{SSIM}_{\text{sRGB}}$ | Mean $\text{RMSE}_{\text{lin}}$ | Mean Halo RMS | Mean OOB Raw (%) | Mean Noise Amp. ($\times$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Uncompensated $H(T)$** | $23.26$ | $20.66$ | $0.7182$ | $0.7058$ | $0.1444$ | $0.1019$ | $0.00\%$ | $1.00$ |
| **Wiener ($\alpha = 10^{-3}$)** | $19.33$ | $17.83$ | $0.5876$ | $0.5997$ | $0.2264$ | $0.2146$ | $55.59\%$ | $8.66$ |
| **Tikhonov Grad ($\lambda = 10^{-3}$)** | $19.39$ | $17.82$ | $0.5785$ | $0.6010$ | $0.2333$ | $0.2235$ | $59.39\%$ | $2.01$ |
| **Richardson–Lucy ($30\text{ it}$)** | $23.35$ | $22.93$ | $0.7035$ | $0.7125$ | $0.1823$ | $0.1614$ | $22.23\%$ | $1.00$ |
| **Constrained MFISTA ($[0,1]$)** | **$25.68$** | $22.76$ | **$0.7357$** | **$0.7160$** | **$0.1389$** | **$0.1001$** | **$0.00\%$** | $2.40$ |

*Interpretation note:* Although Richardson–Lucy shows a slightly higher 252-trial mean $\text{PSNR}_{\text{sRGB}}$ ($22.93$ vs. $22.76\text{ dB}$), RL has substantially worse **linear RMSE** ($0.1823$ vs. $0.1389$, worse than uncompensated $0.1444$), higher **halo ringing RMS** ($0.1614$ vs. $0.1001$), and **$22.23\%$ out-of-bounds overflow** requiring post-hoc upper clipping. Only Constrained MFISTA guarantees global $[0, 1]$ feasibility and strictly improves linear fidelity.

### 6.2 Mean Performance by Optical Case ($N = 42$ Targets per Case)

| Optical Case (Blur Radius $k$) | Uncomp $\text{PSNR}_{\text{lin / sRGB}}$ | Wiener $\text{PSNR}_{\text{lin / sRGB}}$ | Tikhonov $\text{PSNR}_{\text{lin / sRGB}}$ | Constrained MFISTA $\text{PSNR}_{\text{lin / sRGB}}$ | MFISTA $\text{SSIM}_{\text{lin}}$ | Median Runtime (ms) | Pass Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Case 0: Diffraction ($0\text{ D}$, $k=9$)** | $39.98 / 30.54$ | $41.62 / 31.66$ | $42.42 / 32.09$ | **$45.29 / 34.97$** | $0.9895$ | $89.8$ (`1 it`) | $18/42$ |
| **Case 1: Mild ($+0.50\text{ D}$, $k=10$)** | $21.65 / 20.20$ | $15.57 / 15.97$ | $16.89 / 16.84$ | **$23.08 / 21.38$** | $0.8006$ | $358.8$ (`38 it`) | $23/42$ |
| **Case 2: Mod. ($+1.50\text{ D}$, $k=19$)** | $17.94 / 17.20$ | $12.62 / 13.08$ | $12.34 / 12.88$ | **$19.04 / 18.15$** | $0.6206$ | $675.1$ (`68 it`) | $27/42$ |
| **Case 3: Strong ($+3.00\text{ D}$, $k=35$)** | $16.24 / 15.70$ | $11.69 / 12.58$ | $10.37 / 11.65$ | **$17.33 / 16.66$** | $0.5922$ | $877.3$ (`70 it`) | $24/42$ |
| **Case 4: WTR ($0/-2\times 0^\circ$, $k=10$)** | $25.10 / 22.68$ | $21.79 / 20.59$ | $21.96 / 20.63$ | **$29.94 / 27.03$** | $0.7526$ | $473.5$ (`52 it`) | $23/42$ |
| **Case 6: Oblique ($0/-2\times 45^\circ$, $k=19$)** | $18.61 / 17.66$ | $12.70 / 13.09$ | $12.38 / 12.81$ | **$19.42 / 18.39$** | $0.6590$ | $644.3$ (`66 it`) | $24/42$ |

### 6.3 Performance by Target Category (All 6 Cases Combined, Constrained MFISTA)

| Target Category ($N$ Trials) | Operational Pass Rate | $\Delta \text{PSNR}_{\text{lin}}$ (Mean / Median / Max) | $\Delta \text{PSNR}_{\text{sRGB}}$ (Mean / Median / Max) | Mean Bound Saturation (Low% / High%) | Physical Mechanism |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`text`** (`78` trials, 13 targets) | **$68/78$ (`87.2%`)** | $+0.57 / +0.34 / +2.79\text{ dB}$ | $+0.32 / +0.38 / +1.24\text{ dB}$ | $17.51\% / 80.85\%$ | Stroke edge refinement bounded by white/black saturation; WoB toe-slope effect limits 1 target |
| **`contrast`** (`48` trials, 8 targets) | **$39/48$ (`81.2%`)** | **$+11.51 / +6.11 / +44.63\text{ dB}$** | **$+10.28 / +3.88 / +44.60\text{ dB}$** | $16.17\% / 16.16\%$ | Interior luminance provides ample pre-emphasis headroom without display clipping |
| **`line`** (`54` trials, 9 targets) | $26/54$ (`48.1%`) | $+0.21 / +0.07 / +0.83\text{ dB}$ | $+0.17 / +0.13 / +0.47\text{ dB}$ | $15.61\% / 66.84\%$ | Single/medium lines improve modestly; `1 px` crosshatch hits Nyquist & OTF cutoffs |
| **`geometric`** (`42` trials, 7 targets) | $6/42$ (`14.3%`) | $+0.08 / +0.01 / +0.63\text{ dB}$ | $+0.05 / +0.00 / +0.40\text{ dB}$ | $38.29\% / 57.49\%$ | Large binary $0/1$ regions hit symmetric KKT stationarity at $U_0=T$ |
| **`edge`** (`30` trials, 5 targets) | $0/30$ (`0.0%`) | $+0.00 / +0.00 / +0.02\text{ dB}$ | $-0.01 / +0.00 / +0.01\text{ dB}$ | $63.51\% / 36.48\%$ | Pure step edges saturate both bounds ($0.0$ and $1.0$), leaving zero pre-compensation margin |

### 6.4 Regularization Sensitivity Findings (`case2_moderate_defocus`, $\lambda \in [10^{-5}, 1.0]$)
Full sweep logs reside in `research/results/phase54/phase54_regularization_sweep.json` and [`PHASE54_INVERSE_PRECOMPENSATION.md`](../research/docs/PHASE54_INVERSE_PRECOMPENSATION.md) Section 11:
- **18pt Text (`text_sans_18pt_regular_bow.png`):** Unconstrained Tikhonov collapses at low regularization ($\lambda = 10^{-5} \implies 6.96\text{ dB}$ linear, $90.36\%$ OOB spanning $[-88.62, +64.80]$) and requires $\lambda \ge 10^{-1}$ just to beat uncompensated blur ($16.78\text{ dB}$ vs. $16.68\text{ dB}$). Constrained MFISTA remains stable across $\lambda_s \in [10^{-5}, 10^{-2}]$ ($17.08\text{--}17.13\text{ dB}$ linear, $17.30\text{--}17.34\text{ dB}$ sRGB, $0.00\%$ OOB) and decays cleanly toward the uncompensated baseline at $\lambda = 1.0$ ($16.69\text{ dB}$).
- **25% Contrast Bars (`contrast_bars_michelson_25.png`):** Unconstrained Tikhonov drops below uncompensated blur at $\lambda \le 10^{-3}$ due to clipping (`62.5%–87.5%` OOB) and peaks near $\lambda = 10^{-2}$ ($26.09\text{ dB}$ lin / $29.56\text{ dB}$ sRGB), whereas Constrained MFISTA achieves **$27.73\text{ dB}$ linear / $31.18\text{ dB}$ sRGB** at $\lambda = 10^{-5}$ ($+3.22\text{ dB}$ lin / $+3.20\text{ dB}$ sRGB gain). **No universal single $\lambda$ optimizes all image classes.**

---

## 7. Failure Cases, Physical Limits & Runtime Footprint

1. **White-on-Black Polarity Toe-Slope Divergence:** On `text_sans_14pt_regular_wob.png`, minimizing linear-light MSE adds slight positive compensation halos around bright characters against the $0.0$ black background (because negative light $< 0$ is unphysical). While linear PSNR improves (`+0.10` to `+0.37 dB` across Cases 1–6), IEC 61966-2-1 sRGB encoding amplifies small linear luminance increments near black by a $12.92\times$ slope, causing **$-0.09$ to $-0.60\text{ dB}$ sRGB PSNR loss**.
2. **Binary Gamut Lockout (KKT Boundary Stationarity):** On `geom_checkerboard_med_16px.png` (Cases 0–4) and knife-edge patterns (`edge_horizontal_knife.png`, `edge_vertical_knife.png`), initial target gradients point outward across $[0, 1]$ boundaries everywhere, so projected-gradient norm $\|G_\gamma(T)\|_2 \approx 0$ triggers 1-iteration termination at $U = T$.
3. **Strong Defocus OTF Cutoffs & Astigmatic Orientation Coupling:** At $+3.00\text{ DS}$ ($k=35\text{ px}$), spectral attenuation past the first OTF null caps text improvement to $+0.24\text{ dB}$ (`text_sans_18pt`). Conversely, WTR astigmatism ($0/-2.00\times 0^\circ$) preserves vertical bars (`contrast_bars_michelson_25.png`: $+44.01\text{ dB}$) because blur lies along the orthogonal meridian.
4. **Runtime & Memory Profile:** Across 252 trials at $512\times 512$, Constrained MFISTA took `81.74 ms` (minimum, 1-iter KKT exit) to `1750.50 ms` (maximum, Case 3 `150 iters`, $k=35$), with **median `494.63 ms`** (`mean 538.70 ms`) and **`220.7 MB` peak Python memory**. Solver status across 252 runs: `159` `converged_obj_tol`, `70` `converged_step_tol`, `23` `max_iterations_reached`. Thus iterative MFISTA at full frame rate (`< 16.7 ms` at $60\text{ Hz}$) is not real-time on CPU without GPU acceleration or pre-computed LUTs/filters.

---

## 8. Future Research Recommendations (Non-Clinical)

1. **Photometric & Polychromatic Modeling:** Extend scalar $550\text{ nm}$ monochromatic propagation to RGB multi-primary spectra incorporating longitudinal and transverse chromatic aberration (LCA/TCA) and physical monitor subpixel MTF/gamma calibration.
2. **Perceptually Weighted Objectives:** Replace unweighted linear MSE with CSF-weighted Fourier error or differentiable sRGB/CIE $L^*$ losses to prevent dark-background halo amplification on white-on-black text.
3. **Human Perceptual Evaluation Under Formal Governance:** Any transition beyond synthetic benchmarks toward human viewing experiments must be structured strictly as **non-clinical perceptual research**, requiring formal institutional ethics approval, written informed consent, qualified optometric/vision-science oversight, controlled display calibration, and zero medical or corrective-device claims.
