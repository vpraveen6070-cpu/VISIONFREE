# VISIONFREE — Scientific Limitations, Safety & Privacy Boundaries

**Document Scope:** Complete Engineering & Scientific Assumption Inventory  
**Project Status:** Experimental Software Prototype & Offline Computational Optics Research  
**Clinical Status:** **NOT A MEDICAL DEVICE — NOT CLINICALLY VALIDATED**  

---

## 1. Non-Negotiable Scientific and Medical Disclaimers

VISIONFREE is an experimental computational optics and digital typography adaptation research prototype. Under no circumstances should any output, simulation image, calibration figure, or metric be interpreted as medical advice or clinical efficacy.

**VISIONFREE explicitly does NOT:**
- Cure or treat myopia, hyperopia, astigmatism, presbyopia, or any ocular pathology.
- Diagnose eye conditions, corneal disease, or visual acuity status.
- Replace prescribed spectacles, contact lenses, or refractive care from a licensed optometrist or ophthalmologist.
- Guarantee improved human visual acuity, reading speed, or clinical legibility.
- Constitute a clinically validated medical device or ISO-compliant clinical chart.
- Deliver independent stereoscopic optical compensation to each eye via an ordinary planar 2D display.
- Operate with zero latency, zero optical aliasing, perfect inverse reconstruction, or universal website compatibility.

All quantitative visual experiments in Phase 5 are conducted exclusively on **deterministically generated synthetic 512x512 benchmark images**. No human-participant testing, patient data collection, or clinical trials have been conducted. Any future human perceptual investigation must be designed as non-clinical controlled perceptual research with formal institutional ethics review, informed consent, and qualified oversight prior to participant recruitment.

---

## 2. Explicit Physical, Optical, and Mathematical Modeling Assumptions

Every stage of the VISIONFREE Phase 5 computational optics pipeline introduces simplifying physical and numerical approximations. Users and researchers must account for all 12 boundaries below:

### 2.1 Prescription-Based Power Vectors (`power_vectors.py`)
- **Assumption:** Ocular refractive error is parameterized solely by clinical **Sphere (SPH), Cylinder (CYL), and Axis ($\alpha$)** in Thibos Fourier power-vector space $(M, J_0, J_{45})$.
- **Limitation:** Standard spectacle prescriptions omit ocular higher-order aberrations (HOAs such as spherical aberration $Z_4^0$, coma $Z_3^{\pm 1}$, trefoil), corneal surface irregularity, crystalline lens opacity/scatter, and fluctuating dynamic accommodation. Two individuals with identical prescriptions can experience substantially different retinal image quality. Moreover, raw SPH values omit spectacle-to-cornea vertex distance conversion ($d_{\text{vd}} \approx 12\text{--}14\text{ mm}$) unless explicitly modeled.

### 2.2 Simplified Wavefront Models (`wavefront.py`)
- **Assumption:** Phase error across the exit pupil is modeled as a quadratic Optical Path Difference (OPD) over a paraxial reduced schematic eye ($f_{\text{eye}} = 17.0\text{ mm}$).
- **Limitation:** Off-axis oblique astigmatism, field curvature (Petzval surface), longitudinal misalignment (angle kappa $\kappa$, angle alpha $\alpha$), tear-film breakup fluctuations, and polychromatic ray tracing are excluded.

### 2.3 Pupil Coordinate Discretization & Sampling (`pupil.py`, `sampling.py`)
- **Assumption:** Circular aperture with binary transmission over a fixed $4.0\text{ mm}$ synthetic pupil diameter ($r_p = 2.0\text{ mm}$), using Nyquist gradient safety bounds and power-of-two grid refinement.
- **Limitation:** Real human pupils dynamically constrict/dilate ($2\text{--}7\text{ mm}$) with scene luminance, cognitive load, and near-triad accommodation reflexes. Furthermore, binary aperture amplitude omits the **Stiles–Crawford effect** of the first kind (directional retinal cone sensitivity tapering near pupil margins). On even-sized $N \times N$ visualization grids, the exact origin $(0, 0)$ lies on a half-pixel offset rather than a direct sample point, whereas unshifted/FFT grids explicitly verify sample parity.

### 2.4 Monochromatic Diffraction & PSF Calculations (`fourier_optics.py`)
- **Assumption:** Scalar monochromatic Fraunhofer diffraction at $\lambda = 550\text{ nm}$ (forward/inverse simulation defaults, $555\text{ nm}$ in analytical Phase 5.2 references).
- **Limitation:** Digital electronic displays emit narrow-band Red, Green, and Blue spectral primaries across ~$450\text{--}650\text{ nm}$. Ignoring **Longitudinal Chromatic Aberration (LCA)** ($\sim 2.0\text{ D}$ focus shift across the visible spectrum) and **Transverse Chromatic Aberration (TCA)** omits substantial wavelength-dependent defocus and color fringing present in real human vision. Zero-padding refines focal-plane numerical sampling spacing but **never increases underlying optical diffraction resolution**.

### 2.5 Paraxial Display Geometry (`display_geometry.py`)
- **Assumption:** Flat normal viewing at fixed canonical viewing distances (`desktop_standard`: $65\text{ cm}$, $0.2745\text{ mm}$ pitch; `laptop_highdpi`: $50\text{ cm}$, $0.1154\text{ mm}$ pitch; `mobile_smartphone`: $35\text{ cm}$, $0.0552\text{ mm}$ pitch) mapped to a posterior nodal distance $f_{\text{eye}} = 17\text{ mm}$.
- **Limitation:** Treats display pixels as contiguous uniform square emitters on a grayscale luminance grid. Real LCD/OLED monitors utilize physical RGB subpixel stripe or PenTile layouts, pixel fill factors $< 100\%$, viewing-angle contrast roll-off, and anti-glare diffuse coatings. Slight head translations alter viewing distance $d_{\text{view}}$ and invalidate pre-calibrated retinal blur scales.

### 2.6 Relative Linear-Light Processing (`photometry.py`)
- **Assumption:** Standard IEC 61966-2-1 non-linear sRGB encoding/decoding mapping $8$-bit code values $[0, 255]$ to normalized relative linear luminance $L \in [0.0, 1.0]$.
- **Limitation:** Normalized luminance $[0.0, 1.0]$ models relative display energy, **not absolute radiometric luminance in $\text{cd}/\text{m}^2$ or retinal illuminance in Trolands**. Consumer monitors vary widely from ideal sRGB curves due to OS color profiles, HDR tone mapping, True Tone/Night Shift filters, black-level lift, and ambient glare.

### 2.7 Finite-Support Discrete Convolution (`psf_kernel.py`, `convolution.py`)
- **Assumption:** Continuous PSF integration via $7 \times 7$ subpixel midpoint quadrature over odd kernels $(2k+1)\times(2k+1)$ capped at max radius $127\text{ px}$ ($99.9\%$ finite window energy target), followed by unit-sum renormalization $\sum K = 1$ and `'symmetric'` mirror padding.
- **Limitation:** Infinite Airy diffraction tails decay slowly ($r^{-3}$); truncating to finite support discards $0.554\%$ of theoretical energy outside the Phase 5.2 grid and $0.79\%$ outside the $k=7$ kernel ($k=9$ default desktop kernel discards $0.69\%$). Unit-sum renormalization reallocates lost outer tail energy inside the kernel to maintain uniform field invariance, and symmetric reflection is a computational convenience rather than a physical law at display bezel borders. Bilinear PSF interpolation over discrete Phase 5.2 knots sets a facet discretization floor of $\sim 10^{-4}$ in relative $L_2$ kernel accuracy.

### 2.8 Inverse Problem Ill-Posedness (`inverse_operators.py`, `wiener_precomp.py`)
- **Assumption:** Spatial frequency inversion or regularized least-squares inversion using the nominal paraxial forward PSF $H$.
- **Limitation:** Moderate and strong defocus ($\ge +1.50\text{ DS}$) introduce exact OTF zero-crossings and $\pi$-radian phase reversals ($\text{OTF} < 0$, spurious resolution). Spatial frequencies near or at OTF zeroes carry little or zero optical transfer; inverse filtering near zeroes is fundamentally ill-posed and amplifies rounding perturbation or causes phase-inversion halos. Constant exterior padding with non-zero $c_{\text{val}}$ renders the forward map affine rather than strictly linear.

### 2.9 Regularization Trade-Offs (`tikhonov.py`, `inverse_problem.py`)
- **Assumption:** Smoothness penalty $\lambda_s \|\nabla U\|_2^2$ and departure penalty $\lambda_d \|U - T\|_2^2$ suppress ringing and instability.
- **Limitation:** First-order gradient regularization penalizes high-frequency intensity jumps indiscriminately—damping both unwanted ringing oscillations **and desirable crisp character stroke edges**. Parameter $\lambda_s$ scales proportionally with image pixel area in unnormalized objectives, and empirical sweeps confirm **no universal single $\lambda$ works across all optical severities and image classes**.

### 2.10 Display Dynamic Range & Bounds (`constrained_precomp.py`, `richardson_lucy.py`)
- **Assumption:** Electronic displays are physically constrained to non-negative, upper-bounded emission $0.0 \le U[i, j] \le 1.0$.
- **Limitation:** Canceling optical blur light in bright-background scenes mathematically demands negative optical radiance near stroke edges ($U < 0$) and peak boost exceeding white ($U > 1$). When targets span the full gamut ($T \in \{0.0, 1.0\}$, e.g., standard black-on-white typography), pixels hit the $[0, 1]$ boundaries immediately, leaving negligible feasible headroom for optical pre-emphasis. Classic unconstrained solvers (Wiener, Fourier Tikhonov, and upper-unbounded Richardson–Lucy) produce extreme out-of-range spikes whose post-hoc clipping destroys retinal reconstruction fidelity.

### 2.11 Human Visual Perception vs. Array Fidelity Metrics
- **Assumption:** Reconstruction quality is measured via PSNR (linear-light and sRGB), SSIM, linear RMSE, Michelson contrast, and gradient/halo residuals across a discrete **computational retinal-plane sampling lattice**.
- **Limitation:** **The computational retinal-plane sampling lattice is not a biological retina.** It excludes photoreceptor cone/rod mosaic packing and aperture integration, photopigment bleaching kinetics, ganglion receptive fields (center-surround lateral inhibition), the neural Contrast Sensitivity Function (CSF), crowding, and cortical reading processes. A $+0.5\text{ dB}$ or even $+6.9\text{ dB}$ PSNR gain does **not** establish improved human reading speed or visual comfort.

### 2.12 Bilateral Anisometropia & Shared Single Displays
- **Assumption:** Single-eye scalar wavefront blur model $H$.
- **Limitation:** An ordinary 2D display emits the same image toward both eyes simultaneously. Independent optical compensation for users with different left/right prescriptions (anisometropia) is physically impossible on a single flat monitor without binocular eyewear or directional light-field display hardware.

---

## 3. Browser Extension & Data Privacy Boundaries

1. **Trusted vs. Content Context Separation:**
   - Vision profiles (which may contain optional user-entered `SPH`, `CYL`, `Axis` values) and experimental assessment records are stored under `visionfree_profiles` and `visionfree_assessments` inside `chrome.storage.local` with `chrome.storage.local.setAccessLevel({ accessLevel: 'TRUSTED_CONTEXTS' })`.
   - **`chrome.storage.local` is browser-local extension storage, NOT an encrypted medical-record vault.**
   - Before any data is sent from [`background/service-worker.js`](../background/service-worker.js) to [`content/content.js`](../content/content.js), [`core/storage.js`](../core/storage.js) calls `sanitizeDisplayPreferences()`, which constructs a whitelist object containing **only** `{ lineSpacing, letterSpacing, fontWeightDelta, highContrastText }`. Prescription and assessment keys are never injected into web DOMs or transmitted to external servers.
2. **Offline Research Decoupling:**
   - The Python research modules (`research/`) are strictly offline and never read, access, or modify Chrome user storage, personal vision profiles, or extension code.
3. **Browser Extension Functional Scope:**
   - Phases 1–4.1 apply reversible CSS typographic styling and provide local manual ruler calibration and screen-based visual observations (5×5 experimental Tumbling E, sRGB nominal contrast tiers, 86-word passage). Calibrations warn when browser zoom (`devicePixelRatio`) or screen resolution changes, but browsers cannot detect hardware monitor swaps at matching resolution/DPR.
