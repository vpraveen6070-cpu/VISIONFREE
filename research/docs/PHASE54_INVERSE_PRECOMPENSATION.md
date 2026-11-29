# VISIONFREE Phase 5.4: Inverse Optical Pre-Compensation Engine
## Scientific Formulation, Exact Adjoint Operators, Bounded Optimization & Empirical Benchmarks

---

## 1. Executive Summary & Purpose

Phase 5.4 establishes the **Inverse Optical Pre-Compensation Engine** for the VISIONFREE research platform. While Phase 5.3 developed the verified paraxial forward optical blur operator $\mathcal{M}_{\text{forward}}(U) = H(U)$, Phase 5.4 develops mathematical models and numerical algorithms to solve the inverse problem:

$$\text{Find an emitted display stimulus } U \text{ such that: } \quad H(U) \approx T \quad \text{subject to } 0.0 \le U[i, j] \le 1.0$$

Where:
- $T \in [0.0, 1.0]^{H \times W}$ is the desired ground-truth target image at the retinal receiver plane (e.g., high-contrast text, optotypes, UI elements).
- $U \in [0.0, 1.0]^{H \times W}$ is the pre-compensated digital stimulus to be rendered on the display device.
- $H$ is the linear optical forward blur operator incorporating paraxial display geometry, ocular pupil diffraction, and wavefront aberrations.
- $[0.0, 1.0]$ represents the physical linear-light dynamic range bounds of the electronic display. Displays cannot emit negative optical radiance ($U < 0.0$), nor can they exceed peak white luminance ($U > 1.0$).

```
+-----------------------------------------------------------------------------------------+
|                                  Target Image T in [0, 1]                               |
|                     (Desired Retinal Irradiance Pattern, e.g. Pristine Text)            |
+-----------------------------------------------------------------------------------------+
                                             │
                                             ▼
+-----------------------------------------------------------------------------------------+
|                        Phase 5.4 Inverse Pre-Compensation Engine                        |
|                                                                                         |
|   1. Wiener Inversion (Baseline):      U_W(f) = H*(f) T(f) / (|H(f)|^2 + alpha)         |
|   2. Tikhonov Regularization:          min ||H(U) - T||^2 + lambda ||L(U)||^2           |
|   3. Display-Constrained Optimization: min 0.5||H(U) - T||^2 + lambda_s ||nabla U||^2   |
|                                        subject to 0.0 <= U[i, j] <= 1.0 (PGD / FISTA)   |
+-----------------------------------------------------------------------------------------+
                                             │
                                             ▼ Emitted Stimulus U in [0, 1]
+-----------------------------------------------------------------------------------------+
|                             Electronic Display (Linear Light)                           |
|                                IEC 61966-2-1 Gamma Encoding                             |
+-----------------------------------------------------------------------------------------+
                                             │
                                             ▼ Forward Aberrated Optical Blur H(U)
+-----------------------------------------------------------------------------------------+
|                    Computational Retinal-Plane Sampling Lattice                         |
|                                H(U) ≈ T (Enhanced Retinal Image)                        |
+-----------------------------------------------------------------------------------------+
```

---

## 2. Fundamental Distinction: Deconvolution vs. Display Pre-Compensation

It is essential to distinguish optical display pre-compensation from classical image deconvolution / deblurring:

| Dimension | Classical Image Deconvolution (Deblurring) | Display Optical Pre-Compensation (VISIONFREE) |
| :--- | :--- | :--- |
| **Problem Definition** | Restore latent source $X$ from blurred observation $Y = H(X) + N$. | Design emitted stimulus $U$ such that future blur $H(U) \approx T$. |
| **Point of Intervention** | **Post-capture** (after optical degradation has already occurred). | **Pre-emission** (before optical propagation occurs). |
| **Physical Bounds** | Latent scene $X$ is unconstrained or weakly bounded ($X \ge 0$). | Stimulus $U$ is strictly constrained by hardware gamut ($0 \le U \le 1$). |
| **Noise Model** | Sensor readout noise, photon Poisson shot noise, quantization. | Zero sensor noise during synthesis; noise arises from numerical roundoff and model mismatch. |
| **Ill-Posedness** | High-frequency noise amplification from inverting near-zero OTF. | Energy loss and harmonic distortion caused by clipping unfeasible stimulus oscillations. |
| **Clipping Penalty** | Mild (most natural scenes fall within photographic range). | **Catastrophic** (unconstrained pre-emphasis dips below 0 and spikes above 1). |

---

## 3. Mathematical Inverse Problem Formulation (Module A)

### 3.1 Objective Function
We formulate optical pre-compensation as a bounded convex optimization problem:

$$\min_{U \in \mathbb{R}^{H \times W}} J(U) = \frac{1}{2} \| W \odot (H(U) - T) \|_2^2 + \lambda_s \| \nabla U \|_2^2 + \lambda_d \| U - T \|_2^2$$

$$\text{Subject to: } \quad 0.0 \le U[i, j] \le 1.0, \quad \forall (i, j)$$

### 3.2 Physical and Numerical Interpretation of Terms

1. **Weighted Retinal Data Fidelity Term: $\frac{1}{2} \| W \odot (H(U) - T) \|_2^2$**
   - Measures the mean squared error between the actual optical irradiance $H(U)$ received at the retina and the target retinal irradiance $T$.
   - $W \in \mathbb{R}_{\ge 0}^{H \times W}$ is a spatial priority weighting matrix (default $W \equiv 1$). It can optionally assign higher importance to central optotypes or stroke edges while relaxing background fidelity.
   - Gradient: $\nabla J_{\text{data}}(U) = H^*(W^2 \odot (H(U) - T))$.

2. **Spatial Smoothness Regularization Term: $\lambda_s \| \nabla U \|_2^2$**
   - $\nabla = (\nabla_x, \nabla_y)$ evaluates forward spatial differences with Neumann boundary conditions.
   - High spatial frequencies near optical transfer function (OTF) nulls require massive phase compensation. Without regularization, the optimizer produces high-frequency visual ringing and harsh edge fringing.
   - $\lambda_s$ penalizes spatial roughness, damping oscillations near OTF cutoff.
   - Gradient: $\nabla J_{\text{smooth}}(U) = 2 \lambda_s \nabla^* \nabla U = -2 \lambda_s \Delta U$, where $\nabla^* \nabla$ is the discrete Laplacian.

3. **Target Departure Regularization Term: $\lambda_d \| U - T \|_2^2$**
   - Penalizes excessive departure of the emitted stimulus $U$ from the pristine target $T$.
   - In low-contrast regions or smooth backgrounds, this term acts as an anchor, preventing runaway pre-emphasis and preserving background uniformity.
   - Gradient: $\nabla J_{\text{dev}}(U) = 2 \lambda_d (U - T)$.

4. **Total Analytical Gradient:**
   $$\nabla J(U) = H^*(W^2 \odot (H(U) - T)) + 2 \lambda_s \nabla^* \nabla U + 2 \lambda_d (U - T)$$

---

## 4. Exact Forward and Adjoint Operator Architecture (Module B)

### 4.1 The Adjoint Requirement in Optimization
First-order iterative optimization algorithms (PGD, FISTA, CG) compute search directions using the gradient $\nabla J(U)$, which requires evaluating the adjoint operator $H^*$. By definition, $H^*$ must satisfy the inner-product identity:

$$\langle H(U), V \rangle = \langle U, H^*(V) \rangle, \quad \forall U, V \in \mathbb{R}^{H \times W}$$

### 4.2 Exact Mathematical Adjoint Derivation
The forward blur operator $H$ is a composite linear transformation:
$$H = C \circ P$$
where $P: \mathbb{R}^{H \times W} \to \mathbb{R}^{(H + 2p_h) \times (W + 2p_w)}$ is the boundary extension (padding) operator, and $C$ is the valid 2D convolution operator with normalized kernel $K$.

By the property of adjoint linear compositions:
$$H^* = (C \circ P)^* = P^* \circ C^*$$

1. **Adjoint of Valid Convolution ($C^*$):**
   Full 2D convolution with the coordinate-reversed kernel $K^{\vee}[u, v] = K[K_h - 1 - u, K_w - 1 - v]$:
   $$C^*(V) = V \star_{\text{full}} K^{\vee} \in \mathbb{R}^{(H + 2p_h) \times (W + 2p_w)}$$

2. **Adjoint of Boundary Padding ($P^*$):**
   $P^*$ is the **boundary fold-back operator** that accumulates the padded border values back into the interior $(H, W)$ coordinates:
   - **`boundary_mode="constant"` (zero fill):** Slices the central $(H, W)$ region of the full convolution:
     $$P^*(A) = A[p_h : p_h + H, \quad p_w : p_w + W]$$
   - **`boundary_mode="symmetric"` (repeating reflection):** Uses separable index mapping $\sigma_h, \sigma_w$ and accumulates border pixels via:
     $$P^*(A)[i, j] = \sum_{i' \in \sigma_h^{-1}(i)} \sum_{j' \in \sigma_w^{-1}(j)} A[i', j']$$
   - **`boundary_mode="reflect"` (non-repeating reflection):** Folds border values using non-repeating mirror indices.

### 4.3 Machine-Precision Adjoint Verification
The adjoint implementation was tested against randomized matrices across all three boundary modes using both spatial direct and Fourier FFT convolutions:

$$\text{Relative Discrepancy } \frac{|\langle H(U), V \rangle - \langle U, H^*(V) \rangle|}{\max(|\langle H(U), V \rangle|, |\langle U, H^*(V) \rangle|)}$$

- `boundary_mode="symmetric"`: **$4.73 \times 10^{-16}$** (Direct), **$2.49 \times 10^{-15}$** (FFT)
- `boundary_mode="reflect"`: **$3.68 \times 10^{-16}$** (Direct), **$1.85 \times 10^{-15}$** (FFT)
- `boundary_mode="constant"`: **$0.00 \times 10^{00}$** (Direct), **$0.00 \times 10^{00}$** (FFT)
- Discrete Gradient Adjoint: **$0.00 \times 10^{00}$**

All adjoint operators satisfy mathematical exactness to machine precision ($< 10^{-14}$).

---

## 5. Frequency-Domain Wiener Inversion Baseline (Module C)

### 5.1 Transfer Function and Boundary Diagnostics
For a periodic boundary assumption, the unconstrained Wiener deconvolution filter is:

$$W_{\text{wiener}}(f) = \frac{H^*(f)}{|H(f)|^2 + \alpha + \lambda_{\text{smooth}} L(f)}$$

where $H(f) = \mathcal{F}\{K\}$ is the optical transfer function (OTF), $\alpha > 0$ represents the regularizing noise-to-signal ratio, and $W_{\text{wiener}}(0) = \frac{1}{1 + \alpha}$ defines the **DC gain**. Module C computes both the periodic-boundary baseline metrics (`retinal_reconstruction_periodic`, `retinal_rmse_periodic`, `psnr_periodic_db`) matching FFT assumptions and the symmetric-boundary physical forward evaluation $H(U_{W,\text{clipped}})$, alongside `noise_amplification_rms` across frequencies.

### 5.2 Failure of Naive Post-Hoc Clipping
While Wiener filtering is optimal for linear unconstrained systems with additive Gaussian noise under periodic boundaries, it fails for bounded physical displays:
1. **Unbounded Stimulus Range:** On high-contrast text (`text_sans_18pt_regular_bow.png`, Case 2 `+1.50 DS`, $\alpha = 10^{-3}$), the unconstrained stimulus $U_W$ overshoots severely into unphysical ranges ($U_{\text{min}} = -34.80$, $U_{\text{max}} = +19.92$, with **$59.30\%$** of pixels out of $[0, 1]$). Even under diffraction-limited optics (Case 0), Wiener spans $[-0.09, +1.09]$ ($16.49\%$ out of bounds).
2. **Harmonic Distortion:** When $U_W$ is clipped to $[0.0, 1.0]$, the high-frequency phase-cancellation lobes are truncated.
3. **Severe Retinal Degradation:** Passing the clipped stimulus $U_{W, \text{clipped}}$ through the forward ocular model $H$ results in severe ringing, dark halos around letter strokes, and lower fidelity than doing nothing ($12.48\text{ dB}$ linear vs. $16.68\text{ dB}$ uncompensated on 18pt text in Case 2).

---

## 6. Tikhonov Regularization (Module D)

### 6.1 Formulation
Tikhonov regularized inverse filtering minimizes:
$$\min_U \| H(U) - T \|_2^2 + \lambda \| L(U) \|_2^2$$

We implemented three regularization operators:
1. **Identity ($L = I$):** $\hat{U}(f) = \frac{H^*(f) \hat{T}(f)}{|H(f)|^2 + \lambda}$. Uniformly damps all frequencies; equivalent to Wiener with white prior.
2. **Gradient ($L = \nabla$):** $\hat{U}(f) = \frac{H^*(f) \hat{T}(f)}{|H(f)|^2 + \lambda \cdot 4 (\sin^2(\pi f_x / W) + \sin^2(\pi f_y / H))}$. Selectively damps high frequencies while preserving DC and low-frequency luminance.
3. **Laplacian ($L = \Delta$):** $\hat{U}(f) = \frac{H^*(f) \hat{T}(f)}{|H(f)|^2 + \lambda \cdot 16 (\sin^2(\pi f_x / W) + \sin^2(\pi f_y / H))^2}$. Strongly penalizes edge curvature and sharp spikes.

### 6.2 Spatial Conjugate Gradient (CG) Solver
To handle non-periodic boundary conditions (`symmetric`, `reflect`, `constant` with zero fill) without Fourier border leakage, Module D also provides a spatial Conjugate Gradient solver for the normal equations:
$$(H^* H + \lambda L^* L) U = H^* T$$
Because $H^* H + \lambda L^* L$ is symmetric positive definite for $\lambda > 0$, CG solves the normal equations iteratively with warm/cold tolerance control.

---

## 7. Display-Constrained Bounded Optimization (Module E)

### 7.1 Projected Gradient Descent (PGD) & Monotone FISTA (MFISTA)
To solve the true bounded problem ($0.0 \le U \le 1.0$), Euclidean projection onto the box constraint is enforced **inside every optimization step**:

$$\Pi_{[0, 1]}(U) = \mathrm{clip}(U, 0.0, 1.0)$$

1. **Analytical Lipschitz Constant & Step Size:**
   For $J(U) = \frac{1}{2}\|W \odot (H_0(U) + b - T)\|_2^2 + \lambda_s \|\nabla U\|_2^2 + \lambda_d \|U - T\|_2^2$, the exact global gradient Lipschitz upper bound implemented in `inverse_problem.py` is:
   $$L \le \|H_0^* H_0\|_2 \cdot \|W\|_\infty^2 + 2 \lambda_s \|\nabla^* \nabla\|_2 + 2 \lambda_d, \quad \|\nabla^* \nabla\|_2 < 8.0 \implies 2\lambda_s \|\nabla^* \nabla\|_2 < 16 \lambda_s$$
   where $\|H_0^* H_0\|_2$ of the strictly linear blur component is estimated by power iteration on the active image shape. The step size is $\gamma = \text{step\_size\_scale} / L$ (default $\text{step\_size\_scale} = 1.0$).

2. **Projected Gradient Descent (PGD):**
   $$U^{(k+1)} = \Pi_{[0, 1]}\left( U^{(k)} - \gamma \nabla J(U^{(k)}) \right)$$

3. **Monotone Fast Iterative Shrinkage-Thresholding Algorithm (MFISTA):**
   Accelerates convergence from $O(1/k)$ to $O(1/k^2)$ using FISTA extrapolation followed by strict monotonicity safeguarding:
   - Candidate update $Z^{(k)} = \Pi_{[0, 1]}\left( Y^{(k)} - \gamma \nabla J(Y^{(k)}) \right)$.
   - If $J(Z^{(k)}) \le J(U^{(k)})$, accept $U^{(k+1)} = Z^{(k)}$ and advance momentum $t_{k+1} = \frac{1 + \sqrt{1 + 4 t_k^2}}{2}$, $Y^{(k+1)} = U^{(k+1)} + \frac{t_k - 1}{t_{k+1}}(U^{(k+1)} - U^{(k)})$.
   - **Monotone Fallback:** If $J(Z^{(k)}) > J(U^{(k)})$, reject $Z^{(k)}$, take a direct PGD step from $U^{(k)}$ (`fallback_pgd_step`), reset momentum $t_{k+1} = 1$, and set $Y^{(k+1)} = U^{(k+1)}$, guaranteeing non-increasing objective sequence $J(U^{(k+1)}) \le J(U^{(k)})$.
   - First-order stationarity is reported via the projected-gradient mapping norm $\|G_\gamma(U)\|_2 = \left\|\frac{1}{\gamma}\left(U - \Pi_{[0, 1]}(U - \gamma \nabla J(U))\right)\right\|_2$.

---

## 8. Richardson-Lucy Deconvolution Reference (Module F)

Richardson-Lucy multiplicative deconvolution includes the adjoint-of-ones boundary normalization denominator (verified in Section 13.2):
$$U^{(k+1)} = U^{(k)} \cdot \frac{H_0^*\left( \frac{T}{H_0(U^{(k)}) + \epsilon} \right)}{\max(H_0^*(\mathbf{1}), \epsilon)}$$
- Naturally preserves non-negativity ($U \ge 0$) when $U^{(0)} > 0$.
- **Lacks an upper bound:** Because physical displays cannot exceed peak luminance ($1.0$), applying RL to high-contrast optotypes drives bright edge halos well above $1.0$ (e.g., $U_{\text{max}} = 10.58$ with $30.98\%$ OOB pixels on 18pt text in Case 2). Subsequent clamping introduces contrast halo errors and higher linear RMSE ($0.1703$ vs. $0.1392$ for Constrained MFISTA).

---

## 9. Comprehensive Quantitative Results (252 Benchmark Trials)

Configured via [`research/configs/phase54_benchmark_config.json`](../configs/phase54_benchmark_config.json) (`seed=42`, `standard_desktop_24in_fhd`, $7 \times 7$ subpixel PSF quadrature, `boundary_mode="symmetric"`), the complete Phase 5.4 suite executed **all 42 deterministic `512x512` targets $\times$ 6 optical cases = 252 trials** in **$348.73\text{ s}$** (peak Python memory **$220.7\text{ MB}$**).

### 9.1 Aggregate Performance by Optical Case ($N = 42$ Targets per Case, 252 Total)

Both linear-light luminance metrics and IEC 61966-2-1 sRGB metrics are reported explicitly side-by-side (`PSNR_lin` vs. `PSNR_sRGB`), alongside mean out-of-bounds raw pre-clipping percentage (`OOB %`) and operational pass rate ($\Delta \text{PSNR}_{\text{sRGB}} \ge 0.1\text{ dB}$, lower linear RMSE, halo RMS increase $\le 0.02$).

| Optical Case (Radius) | Method | Mean $\text{PSNR}_{\text{lin}}$ (dB) | Mean $\text{PSNR}_{\text{sRGB}}$ (dB) | Mean $\text{SSIM}_{\text{sRGB}}$ | Mean $\text{RMSE}_{\text{lin}}$ | Mean OOB Raw (%) | Operational Pass Rate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Case 0: Diffraction-Limited ($0.00\text{ D}$, $k=9$)** | Uncomp | $39.98$ | $30.54$ | $0.9498$ | $0.0160$ | $0.00\%$ | — |
| | Wiener | $41.62$ | $31.66$ | $0.9501$ | $0.0151$ | $42.92\%$ | — |
| | Tikhonov | $42.42$ | $32.09$ | $0.9501$ | $0.0150$ | $47.22\%$ | — |
| | RL (30it) | $45.24$ | $34.95$ | $0.9502$ | $0.0152$ | $26.07\%$ | — |
| | **Constrained MFISTA** | **$45.29$** | **$34.97$** | **$0.9502$** | **$0.0149$** | **$0.00\%$** | **$18/42$** (`22` binary/KKT invariant) |
| **Case 1: Mild Defocus ($+0.50\text{ DS}$, $k=10$)** | Uncomp | $21.65$ | $20.20$ | $0.7311$ | $0.1320$ | $0.00\%$ | — |
| | Wiener | $15.57$ | $15.97$ | $0.5986$ | $0.2398$ | $50.40\%$ | — |
| | Tikhonov | $16.89$ | $16.84$ | $0.6223$ | $0.2085$ | $49.57\%$ | — |
| | RL (30it) | $19.27$ | $21.75$ | $0.7678$ | $0.1892$ | $17.41\%$ | — |
| | **Constrained MFISTA** | **$23.08$** | **$21.38$** | **$0.7417$** | **$0.1283$** | **$0.00\%$** | **$23/42$** |
| **Case 2: Moderate Defocus ($+1.50\text{ DS}$, $k=19$)** | Uncomp | $17.94$ | $17.20$ | $0.5931$ | $0.1894$ | $0.00\%$ | — |
| | Wiener | $12.62$ | $13.08$ | $0.4903$ | $0.2834$ | $63.88\%$ | — |
| | Tikhonov | $12.34$ | $12.88$ | $0.5045$ | $0.2897$ | $65.44\%$ | — |
| | RL (30it) | $16.15$ | $18.23$ | $0.6024$ | $0.2347$ | $20.85\%$ | — |
| | **Constrained MFISTA** | **$19.04$** | **$18.15$** | **$0.6148$** | **$0.1806$** | **$0.00\%$** | **$27/42$** |
| **Case 3: Strong Defocus ($+3.00\text{ DS}$, $k=35$)** | Uncomp | $16.24$ | $15.70$ | $0.5941$ | $0.2160$ | $0.00\%$ | — |
| | Wiener | $11.69$ | $12.58$ | $0.5007$ | $0.3135$ | $61.10\%$ | — |
| | Tikhonov | $10.37$ | $11.65$ | $0.4894$ | $0.3545$ | $69.26\%$ | — |
| | RL (30it) | $15.20$ | $16.84$ | $0.5981$ | $0.2484$ | $26.66\%$ | — |
| | **Constrained MFISTA** | **$17.33$** | **$16.66$** | **$0.6040$** | **$0.2078$** | **$0.00\%$** | **$24/42$** |
| **Case 4: WTR Astigmatism ($0/-2.00\times 0^\circ$, $k=10$)** | Uncomp | $25.10$ | $22.68$ | $0.7310$ | $0.1391$ | $0.00\%$ | — |
| | Wiener | $21.79$ | $20.59$ | $0.5928$ | $0.2261$ | $52.46\%$ | — |
| | Tikhonov | $21.96$ | $20.63$ | $0.5848$ | $0.2464$ | $58.27\%$ | — |
| | RL (30it) | $27.66$ | $27.21$ | $0.7275$ | $0.1870$ | $21.29\%$ | — |
| | **Constrained MFISTA** | **$29.94$** | **$27.03$** | **$0.7379$** | **$0.1342$** | **$0.00\%$** | **$23/42$** |
| **Case 6: Oblique Astigmatism ($0/-2.00\times 45^\circ$, $k=19$)** | Uncomp | $18.61$ | $17.66$ | $0.6358$ | $0.1740$ | $0.00\%$ | — |
| | Wiener | $12.70$ | $13.09$ | $0.4656$ | $0.2809$ | $62.78\%$ | — |
| | Tikhonov | $12.38$ | $12.81$ | $0.4546$ | $0.2856$ | $66.55\%$ | — |
| | RL (30it) | $16.60$ | $18.59$ | $0.6291$ | $0.2193$ | $21.12\%$ | — |
| | **Constrained MFISTA** | **$19.42$** | **$18.39$** | **$0.6473$** | **$0.1676$** | **$0.00\%$** | **$24/42$** |

Across all **252 trials**: Constrained MFISTA achieved **zero out-of-bounds pixels ($0.00\%$)**, non-negative linear-light PSNR changes in **252/252 trials** (`min = 0.00 dB`, `median = +0.22 dB`, `mean = +2.43 dB`, `max = +44.63 dB`), reduced overall mean linear RMSE from $0.1444$ to $0.1389$, met all operational acceptance criteria in **$139/252$ trials ($55.2\%$)**, and executed in $81.7\text{ ms}$ to $1750.5\text{ ms}$ per $512\times 512$ image (median **$494.6\text{ ms}$**, mean **$538.7\text{ ms}$**, depending on blur radius $k$ and iteration count $1\text{--}150$).

### 9.2 Spotlight Results on 18pt Text (`text_sans_18pt_regular_bow.png`)

| Optical Case | Method | $\text{PSNR}_{\text{lin}}$ (dB) | $\text{PSNR}_{\text{sRGB}}$ (dB) | $\text{SSIM}_{\text{sRGB}}$ | $\text{RMSE}_{\text{lin}}$ | Michelson Ret. (%) | OOB Raw (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Case 0 ($0.00\text{ D}$)** | Uncompensated $H(T)$ | $38.31$ | $29.11$ | $0.9948$ | $0.0121$ | $95.41\%$ | $0.00\%$ |
| | Wiener $H(U_W)$ | $40.10$ | $29.81$ | $0.9956$ | $0.0099$ | $95.65\%$ | $16.49\%$ |
| | Tikhonov $H(U_T)$ | $40.13$ | $29.81$ | $0.9956$ | $0.0098$ | $95.65\%$ | $28.94\%$ |
| | **Constrained $H(U_C)$** | **$40.14$** | **$29.81$** | **$0.9956$** | **$0.0098$** | **$95.65\%$** | **$0.00\%$** (`2.9% / 95.0%` active) |
| | Richardson-Lucy $H(U_{RL})$ | $39.78$ | $29.87$ | $0.9956$ | $0.0103$ | $95.70\%$ | $27.98\%$ |
| **Case 1 ($+0.50\text{ DS}$)** | Uncompensated $H(T)$ | $19.58$ | $18.81$ | $0.9049$ | $0.1050$ | $68.53\%$ | $0.00\%$ |
| | Wiener $H(U_W)$ | $14.43$ | $17.05$ | $0.7961$ | $0.1900$ | $67.08\%$ | $30.97\%$ |
| | Tikhonov $H(U_T)$ | $15.90$ | $17.88$ | $0.8237$ | $0.1604$ | $72.68\%$ | $48.14\%$ |
| | **Constrained $H(U_C)$** | **$19.79$** | **$19.19$** | **$0.9093$** | **$0.1025$** | **$78.95\%$** | **$0.00\%$** (`4.0% / 95.1%` active) |
| | Richardson-Lucy $H(U_{RL})$ | $16.78$ | $19.77$ | $0.8949$ | $0.1449$ | $94.87\%$ | $21.81\%$ |
| **Case 2 ($+1.50\text{ DS}$)** | Uncompensated $H(T)$ | $16.68$ | $16.93$ | $0.8387$ | $0.1466$ | $37.24\%$ | $0.00\%$ |
| | Wiener $H(U_W)$ | $12.48$ | $15.80$ | $0.8174$ | $0.2378$ | $42.79\%$ | $59.30\%$ |
| | Tikhonov $H(U_T)$ | $11.91$ | $15.53$ | $0.8056$ | $0.2537$ | $47.73\%$ | $60.72\%$ |
| | **Constrained $H(U_C)$** | **$17.13$** | **$17.34$** | **$0.8500$** | **$0.1392$** | **$50.85\%$** | **$0.00\%$** (`4.2% / 95.1%` active) |
| | Richardson-Lucy $H(U_{RL})$ | $15.38$ | $17.46$ | $0.8291$ | $0.1703$ | $68.47\%$ | $30.98\%$ |
| **Case 3 ($+3.00\text{ DS}$)** | Uncompensated $H(T)$ | $15.75$ | $16.30$ | $0.8363$ | $0.1632$ | $17.76\%$ | $0.00\%$ |
| | Wiener $H(U_W)$ | $11.87$ | $15.44$ | $0.8345$ | $0.2550$ | $37.82\%$ | $60.72\%$ |
| | Tikhonov $H(U_T)$ | $9.37$ | $13.88$ | $0.8089$ | $0.3399$ | $42.17\%$ | $68.65\%$ |
| | **Constrained $H(U_C)$** | **$15.99$** | **$16.57$** | **$0.8336$** | **$0.1587$** | **$25.61\%$** | **$0.00\%$** (`4.6% / 94.4%` active) |
| | Richardson-Lucy $H(U_{RL})$ | $14.48$ | $16.67$ | $0.8272$ | $0.1889$ | $42.52\%$ | $45.55\%$ |

---

## 10. Feasibility Analysis: Successful vs. Failed Compensation Regimes

### 10.1 Successful Pre-Compensation Regimes
1. **Interior-Contrast Targets (`contrast` category: $39/48 = 81.2\%$ pass rate):**
   - On `contrast_bars_michelson_25.png` ($L \in [0.376, 0.624]$), constrained optimization raises retinal fidelity from $29.76\text{ dB}$ to **$36.69\text{ dB}$** (**$+6.93\text{ dB}$** linear; $33.22 \to 40.05\text{ dB}$, **$+6.83\text{ dB}$** sRGB) at $+0.50\text{ DS}$ (Case 1), and by $+3.20\text{ dB}$ / $+3.18\text{ dB}$ at $+1.50\text{ DS}$ (Case 2) and $+6.04\text{ dB}$ / $+6.02\text{ dB}$ at $+3.00\text{ DS}$ (Case 3). Because pixel values start far from $0.0$ and $1.0$, pre-emphasis overshoots stay mostly inside display limits (`6.1% / 6.1%` active saturation at $+0.50\text{ DS}$).
2. **Dark-Text-on-Light-Background (`text` category: $68/78 = 87.2\%$ pass rate):**
   - Consistently achieves positive sRGB and linear gains across $+0.50$ to $+1.50\text{ DS}$ and astigmatic cases without halo blowup (e.g., `+0.29` to `+1.24 dB` sRGB across `text_sans_10pt_regular_bow` and `text_sans_18pt_regular_bow`).
3. **Orientation-Dependent Astigmatism (Case 4 WTR vs. Case 6 Oblique):**
   - Under WTR astigmatism (`0 / -2.00 x 0 deg`, vertical meridian blurred), vertical bar gratings (`contrast_bars_michelson_25.png`) see negligible vertical blur and reach **$+44.01\text{ dB}$** gain ($48.96 \to 92.97\text{ dB}$ linear), while $45^\circ$ diagonal patterns under $45^\circ$ oblique astigmatism stay crisp along one axis.

### 10.2 Failed, Invariant, and Ineffective Regimes
1. **White-on-Black Polarity Toe-Slope Divergence (`text_sans_14pt_regular_wob.png`):**
   - Because optical pre-emphasis adds positive luminance halos around bright strokes against $U=0.0$ black backgrounds while $U < 0$ is impossible, Constrained MFISTA improves linear RMSE/PSNR (`+0.10` to `+0.37 dB` linear) yet **reduces sRGB PSNR** by `$-0.09$` to `$-0.60\text{ dB}$` because the IEC 61966-2-1 sRGB curve amplifies tiny linear black-level lifts by its $12.92\times$ near-black toe slope.
2. **Strictly Binary / Step-Edge Gamut Saturation (`edge`: $0/30$, `geometric`: $6/42 = 14.3\%$):**
   - Binary `{0.0, 1.0}` stimuli with balanced step boundaries (`geom_checkerboard_med_16px.png` in Cases 0–4; `edge_horizontal_knife.png`, `edge_vertical_knife.png`) sit at exact first-order KKT stationarity at initialization ($U^{(0)} = T$, `iterations=1`, $\|G_\gamma\|_2 \approx 0$), preventing any pre-compensation movement within $[0, 1]$.
3. **Strong Defocus OTF Cutoffs ($+3.00\text{ DS}$, $k=35\text{ px}$) & Fine Crosshatch Lines (`line_crosshatch_w1_s8.png`):**
   - Spatial frequencies near/beyond the first OTF null suffer irreversible contrast attenuation; unconstrained Wiener/Tikhonov blow up to `61–69%` out-of-bounds pixels and degrade retinal fidelity by **$4.0\text{--}5.9\text{ dB}$** below doing nothing.

---

## 11. Regularization Sensitivity Analysis

Evaluated using [`run_regularization_sensitivity_study()`](../src/visionfree_research/simulation/experiments_precomp.py) under **Case 2 Moderate Defocus ($+1.50\text{ DS}$, $k=19$)** across $\lambda \in [10^{-5}, 1.0]$ for both `text_sans_18pt_regular_bow.png` (`Uncomp`: $16.68\text{ dB}$ linear / $16.93\text{ dB}$ sRGB / $0.8387$ $\text{SSIM}_{\text{sRGB}}$) and `contrast_bars_michelson_25.png` (`Uncomp`: $24.51\text{ dB}$ linear / $27.98\text{ dB}$ sRGB / $0.7107$ $\text{SSIM}_{\text{sRGB}}$):

### Table 11.1 — 18pt Text (`text_sans_18pt_regular_bow.png`, Case 2 $+1.50\text{ DS}$)

| $\lambda$ | Tikhonov $\text{PSNR}_{\text{lin}}$ | Tikhonov $\text{PSNR}_{\text{sRGB}}$ | Tikhonov OOB (%) / `[min, max]` | Constrained $\text{PSNR}_{\text{lin}}$ | Constrained $\text{PSNR}_{\text{sRGB}}$ | Constrained $\text{SSIM}_{\text{sRGB}}$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $10^{-5}$ | $6.96\text{ dB}$ | $11.82\text{ dB}$ | $90.36\%$ (`[-88.62, +64.80]`) | **$17.13\text{ dB}$** | **$17.34\text{ dB}$** | $0.8500$ |
| $10^{-4}$ | $8.56\text{ dB}$ | $13.23\text{ dB}$ | $75.22\%$ (`[-60.79, +36.33]`) | **$17.13\text{ dB}$** | **$17.34\text{ dB}$** | $0.8500$ |
| $10^{-3}$ | $11.91\text{ dB}$ | $15.53\text{ dB}$ | $60.72\%$ (`[-26.94, +15.36]`) | $17.13\text{ dB}$ | $17.34\text{ dB}$ | **$0.8501$** |
| $10^{-2}$ | $14.93\text{ dB}$ | $16.96\text{ dB}$ | $53.10\%$ (`[-8.30, +5.50]`) | $17.08\text{ dB}$ | $17.30\text{ dB}$ | $0.8495$ |
| $10^{-1}$ | $16.78\text{ dB}$ | $17.36\text{ dB}$ | $48.64\%$ (`[-1.45, +2.23]`) | $16.85\text{ dB}$ | $17.14\text{ dB}$ | $0.8421$ |
| $1.0$ | $16.81\text{ dB}$ | $17.15\text{ dB}$ | $41.97\%$ (`[+0.02, +1.24]`) | $16.69\text{ dB}$ | $16.95\text{ dB}$ | $0.8392$ |

### Table 11.2 — 25% Michelson Contrast Bars (`contrast_bars_michelson_25.png`, Case 2 $+1.50\text{ DS}$)

| $\lambda$ | Tikhonov $\text{PSNR}_{\text{lin}}$ | Tikhonov $\text{PSNR}_{\text{sRGB}}$ | Tikhonov OOB (%) / `[min, max]` | Constrained $\text{PSNR}_{\text{lin}}$ | Constrained $\text{PSNR}_{\text{sRGB}}$ | Constrained $\text{SSIM}_{\text{sRGB}}$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $10^{-5}$ | $18.11\text{ dB}$ | $21.64\text{ dB}$ | $87.50\%$ (`[-3.10, +4.10]`) | **$27.73\text{ dB}$** | **$31.18\text{ dB}$** | **$0.8207$** |
| $10^{-4}$ | $16.24\text{ dB}$ | $19.74\text{ dB}$ | $87.50\%$ (`[-1.65, +2.65]`) | $27.71\text{ dB}$ | $31.16\text{ dB}$ | $0.8207$ |
| $10^{-3}$ | $22.88\text{ dB}$ | $26.29\text{ dB}$ | $62.50\%$ (`[-0.85, +1.85]`) | $27.37\text{ dB}$ | $30.81\text{ dB}$ | $0.7993$ |
| $10^{-2}$ | $26.09\text{ dB}$ | $29.56\text{ dB}$ | $0.00\%$ (`[0.001, 0.999]`) | $25.76\text{ dB}$ | $29.21\text{ dB}$ | $0.7131$ |
| $10^{-1}$ | $25.72\text{ dB}$ | $29.17\text{ dB}$ | $0.00\%$ (`[0.259, 0.741]`) | $25.38\text{ dB}$ | $28.84\text{ dB}$ | $0.7011$ |
| $1.0$ | $25.50\text{ dB}$ | $28.96\text{ dB}$ | $0.00\%$ (`[0.304, 0.696]`) | $24.74\text{ dB}$ | $28.21\text{ dB}$ | $0.7122$ |

No single regularization constant $\lambda$ maximizes quality across both high-contrast full-gamut text (where Tikhonov prefers $\lambda = 10^{-1}$ merely to avoid extreme negative/super-white excursions and Constrained MFISTA plateaus smoothly near $\lambda_s \le 10^{-3}$) and interior-gamut contrast bars (where Constrained MFISTA gains over $3.1\text{ dB}$ sRGB at $\lambda_s \in [10^{-5}, 10^{-4}]$ while over-regularization at $\lambda \ge 10^{-2}$ collapses contrast improvement).

---

## 12. Scientific Limitations & Safety Disclaimers

1. **Paraxial Monochromatic Assumption:** All calculations assume monochromatic photopic illumination ($\lambda = 550\text{ nm}$) without chromatic aberration or off-axis astigmatism.
2. **Fixed Viewing Distance:** Pre-compensation assumes a calibrated, static pupil position and viewing distance ($d_{\text{view}} = 65\text{ cm}$). Natural head movements alter retinal blur scales.
3. **No Medical Claims:** Numerical improvements in PSNR/SSIM do **not** imply clinical visual acuity restoration. **Optical pre-compensation does not replace corrective eyewear (spectacles or contact lenses).**
4. **Data Privacy & Integrity:** Zero personal prescription data was accessed. All 42 original benchmark target images in `research/data/benchmarks/targets/` remain completely unmodified and verified against SHA-256 hashes.

---

## 13. Independent Optimization Audit and Corrections (Phase 5.4.1)

In accordance with Phase 5.4.1, an independent numerical optimization and computational imaging audit was conducted across the Phase 5.4 implementation. Below is the systematic documentation of audited findings, mathematical discrepancies, corrections, and scientific reconciliations.

### 13.1 Lipschitz Constant and Step-Size Correction

- **Original Statement:** The report gave $L \le \max(W^2) + 8 \lambda_s + 2 \lambda_d$ and assumed $\|H\|_2 \le 1$.
- **Mathematical Audit Findings:**
  1. **Derivative Factor of 2:** The smoothness term is $J_{\text{smooth}}(U) = \lambda_s \|\nabla U\|_2^2$. Its gradient is $\nabla J_{\text{smooth}}(U) = 2 \lambda_s \nabla^* \nabla U$. Therefore, the spectral norm contribution from smoothness is $2 \lambda_s \|\nabla^* \nabla\|_2$.
  2. **Spectral Norm of 2D Discrete Laplacian:** For an image of dimensions $H \times W$ with forward differences and Neumann boundary conditions, the exact eigenvalues of $\nabla^* \nabla = D_x^* D_x + D_y^* D_y$ are:
     $$\lambda_{j, k} = 4 \sin^2\left(\frac{j \pi}{2 W}\right) + 4 \sin^2\left(\frac{k \pi}{2 H}\right), \quad j \in [0, W-1], \quad k \in [0, H-1]$$
     The maximum eigenvalue is strictly bounded by:
     $$\lambda_{\text{max}}(\nabla^* \nabla) = 4 \sin^2\left(\frac{(W-1)\pi}{2W}\right) + 4 \sin^2\left(\frac{(H-1)\pi}{2H}\right) < 8.0$$
     Multiplying by the factor 2 from the gradient yields:
     $$\|\nabla^2 J_{\text{smooth}}\|_2 = 2 \lambda_s \|\nabla^* \nabla\|_2 < \mathbf{16.0 \cdot \lambda_s}$$
     The original formula used $8 \lambda_s$, underestimating the smoothness Hessian contribution by a factor of 2.
  3. **Operator Norm of Blur Operator $\|H\|_2$:**
     - For `boundary_mode="constant"` (zero fill), $\|H^* H\|_2 \le 1.0$ strictly holds.
     - For `boundary_mode="symmetric"` and `boundary_mode="reflect"`, the boundary extension operator $P$ duplicates pixel values at the borders, so $\|P(U)\|_2 > \|U\|_2$.
     - Numerical power iteration confirms that $\|H^* H\|_2$ can reach **$1.036$** (`symmetric`) and **$1.208$** (`reflect`). Assuming $\|H\|_2 \le 1$ unconditionally was inaccurate.
- **Remediation & Correction:**
  Updated `InverseOpticalProblem.lipschitz_constant()` in `inverse_problem.py` and `ForwardBlurOperator.spectral_norm()`:
  $$L \le \|H^* H\|_2 \cdot \|W\|_\infty^2 + 16.0 \cdot \lambda_s + 2.0 \cdot \lambda_d$$
  where $\|H^* H\|_2$ is estimated dynamically via power iteration. Dedicated regression test `test_lipschitz_constant_with_large_smoothness` verifies this bound.

### 13.2 Richardson-Lucy Normalization Denominator $H^*(\mathbf{1})$

- **Original Statement:** The unconstrained update was implemented as $U^{(k+1)} = U^{(k)} \cdot H^*(T / H(U^{(k)}))$.
- **Mathematical Audit Findings:**
  1. In classical Richardson-Lucy deconvolution (Lucy 1974), the continuous update requires dividing by the adjoint of an all-ones field:
     $$U^{(k+1)}(x) = U^{(k)}(x) \cdot \frac{H^*\left(\frac{T}{H(U^{(k)})}\right)(x)}{H^*(\mathbf{1})(x)}$$
  2. For `boundary_mode="symmetric"`, $H^*(\mathbf{1}) \equiv 1.0$ uniformly, which masked the missing denominator during initial symmetric tests.
  3. However, for `boundary_mode="constant"`, $H^*(\mathbf{1})$ drops to $0.36$ at the border due to energy loss outside the frame. Without $H^*(\mathbf{1})$, constant uniform images collapse to $0.0567$ or explode to $2.845$.
  4. For `boundary_mode="reflect"`, $H^*(\mathbf{1})$ oscillates between $0.36$ and $1.44$.
- **Remediation & Correction:**
  Updated `richardson_lucy.py` to precompute `ht_ones = np.maximum(op.adjoint(np.ones_like(t_arr)), epsilon)` and normalize the correction ratio. Dedicated regression test `test_richardson_lucy_normalization_denominator_invariance` confirms uniform constant invariance across all boundary modes.

### 13.3 Monotone FISTA & Projected Gradient Mapping

- **Audit Findings:** Standard FISTA momentum steps can occasionally produce objective increases before restart.
- **Remediation:** Enforced Monotone FISTA (MFISTA) logic in `constrained_precomp.py`: if a momentum candidate $z^{(k)}$ yields $J(z^{(k)}) > J(U^{(k)})$, the algorithm immediately falls back to the projected gradient descent step from $U^{(k)}$, guaranteeing strict non-increasing monotonicity $J(U^{(k+1)}) \le J(U^{(k)})$.
- **Optimality Metric:** Added computation and reporting of the projected-gradient mapping norm:
  $$G_\gamma(U) = \frac{1}{\gamma} (U - \Pi_{[0, 1]}(U - \gamma \nabla J(U)))$$
  which rigorously measures first-order KKT stationarity.

### 13.4 Physical & Photometric Analysis of the +6.93 dB Linear (+6.83 dB sRGB) Gain

- **Audit Investigation:** The large gain on `contrast_bars_michelson_25.png` under Case 1 ($+0.50\text{ DS}$) was independently verified across both linear-light and sRGB domains to rule out normalization artifacts.
- **Physical Explanation:**
  1. `contrast_bars_michelson_25.png` has $25\%$ Michelson contrast centered around mid-gray ($0.50$), spanning normalized linear luminance $L \in [0.376, 0.624]$.
  2. Because target pixels sit far from the hardware emission bounds ($0.0$ and $1.0$), the display has substantial interior headroom ($[0.0, 0.376)$ and $(0.624, 1.0]$) to synthesize pre-emphasis oscillations with minimal active saturation ($6.1\%$ lower / $6.1\%$ upper at $+0.50\text{ DS}$), raising linear PSNR from $29.76\text{ dB}$ to **$36.69\text{ dB}$** (`+6.93 dB`) and sRGB PSNR from $33.22\text{ dB}$ to **$40.05\text{ dB}$** (`+6.83 dB`). Under $5\%$ Michelson contrast (`contrast_bars_michelson_05.png`), zero pixels saturate (`0.0% / 0.0%`) and linear gain reaches **`+13.59 dB`** ($43.06 \to 56.65\text{ dB}$).
  3. By contrast, full-gamut black-on-white text (`text_sans_18pt_regular_bow.png`) places $96.2\%$ of target pixels directly at $0.0$ or $1.0$. Because negative light ($U < 0$) and super-white light ($U > 1$) are physically impossible, $99.1\%$ of Case 1 pixels hit active bounds (`4.0% / 95.1%`), capping improvement to `+0.21 dB` linear / `+0.37 dB` sRGB.
- **Scientific Implication:** Display pre-compensation yields substantially larger objective gains on interior-contrast imagery than on full-gamut binary text.

### 13.5 Reconciling Photometric Domains & Regularization Sweep Metrics

- **Discrepancy Investigated:** Early drafts mixed sRGB and linear-light PSNR columns across Phase 5.3 and Phase 5.4 tables (e.g., comparing Phase 5.3 $19.71\text{ dB}$ sRGB on 14pt BoW text against Phase 5.4 linear PSNR on 18pt text and unconstrained Tikhonov clipping).
- **Reconciliation & Domain Discipline:**
  - All Phase 5.4 benchmark manifests (`phase54_benchmark_manifest.json`, `phase54_benchmark_results.csv`, `phase54_regularization_sweep.json`) now report **both** photometric domains explicitly (`psnr_linear_db`, `ssim_linear` vs. `psnr_srgb_db`, `ssim_srgb`).
  - Under Case 2 ($+1.50\text{ DS}$) on `text_sans_18pt_regular_bow.png`, uncompensated blur yields **$16.68\text{ dB}$ linear ($16.93\text{ dB}$ sRGB)**.
  - Unconstrained Fourier Tikhonov at $\lambda = 10^{-3}$ drives raw solutions to $[-26.94, +15.36]$ ($60.72\%$ out of bounds); post-hoc clipping to $[0, 1]$ destroys phase cancellation and collapses retinal fidelity to **$11.91\text{ dB}$ linear ($15.53\text{ dB}$ sRGB)**—a $-4.77\text{ dB}$ linear / $-1.40\text{ dB}$ sRGB penalty below doing nothing.
  - Constrained MFISTA ($0 \le U \le 1$) eliminates out-of-bounds clipping completely ($0.00\%$) and achieves **$17.13\text{ dB}$ linear ($17.34\text{ dB}$ sRGB)** (`+0.45 dB` linear / `+0.41 dB` sRGB over uncompensated).
  - Furthermore, on white-on-black text (`text_sans_14pt_regular_wob.png`, Case 1), linear optimization improves linear PSNR ($21.99 \to 22.36\text{ dB}$) while slightly lowering sRGB PSNR ($20.01 \to 19.61\text{ dB}$) because IEC 61966-2-1 sRGB encoding amplifies small positive dark-background halos by its $12.92\times$ near-black toe slope.

### 13.6 Affine vs. Linear Operator in Constant Boundary Mode

- **Audit Findings:** When `boundary_mode="constant"` with non-zero fill $c_{\text{val}} \ne 0.0$ (e.g., $c_{\text{val}} = 1.0$), the mapping $H(U) = H_0(U) + b(c_{\text{val}})$ is an **affine operator**, not a linear operator.
- **Clarification:** The adjoint operator $H^*$ strictly applies to linear transformations. For non-zero constant surrounds, the background contribution $b(c_{\text{val}})$ must be treated as an affine constant offset in the target residual: $T_{\text{eff}} = T - b(c_{\text{val}})$, ensuring the optimization gradient $\nabla J(U) = H_0^*(H_0(U) - T_{\text{eff}})$ remains mathematically exact.

