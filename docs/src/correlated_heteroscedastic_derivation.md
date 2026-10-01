# Correlated Heteroscedastic Noise for Multi-Output GPs

<!-- Two independent adversarial referees reviewed an earlier version of this document
(covering three candidate methods). We folded in all fatal and major findings. A later
revision removed two of those methods (never shipped, or shipped then removed) and
rewrote the remaining sections to match the method that actually ships today. See §4 for
the status log. -->

This document derives and analyzes the soundness of the multi-output heteroscedastic
Gaussian-process noise model in `HeteroscedasticGPs` — residual PCA and dual PCA (the
`ResidualPCA*`/`DualPCA*` types in `src/HeteroscedasticGPs/multi/`, reached with
`ResidualPCA(scale=false)` and `DualPCA()`). The default `ResidualPCA()` fits
[`ResidualPCAGP`](@ref) instead, which applies the PCA to per-output scaled residuals.
Read it adversarially:
every claim states its assumptions and the exact regime where it is exact versus
approximate.

## 0. Notation

- Inputs `x ∈ ℝ^P`, outputs `y(x) ∈ ℝ^D`, training set `{(xₙ, yₙ)}ₙ₌₁ᴺ`.
- Per-output standardization: `S = diag(σ₁,…,σ_D)`, mean `μ ∈ ℝ^D`, standardized output
  `ỹ = S⁻¹(y − μ)`. We define noise models in **standardized space** and map them back with
  `Cov(y|x) = S · Cov(ỹ|x) · S` and `E[y|x] = μ + S·E[ỹ|x]`.
- Observation model: `ỹ(x) = g̃(x) + e(x)`. Here `g̃` is the smooth signal and
  `e(x) ~ 𝒩(0, Σ̃(x))` is zero-mean noise. The object of interest is the **input-dependent
  noise covariance field** `Σ̃ : ℝ^P → 𝕊₊₊ᴰ` (symmetric positive-definite).
- A model is *correctly specified for the noise* if its hypothesis class for `Σ̃(·)`
  contains the truth.

The univariate building block is the Improved MLHGP (`SOImprovedMLHGP`, Zhang & Ni 2020,
refining Kersting et al. 2007). This method has three steps: fit a trend GP; regress the
`v`-th absolute residual moment `z = |r|ᵛ` with a second GP; and recover the **aleatoric**
noise variance `ϵ²(x) = (max(0, μ_z(x))·s_v)^{2/v}`, where `s_v = √π /(2^{v/2} Γ((v+1)/2))`
(`src/HeteroscedasticGPs/single/fit.jl`'s `fit(::Type{AbstractImprovedMLHGP}, ...)`;
`s_v` = `correction_factor(v)` in `src/HeteroscedasticGPs/heteroscedastic.jl`).

**Note:** the ImprovedMLHGP noise target is the *raw* `z = |r|ᵛ`, with **no**
trend-posterior-variance term. The `σ²_f` correction `g² = (|y−μ|² + σ²_f + ϵ²)/2` exists
only in the original `AbstractMLHGP` path (`single/fit.jl`'s `fit(::Type{AbstractMLHGP},
...)`), not on the ImprovedMLHGP path.

## 1. The residual/dual-PCA method, formalized

`_fit_residual_pca_mo` and its siblings (`_fit_residual_pca_mlhgp_mo`,
`_fit_residual_pca_hom_mo`, `_fit_dual_pca_imlhgp_mo`, `_fit_dual_pca_mlhgp_mo`,
`_fit_dual_pca_hom_mo`, all in `src/HeteroscedasticGPs/multi/fit.jl`) work as follows:

1. Fit `D` independent per-output signal GPs (homoscedastic). Each posterior mean at the
   training points is a linear smoother: `μ̂_d = H_d ỹ_d`, with `H_d = K_d(K_d+ϵ_d²I)⁻¹`
   (the standard kernel-ridge "hat matrix," symmetric with eigenvalues in `[0,1)`).
2. Form the residual `R = Ỹ − μ̂`, apply the leave-one-out (LOO) correction (§1.5), and
   center it.
3. Fix orthonormal `W ∈ ℝ^{D×K}` (`K ≤ D`, chosen by a retained-variance ratio `pratio`).
   `W` holds the leading eigenvectors of the **LOO-corrected residual covariance**
   `Ĉov(R)` — not the raw marginal covariance `Ĉov(ỹ)`, and not the raw (uncorrected)
   residual covariance either.
4. Compute scores `c = Wᵀ R`. Assume the components `c_k(x) = h_k(x) + η_k(x)` are
   **mutually independent**. Each has its own heteroscedastic noise, `η_k(x) ~ 𝒩(0, v_k(x))`.
5. Reconstruct. The implied standardized-space noise covariance is:

   > **Σ̃_PCA(x) = W diag(v(x)) Wᵀ + diag(λ_res)**, where `λ_res` is constant
   > (input-independent): `λ_res[d] = Σ_{k>K} W[d,k]² λ_k`, the per-output marginal
   > variance carried by the discarded PCs.

`DualPCA` (`_fit_dual_pca_*_mo`) additionally fits a **signal** basis `V` first, from PCA
of the smoothed means `F̄ = Hỹ` (§1.5 covers the LOO correction applied there too), then
applies the same residual-PCA construction (steps 2-5 above) to what's left after
projecting out the `V`-directions. `V` and `W` play separate, independent roles: `V`
captures shared *signal* directions, `W` captures shared *noise* directions.

### 1.1 Representability vs. what the method actually fits

**Proposition 1 (representability ⇔ commutation).** Set `K = D`. Consider the class
`{W diag(v(·)) Wᵀ : v(·) > 0}` for **some** fixed orthogonal `W`. This class contains the
field `Σ̃(·)` **iff** the family `{Σ̃(x) : x}` pairwise commutes:
`Σ̃(x)Σ̃(x′) = Σ̃(x′)Σ̃(x) ∀x,x′`.

*Proof.* (⇐) A pairwise-commuting family of symmetric matrices is *simultaneously*
orthogonally diagonalizable. A single orthogonal `U` exists such that `Uᵀ Σ̃(x) U` is
diagonal for **every** `x` (standard result; holds even with repeated eigenvalues, where we
choose the common eigenbasis jointly, not per-`x`). Set `W = U` and `v(x) = diag(Uᵀ Σ̃(x) U)`.
(⇒) If `Σ̃(x) = W diag(v(x)) Wᵀ` with fixed `W`, the same `U = W` diagonalizes every
`Σ̃(x)`. So they share a common invariant eigenframe, and hence commute. ∎

**Corollary 1c (necessary ≠ sufficient for the *implemented* method).** Proposition 1
concerns the existence of *some* `W`. The implemented method does not search over `W`. It
fixes `W` to the top eigenvectors of the LOO-corrected residual covariance `Ĉov(R)`. Write
each output's residual as `R_d = (I−H_d)ỹ_d = Δ_d + ξ_d`, with `Δ_d = (I−H_d)g̃_d` (the
signal GP's own fitting bias) and `ξ_d = (I−H_d)e_d` (noise passed through the same
smoother). To first order, `Ĉov(R) ≈ Ĉov(Δ) + Ĉov(ξ)`, and by the Davis-Kahan `sin Θ`
theorem the angular error between the fitted basis `Ŵ` and the true noise eigenbasis `U`
(in the commuting regime of Proposition 1) obeys:

> `‖sin Θ(Ŵ, U)‖ ≲ ( ‖Ĉov(Δ)‖ + ‖Ĉov(ξ) − 𝔼ₓ[Σ̃(x)]‖ ) / gap`

where `gap` is the eigengap of `𝔼ₓ[Σ̃(x)]` at truncation rank `K`. This is a materially
weaker failure mode than fitting `W` from the raw marginal covariance `Ĉov(ỹ)`: there, the
contaminating term is `Ĉov(g̃)`, the *full population signal covariance*, which does not
shrink as `N → ∞`. Here, the contaminating term `Ĉov(Δ)` is the signal GP's own
**fitting-bias** — it shrinks toward `0` as `N → ∞` under a consistent, correctly-specified
trend kernel, and stays nonzero only if the trend kernel is genuinely misspecified
(persistent underfitting). The `Ĉov(ξ) − 𝔼ₓ[Σ̃(x)]` term is the residual (post-LOO-correction)
finite-sample noise-covariance estimation error, which also shrinks with `N`. So residual/dual
PCA is exact only under a strictly stronger condition than commutation alone — the fitted
basis must also converge to the true noise eigenbasis `U` — but the convergence condition is
now a plug-in-estimation statement, not a structural population-signal-contamination one.

By the same argument, DualPCA's signal basis `V` is contaminated by `Ĉov(He)` — noise the
smoother fails to filter — not by the full noise covariance. `V` is "noise-attenuated," not
"noise-immune": true immunity would need zero observation noise.

Truncation `K < D` adds further error. The discarded directions carry input-dependent,
cross-output noise. The method replaces this noise with the constant isotropic floor
`λ_res`.

### 1.2 The diagonalization fallacy, quantified

Project the noise: `Wᵀ e(x) ~ 𝒩(0, Wᵀ Σ̃(x) W)`. The method keeps `diag(WᵀΣ̃(x)W)` and
discards the off-diagonal term `offdiag(WᵀΣ̃(x)W)`. This term is generically nonzero and
**x-dependent**.

For the full-rank case (`K=D`, no truncation), with `W` equal to the true noise eigenbasis,
the implied error is:

> `Σ̃_PCA(x) − Σ̃(x) = −W · offdiag(Wᵀ Σ̃(x) W) · Wᵀ`.

When `W` is only an approximation to the noise eigenbasis (Corollary 1c), an additional
error term appears from `Ŵ ≠ U`. Truncation to `K<D` drops the cross terms of the
discarded directions entirely.

### 1.3 Canonical counterexample (rotating noise) — *verified*

Let `D = 2` and `Σ̃(x) = R(θ(x)) diag(a², b²) R(θ(x))ᵀ`, with `θ(x) = (π/2)x` and `a ≠ b`.
For `x ≠ x′`, `Σ̃(x)` and `Σ̃(x′)` are rotations of a fixed anisotropic diagonal by
different angles. They **do not commute** (verified: `‖[Σ̃(0.5),Σ̃(1.2)]‖ = 2.787 ≠ 0`; the
isotropic case `a=b` gives `0`). By Proposition 1, no fixed `W` represents this field —
this holds regardless of how `W` is chosen (marginal-covariance PCA, residual PCA, or any
other fixed-basis method).

For a fixed basis at angle `θ_W`:

> `offdiag(WᵀΣ̃(x)W) = ½(a²−b²) sin(2(θ(x) − θ_W))`  (verified numerically, `a²=3,b²=1`),

This term is nonzero for generic `x`. `test_corr_het_gps.jl`'s testset C ("rotating noise")
exercises this regime directly.

### 1.4 Relation to OILMM

OILMM (Bruinsma et al. 2020) decouples a multi-output GP into independent latent GPs
*exactly*. But its proof requires the observation noise to commute with the projection
(isotropic, `σ²I`-type, in the orthogonal complement). Heteroscedastic noise violates
exactly this commutation condition (Proposition 1). So OILMM works only for homoscedastic
noise, and per-latent heteroscedastic noise cannot repair it.

### 1.5 The leave-one-out (LOO) residual correction

The residual `R_d = (I−H_d)ỹ_d` used in step 2 above is an **in-sample** residual: the
signal GP that produced `μ̂_d` was fit to the same data `R_d` is evaluated against. This
systematically shrinks `R_d` relative to the true noise `e_d`, since
`R_d = (I−H_d)g̃_d + (I−H_d)e_d` and `H_d`'s diagonal is strictly positive — each training
point's own target leaks into its own posterior mean.

The exact leave-one-out correction for a linear smoother (Rasmussen & Williams 2006, §5.4.2)
rescales each point's residual by `1/(1−H_d[i,i])`:

> `R_corrected[i] = R[i] / (1 − H_d[i,i])`,  equivalently `α_{d,i} / [C_d⁻¹]_{ii}`

where `α_d = C_d⁻¹(ỹ_d − μ_prior)` and `C_d` is the (already-computed, at fit time) Cholesky
factor of `K_d + ϵ_d²I`. This is implemented in `src/HeteroscedasticGPs/core.jl`'s
`_hat_diag`/`_loo_correct_residual`, and applied in every `_fit_residual_pca_*_mo`/
`_fit_dual_pca_*_mo` function before the PCA step. To guard against a near-interpolating
signal GP (`H_d[i,i] → 1`, e.g. from a very small optimized noise `ϵ_d` or near-duplicate
inputs), the hat-matrix diagonal is clamped at `default_loo_hat_max = 0.9` before inverting
— this caps the correction's blow-up factor at `10×` rather than letting a near-zero
in-sample residual amplify floating-point noise into a spuriously large corrected value.

This closes part of the gap in Corollary 1c's error bound (the `Ĉov(ξ) − 𝔼ₓ[Σ̃(x)]` term):
without it, `Ĉov(ξ)` would be a systematically shrunken estimate of the true noise
covariance, uneven across outputs whenever different outputs' signal GPs smooth by
different amounts. It does not close the `Ĉov(Δ)` term (the signal GP's own fitting bias),
which instead relies on the trend kernel being consistent and correctly specified.

## 2. Mean/noise separation and consistency

The method estimates `Σ̃(·)` from the residuals of a fitted mean. Consistency is
**conditional** on that mean being correctly specified and consistent (§1.1, Corollary 1c).
A consistent trend, combined with the LOO correction (§1.5), gives residual second moments
that converge to `Σ̃` as `N → ∞`. Without a consistent trend, the fitting-bias term
`Ĉov(Δ)` in Corollary 1c's bound does not vanish, and the estimated noise basis stays
contaminated regardless of the LOO correction.

We keep the mean simple (per-output for ResidualPCA; a first PCA pass over smoothed means
for DualPCA). A more tightly coupled multi-output mean is an orthogonal, optional
improvement. It does not affect noise-model soundness, given a consistent mean.

## 3. Summary

| Property | ResidualPCA | DualPCA |
|---|---|---|
| Class for `Σ̃(·)` | commuting fields, *and* `Ŵ → U` (Cor. 1c) | same, plus a separate signal basis `V` |
| PSD | rank-`K` + diag floor | rank-`K_ϵ` (noise) + rank-`K_f` (epistemic) + diag floor |
| Input-dep. cross-output noise | ✓ (via `K` noise-moment GPs) | ✓ (via `K_ϵ` noise-moment GPs) |
| Signal/noise separation | single residual basis | separate `V` (signal) and `W` (noise) bases |
| Inference | closed-form (IMLHGP/MLHGP/Homoscedastic) | closed-form (IMLHGP/MLHGP/Homoscedastic) |
| Cost class | `D` signal fits + `K` noise fits | `D` signal fits + `K_f` latent fits + `K_ϵ` noise fits |
| Bias caveats | Cor. 1c: fitting-bias `Ĉov(Δ)`; LOO-corrected finite-sample term | same, plus `V`'s own noise-attenuation (§1.1) |

## 4. Status of open points

1. Prop. 1 — representability (iff commute) is separated from the implemented method's
   exactness (Cor. 1c: needs the fitted basis to converge to the true noise eigenbasis).
2. LOO/self-influence correction — **implemented** (§1.5): closes the finite-sample
   residual-attenuation term in Corollary 1c's bound. The signal-GP fitting-bias term
   (`Ĉov(Δ)`) remains an open, standard consistency condition (needs a correctly-specified,
   consistent trend kernel) rather than something a residual correction can close.
3. Two previously-analyzed candidate methods (a modified-Cholesky covariance-regression
   model, and a precision-mixture model) were removed from this document: the former was
   implemented then removed from the codebase; the latter was never implemented. Neither
   exists in `src/` today. If either is revisited, re-derive its analysis fresh against
   whatever code actually ships, rather than resurrecting the old text.
4. The same attenuation mechanism as §1.5, in the single-output `AbstractMLHGP`/
   `AbstractImprovedMLHGP` building blocks — **partially addressed**, unevenly, with a
   known-incomplete fix on one side. See §5.

## 5. Single-output MLHGP/ImprovedMLHGP: the same bias, unevenly fixed

§1.5's residual-attenuation mechanism is not specific to PCA. It is a property of any
estimator built from a GP's own in-sample residual: `μ̂(xᵢ)` is a linear smoother
`Hy`, so `yᵢ − μ̂(xᵢ)` is short by a factor related to `H_ii`, that point's own
hat-matrix leverage. `single/fit.jl`'s two heteroscedastic-noise algorithms both build
their noise pseudo-targets from exactly this residual — `AbstractMLHGP`'s `g² =
½[(y−μ̂)² + σ²_f + ϵ²]` and `AbstractImprovedMLHGP`'s `z = |y−μ̂|ᵛ` — so, in principle,
both need the same correction as the multi-output path.

**What the original papers say.** Neither addresses this. Kersting, Plagemann, Pfaff &
Burgard (2007), *Most Likely Heteroscedastic Gaussian Process Regression*, ICML,
pp. 393–400, derive `g²` (their Eq. 19) from an unrelated Monte-Carlo variance-matching
argument (§4, p.396) — treating a real observation and a fictitious draw from the current
predictive distribution as two independent samples of the same target, then taking the
expectation of their squared difference in closed form. The paper never discusses bias,
consistency, leverage, or hat matrices. Zhang & Ni (2020), *Improved Most Likely
Heteroscedastic Gaussian Process Regression via Bayesian Residual Moment Estimator*, IEEE
Trans. Signal Processing 68:3450–3460, call MLHGP "provably biased," but their bias
argument (Eqs. 20–23) is that MLHGP's correction term mixes a *global* fitted noise level
with a *spatially varying local* truth — an unrelated critique. Their own unbiasedness
proof (Eq. 29) assumes the residual already has the correct variance to convert; it
never engages with how `μ̂` was computed. Their one hedge — training data "enough" and
the signal GP "well defined" so that the fitting error can be neglected — is an unstated,
unverified `H_ii → 0` large-`N` assumption.

**The math.** At a training point, `σ²_f(xᵢ) = ϵ²·H_ii` exactly (from `H(K+ϵ²I) = K` ⟹
`HK = K − ϵ²H`, substituted into the posterior-variance formula). Under `y = f_true + e`,
`e ~ N(0,σ²I)`, and `H f_true ≈ f_true`: `E[Rᵢ²] = σ²[(1−H_ii)² + Σ_{j≠i}H_ij²]` — the
raw squared residual is attenuated by both the diagonal leverage term and a cross-leakage
term from correlated neighbors. MLHGP's `σ²_f + ϵ²` term happens to reduce the diagonal
part of this bias (to leading order, roughly `4×` smaller than the uncorrected residual's
bias), purely as an artifact of `σ²_f(xᵢ)`'s algebraic form — not because Kersting et al.
designed it to. It does not touch the cross-leakage term, and `AbstractImprovedMLHGP` has
no analogous term at all.

**What's implemented, and why they differ.** Both algorithms now have the option to
LOO-correct the residual before it's used
(`_hat_diag`/`_loo_correct_residual`, same as §1.5), but the two were validated
differently and ship differently:

- `AbstractMLHGP`: correction applied **unconditionally** (no new keyword). Empirically
  consistent and substantial across both regimes tested — 100–200 draws each,
  `N∈{30,60}`, `SEKernel()`:
  - Constant true noise (`σ_true=0.5`, `N=30`): mean recovered noise bias `−17.2%` (raw)
    → `−2.3%` (corrected); MAE `0.091` → `0.053`.
  - Linear true noise (`σ(x)=0.2+0.6x`, `N=60`): RMSE against `σ(x)` `0.120` → `0.100`;
    mean signed bias `−0.090` → `−0.054`.

  Validating this surfaced an unrelated pre-existing bug in `fit(::Type{AbstractMLHGP})`'s
  EM loop, now fixed: Step 5 assigned the raw noise **variance** `g̃²` directly to `θ.ϵ`,
  a field documented (`single/types.jl`) and used elsewhere (`build_het_post`'s
  `θ.ϵ.^2`) as the noise **std**. From the second EM iteration onward, every fit was
  therefore built against `g̃²²`, not `g̃²` — a bug present since `AbstractMLHGP` was
  first implemented, independent of the LOO correction, and not caught by existing tests
  (which check type/shape, not the fitted noise level's accuracy). Both numbers above are
  for the corrected code; the same configuration without this units fix (LOO correction
  present or not) produces noise estimates biased 30–80% low, occasionally collapsing
  toward zero on some draws. This also affects `ResidualPCAMLHGP`/`DualPCAMLHGP`, whose
  per-PC noise fitting (`multi/fit.jl`) calls `fit(AbstractMLHGP, ...)` internally.
- `AbstractImprovedMLHGP`: correction gated behind `loo_correct=false` (default off) /
  `ImprovedMLHGP(; loo_correct=false)`. Same two regimes, `v∈{1,2}`:
  - Constant true noise: bias roughly halves in magnitude and flips sign (e.g. `v=1`:
    `−9.3%` → `+7.6%`; `v=2`: `−10.9%` → `+5.5%`), MAE flat-to-improved.
  - Linear true noise (`v=1`, `N=60`, `100` draws): RMSE against `σ(x)` got **worse**,
    `0.097` → `0.105`, despite the bias improving sharply in the highest-noise region
    (`x=0.95`: bias `−0.103` → `−0.022`) — it overcorrects the lowest-noise region
    instead (`x=0.05`: bias `+0.092` → `+0.123`).

  Why MLHGP and ImprovedMLHGP diverge here isn't fully understood. One plausible factor:
  MLHGP iterates (its EM loop re-estimates `H` from a `gp_1` that is itself updated each
  round, so a single iteration's over/under-correction isn't necessarily the fixed
  point), while ImprovedMLHGP is single-pass. That's a hypothesis, not a demonstrated
  cause — see the future-work list below.

**What a complete fix needs (future work, not yet implemented).** The correction applied
here only removes the diagonal leverage term. Two gaps remain, both flagged by the
analysis above, neither validated yet:

1. **The cross-leakage term** `Σ_{j≠i}H_ij²` — ignored entirely by a diagonal-only
   `1/(1−H_ii)` correction. For a smooth kernel with many correlated neighbors this term
   was roughly half the size of the diagonal term in testing, and is the likely reason
   the "exact" LOO-residual identity (`Rᵢ/(1−H_ii)`, verified to `1e-15` against literal
   leave-one-out refitting) still *overshoots* rather than landing at zero bias: the
   exact LOO residual conflates the true noise with the **excluded-point predictive
   variance** (`Var_{-i}(xᵢ) = 1/[Ky⁻¹]ᵢᵢ`, Rasmussen & Williams Eq. 5.13) — a real
   quantity that a leave-one-out prediction error legitimately includes, but that a pure
   noise-variance estimate should not. A theoretically complete fix likely needs to
   subtract this term explicitly, not just apply `1/(1−H_ii)` (or `1/(1−H_ii)²` for a
   squared quantity) to the residual.
2. **Broader empirical validation before changing `AbstractImprovedMLHGP`'s default.**
   The numbers above come from exactly two ground-truth regimes, one kernel, two sample
   sizes. Before flipping `loo_correct`'s default (or revisiting `AbstractMLHGP`'s
   now-unconditional correction), test across: multiple kernels (Matérn as well as SE);
   a range of `N` and input dimension `P`; noise functions with sharper/non-monotonic
   spatial variation than the linear ramp used here; sensitivity to design correlation
   (clustered vs. space-filling `X`); and, for `AbstractMLHGP` specifically, whether
   re-deriving `H` from the current (possibly heteroscedastic, mid-EM-loop) `gp_1` at
   every iteration is stable, or whether it should instead be computed once from the
   initial homoscedastic fit. Compare each candidate against literal leave-one-out
   refitting (as done for the identity check above), not just against the biased
   baseline, since "less biased than doing nothing" is not the same claim as "correct."

New regression tests exercising the current (unconditional-MLHGP / opt-in-ImprovedMLHGP)
behavior are in `test/subpkg/test_heteroscedastic_gps.jl`.
