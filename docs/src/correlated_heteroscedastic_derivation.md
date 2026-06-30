# Correlated Heteroscedastic Noise for Multi-Output GPs

<!-- Reviewed by two independent adversarial referees (Method A/PCA; Method B). All
fatal/major findings folded in; see §6 for the status log. -->

Mathematical derivation and soundness analysis for the multi-output heteroscedastic
Gaussian-process noise models in `HeteroscedasticGPs`. Written to be read adversarially:
every claim states its assumptions and the exact regime in which it is exact vs.
approximate. **This revision incorporates two hostile-referee reviews; corrected/added
material is marked where it overturns an earlier claim.**

## 0. Notation

- Inputs `x ∈ ℝ^P`, outputs `y(x) ∈ ℝ^D`, training set `{(xₙ, yₙ)}ₙ₌₁ᴺ`.
- Per-output standardization `S = diag(σ₁,…,σ_D)`, mean `μ ∈ ℝ^D`;
  standardized output `ỹ = S⁻¹(y − μ)`. Noise models are defined in **standardized space**
  and mapped back by `Cov(y|x) = S · Cov(ỹ|x) · S`, `E[y|x] = μ + S·E[ỹ|x]`.
- Observation model: `ỹ(x) = g̃(x) + e(x)`, smooth signal `g̃`, zero-mean noise
  `e(x) ~ 𝒩(0, Σ̃(x))`. The object of interest is the **input-dependent noise covariance
  field** `Σ̃ : ℝ^P → 𝕊₊₊ᴰ` (symmetric positive-definite).
- A model is *correctly specified for the noise* if its hypothesis class for `Σ̃(·)`
  contains the truth.

The univariate building block is the Improved MLHGP (`MISOImprovedMLHGP`, Zhang & Ni
2020, refining Kersting et al. 2007): fit a trend GP, regress the `v`-th absolute residual
moment `z = |r|ᵛ` with a second GP, recover the **aleatoric** noise variance
`ϵ²(x) = (max(0, μ_z(x))·s_v)^{2/v}`, `s_v = √π /(2^{v/2} Γ((v+1)/2))`
(`improved_mlhgp.jl:76-80, 117-132`). **Note (referee A, Issue 5c):** the ImprovedMLHGP
noise target is the *raw* `z = |r|ᵛ` with **no** trend-posterior-variance term; the
`σ²_f` correction `g² = (|y−μ|² + σ²_f + ϵ²)/2` exists only in the original `MLHGP`
(`mlhgp.jl:128-132`), **not** on the ImprovedMLHGP path. Consequences are analyzed in §2.5.

## 1. The current PCA method, formalized

`_fit_pca_mimo` (`fit.jl:80-130`) and `_pca_var`/`_pca_rand` (`pca.jl:178-195`):

1. Fix orthonormal `W ∈ ℝ^{D×R}` (`R ≤ D`) = leading eigenvectors of the **empirical
   marginal covariance** of standardized data, `Ĉov(ỹ) = Ĉov(g̃) + 𝔼ₓ[Σ̃(x)]` (signal+noise).
2. Scores `c = Wᵀ ỹ`. Assume components `c_r(x) = h_r(x) + η_r(x)` **mutually independent**,
   each with its own heteroscedastic noise `η_r(x) ~ 𝒩(0, v_r(x))`.
3. Reconstruct. Implied standardized-space noise covariance:

   > **Σ̃_PCA(x) = W diag(v(x)) Wᵀ + diag(λ_res)**,  `λ_res` constant (input-independent).

   `_pca_var` returns only `diag(W diag(v(x)) Wᵀ) + λ_res`; `_pca_rand` realizes the full
   rank-`R` term `W diag(v(x)) Wᵀ` plus an isotropic-per-output floor `diag(λ_res)`.
   **(referee A, 1d)** `λ_res` (`fit.jl:104`) is an isotropic-per-output vector added to all
   outputs, *not* literally the diagonal of the discarded PC block; it equals the per-output
   marginal residual variance `λ_res[d] = Σ_{r>R} W[d,r]² λ_r`.

### 1.1 Representability vs. what the method actually fits

**Proposition 1 (representability ⇔ commutation).** With `R = D`, the class
`{W diag(v(·)) Wᵀ : v(·) > 0}` for **some** fixed orthogonal `W` contains the field
`Σ̃(·)` **iff** the family `{Σ̃(x) : x}` pairwise commutes,
`Σ̃(x)Σ̃(x′) = Σ̃(x′)Σ̃(x) ∀x,x′`.

*Proof.* (⇐) A pairwise-commuting family of symmetric matrices is *simultaneously*
orthogonally diagonalizable: there exists a single orthogonal `U` such that `Uᵀ Σ̃(x) U`
is diagonal for **every** `x` (standard; holds even with repeated eigenvalues, where the
common eigenbasis is chosen jointly, not per-`x`). Set `W = U`, `v(x) = diag(Uᵀ Σ̃(x) U)`.
(⇒) If `Σ̃(x) = W diag(v(x)) Wᵀ` with fixed `W`, every `Σ̃(x)` is diagonalized by the same
`U = W`, so they share a common invariant eigenframe and hence commute. ∎

**Corollary (referee A, 1c — necessary ≠ sufficient for the *implemented* method).**
Proposition 1 concerns existence of *some* `W`. `_fit_pca_mimo` does **not** search over `W`;
it fixes `W` to the top eigenvectors of the **marginal** covariance
`Ĉov(g̃) + 𝔼ₓ[Σ̃(x)]`. Therefore the implemented PCA method is exact only under the
**strictly stronger** condition: the field commutes **and** the marginal-covariance
eigenbasis equals the common noise eigenbasis `U`. Commutation alone is *not sufficient*:
if the signal covariance `Ĉov(g̃)` is large along a basis ≠ `U`, the chosen `W` ≠ `U` and the
method is misspecified despite perfect commutation. Sufficient special cases: white signal
(`Ĉov(g̃) ∝ I`) or signal sharing `U`.

Truncation `R < D` adds further error: the discarded directions carry input-dependent and
cross-output noise replaced by the constant isotropic floor `λ_res`.

### 1.2 The diagonalization fallacy, quantified

Projecting the noise: `Wᵀ e(x) ~ 𝒩(0, Wᵀ Σ̃(x) W)`. The method keeps `diag(WᵀΣ̃(x)W)` and
discards the off-diagonal `offdiag(WᵀΣ̃(x)W)`, generically nonzero and **x-dependent**. For
the **`_pca_rand` realizer at `R=D` with `W` equal to the noise eigenbasis**, the implied
error is

> `Σ̃_PCA(x) − Σ̃(x) = −W · offdiag(Wᵀ Σ̃(x) W) · Wᵀ`.

**(referee A, 2′)** When `W` is the marginal (not noise) eigenbasis there is an additional
term from `W ≠ U`; and `_pca_var` (diagonal-only) drops the cross terms entirely. The
formula above is the clean `R=D`, `W=U` case.

### 1.3 Canonical counterexample (rotating noise) — *verified*

`D = 2`, `Σ̃(x) = R(θ(x)) diag(a², b²) R(θ(x))ᵀ`, `θ(x) = (π/2)x`, `a ≠ b`. For `x ≠ x′`,
`Σ̃(x)` and `Σ̃(x′)` are rotations of a fixed anisotropic diagonal by different angles and
**do not commute** (verified: `‖[Σ̃(0.5),Σ̃(1.2)]‖ = 2.787 ≠ 0`; isotropic `a=b` gives `0`).
By Proposition 1 no fixed `W` represents the field. For PCA's fixed angle `θ_W`,

> `offdiag(WᵀΣ̃(x)W) = ½(a²−b²) sin(2(θ(x) − θ_W))`  (verified numerically, `a²=3,b²=1`),

nonzero for generic `x`. This is Test A.

### 1.4 Relation to OILMM

OILMM (Bruinsma et al. 2020) decouples a multi-output GP into independent latent GPs
*exactly*, but its proof requires the observation noise to commute with the projection
(isotropic/`σ²I`-type in the orthogonal complement). Heteroscedastic noise violates exactly
this commutation condition (Proposition 1), so OILMM is homoscedastic-only and cannot be
repaired by per-latent heteroscedastic noise.

## 2. Method A — Modified-Cholesky covariance regression (`Cholesky*GP`)

**References.** Pourahmadi (1999), *Biometrika* 86(3) (modified Cholesky / `LDLᵀ`);
Muschinski, Mayr, Simon, Umlauf, Zeileis (2022), "Cholesky-based multivariate Gaussian
regression", *Econometrics and Statistics* (GP/covariate realization).

### 2.1 Model

Fix an output ordering. For each `x`, the unique `LDLᵀ` factorization of the precision is
`Σ̃(x)⁻¹ = T(x)ᵀ D(x)⁻¹ T(x)`, `T(x)` **unit lower-triangular**, `D(x)=diag(d₁,…,d_D)`,
`d_d(x)>0`. With `φ_{dj}(x) = −T(x)_{dj}` this is the autoregression

> `ẽ_d(x) = Σ_{j<d} φ_{dj}(x) ẽ_j(x) + ν_d(x)`,  `ν_d(x) ~ 𝒩(0, d_d(x))`, independent across `d`,

and `Σ̃(x) = T(x)⁻¹ D(x) T(x)⁻ᵀ`.

**Proposition 2 (pointwise bijection + PD).** (i) For fixed `x`, the map
`(T(x),D(x)) ↦ T(x)⁻¹D(x)T(x)⁻ᵀ` from {unit lower-triangular}×{positive diagonal} to
`𝕊₊₊ᴰ` is a bijection; uniqueness is the uniqueness of the `LDLᵀ` factorization of the SPD
precision among unit-lower-triangular factors (Pourahmadi 1999). (ii) For *any* parameter
values (`φ_{dj}∈ℝ`, `log d_d∈ℝ`), `T(x)⁻¹D(x)T(x)⁻ᵀ ≻ 0`. ∎

**(referee A, 3b — finite precision):** (ii) is exact-arithmetic definiteness. Reconstruction
is a triangular solve, not an eigen-op; in floating point, restore symmetry
(`(M+Mᵀ)/2`) and keep a conditioning guard. No eigenvalue *flooring* is needed, but
symmetrization is.

**(referee A, 3c — function-class caveat):** The bijection is **pointwise**. A field `Σ̃(·)`
lies in the model iff its induced coordinate maps `x↦φ_{dj}(x)`, `x↦log d_d(x)` lie in the
chosen regression class (GP / additive basis). Since the entry maps are analytic, a smooth
PD field induces smooth coordinate maps; but the honest statement is **"all PD fields whose
Cholesky-coordinate maps lie in the regression class,"** not "all PD fields."

### 2.2 Expressiveness vs. PCA — *corrected (referee A, Issue 4c, was FATAL)*

Two sub-models, by whether the coefficients vary with `x`:

- **v1 (fixed `T`, varying `D(x)`).** Fast special case. **Incomparable to PCA — neither
  class contains the other** (this overturns the earlier "strictly more expressive" claim,
  which was *false*):
  - fixed `T` reaches *non-commuting* fields PCA cannot (verified:
    `‖[T⁻¹D₁T⁻ᵀ, T⁻¹D₂T⁻ᵀ]‖ = 4.95 ≠ 0` for `T=[1,0;−0.7,1]`);
  - but PCA reaches diagonal fields fixed-`T` cannot: e.g. `Σ̃*=diag(4,1)` needs
    `D = TΣ̃*Tᵀ = [4,−2.8;−2.8,2.96]`, **non-diagonal** → not in the fixed-`T` class; while
    `T⁻¹diag(2,1)T⁻ᵀ=[2,1.4;1.4,1.98]` is not in the `W=I` PCA class.
  - In `D=2` both are 2-parameter families, so neither nests the other. v1 is exact **iff**
    the true conditional coefficients `φ_{dj}(x)` are input-independent.
- **Full version (varying `T(x)` and `D(x)`).** Hypothesis class = all PD fields with
  in-class coordinate maps (§2.1 caveat). This **does strictly contain PCA's commuting
  class** and reaches non-commuting fields (e.g. rotating noise §1.3). **This is the version
  required to claim correctness over PCA in general**; v1 is only a fast approximation.

### 2.3 Estimation (IMLHGP-style; no variational/MCMC)

The conceptual model is the autoregression above. The **implemented** full-version
estimator (`cholesky.jl`, `fit(CholeskyHetGP, …)`) is a fast two-stage plug-in that avoids
fitting varying-coefficient regressions directly; it factors the *covariance*
`Σ̃(x) = L(x) D(x) L(x)ᵀ` (`L` unit lower-triangular, `D` diagonal > 0 — the covariance
`LDLᵀ`, equivalent in generality to the precision-based modified Cholesky of §2.1, with
reconstruction a single triangular product, no inverse):

1. **Mean.** Per-output trend GPs (standardized space) → residuals `rₙ ∈ ℝ^D`, `rₙ ≈ ẽ(xₙ)`.
2. **Local covariance.** Kernel-smoothed local sample covariance of the residuals at each
   training point, `Σ̂(xₙ) = Σ_m w_{nm} r_m r_mᵀ / Σ_m w_{nm}`, Gaussian weights
   `w_{nm} = exp(−‖xₙ−x_m‖²/2h²)`, **leave-one-out** (`w_{nn}=0`, removes the rank-1
   self-bias), bandwidth `h` by median heuristic. Subtract the trend posterior variance
   from the diagonal (epistemic-leakage correction, §2.5). This is a consistent
   nonparametric covariance-field estimator; `Σ̂(xₙ) ≻ 0` by jitter.
3. **Per-point Cholesky targets.** `Σ̂(xₙ) = L_n D_n L_nᵀ` → targets `L_n[i,j]` (`i>j`),
   `log D_n[i,i]`.
4. **Regress the entries.** One `HomoscedasticGP` per entry (`D(D−1)/2` lower + `D`
   log-diagonal), giving smooth `L(·), D(·)`.
5. **Predict.** Assemble `L(x*), D(x*)` from the entry GPs → `Σ̃(x*) = L D Lᵀ`; symmetrize;
   un-permute the output ordering; de-standardize.

(The pure autoregression variant — regress `r_d` on `r_{<d}`, innovation variance via
`fit(ImprovedMLHGP, …)` — is the alternative realization; the local-covariance plug-in is
implemented because it reuses standard GP regression on observed targets and needs no
custom varying-coefficient kernel.)

### 2.4 Complexity & order dependence

`D` univariate trend + innovation fits, GP solves `O(N³)` (shared across stages), parallel
over `d`; no sampling. Speed class = IMLHGP.

**Order dependence (caveat).** The factorization depends on output ordering. Pointwise every
ordering represents `Σ̃(x)` exactly, but the *estimated* field differs under finite
smoothness. Mitigations: domain-informed ordering; report sensitivity (Test D);
ARMA-Cholesky/nested variants; or prefer Method B for order-independence.

### 2.5 Estimation bias — *added (referee A, Issues 5a, 5c)*

Bias sources of the implemented local-covariance plug-in, and the mitigations applied:

1. **Trend-uncertainty leakage (referee A, 5c) — corrected in code.** The training residual
   has `𝔼[r_d r_d] = Σ̃_dd(x) + Var(μ̂_d(x))`, the second term being the trend GP's epistemic
   posterior variance `σ²_{f,d}(x)`. Left uncorrected it inflates the diagonal of `Σ̂`.
   `fit(CholeskyHetGP, …)` **subtracts** `var(trend_d.ρ(x))` from the local-covariance
   diagonal (floored to stay PD). (Note: ImprovedMLHGP itself omits this correction, §0; we
   add it here rather than relying on the IMLHGP path.)
2. **Self-contribution bias — corrected in code.** A point's own `r_n r_nᵀ` is rank-1 and
   biases the local covariance toward it; the **leave-one-out** weights (`w_{nn}=0`) remove
   it (the cross-output, off-diagonal analogue of the OLS dof correction).
3. **Bandwidth bias (residual, documented).** The kernel smoother trades variance for bias:
   small `h` undersmooths (noisy entries), large `h` oversmooths (washes out fast `Σ̃(x)`
   variation). The median heuristic is a reasonable default; `bandwidth=` allows CV. This is
   the one bias not eliminated and is the analogue of choosing the IMLHGP noise-GP
   lengthscale.

Net: consistency holds **conditionally** — consistent trend, bandwidth → 0 at the proper
rate with `N → ∞`, trend-variance-corrected diagonal, and a fixed ordering. Stated
unconditionally it is false.

## 3. Method B — Precision-mixture HeGP (`PrecisionMixtureGP`, Lee & Liu 2023)

**References.** Lee & Liu (2023), arXiv:2308.15370; univariate base Lee & Lawrence (2019),
arXiv:1912.08843. We target the **Gaussian-regression** specialization. Name tentative.

> **Correction (referee B, Issue 2):** this is **not** "exact closed-form EM." The E-step is
> exact for the Gaussian case, but the M-step is a **Minorize–Maximize (Jensen) surrogate**.
> It is therefore *not* IMLHGP-speed and is the lower-priority method.

### 3.1 Model

`ỹ(x) | g̃(x) ~ 𝒩(g̃(x), Λ(x))`, `g̃ ~ GP`, precision mixture

> `Λ(x) = ( Σ_{m=1}^{M} ω_m(x) λ_m⁻¹ )⁻¹`, `ω_m(x) = 𝒦_{h_m}(x,x̄_m)/Σ_c 𝒦_{h_c}(x,x̄_c) ≥ 0`,
> `Σ_m ω_m(x)=1`,

`{λ_m}` PD base matrices (inverse-Wishart priors). **PSD:** `Σ_m ω_m λ_m⁻¹` is a convex
combination of PD matrices ⇒ PD ⇒ `Λ(x)` PD. *(Edge, referee B 3:* floor the denominator
`Σ_c 𝒦` to avoid `0/0` for `x*` far from all `x̄_m`.) Order-independent over outputs.

### 3.2 Inference — exact E-step, MM M-step

**Lemma (load-bearing, referee B 1).** `Λ(x)` is a deterministic function of `x` and
`{λ_m,x̄_m,h_m}`, conditionally independent of `g̃`. Hence the layered model collapses to
`ỹ|g̃ ~ 𝒩(g̃, Λ(x))` and the **E-step posterior `q(g̃_X)=𝒩(η,Ψ)` is the exact GP conditional**
(Gaussian prior × Gaussian likelihood with known x-dependent noise). "Exact" is scoped to
the `g̃`/`λ`-block; bandwidths/induced points are outer gradient/CV steps.

**M-step is MM, not exact (referee B 2 — the crux).** Expected complete-data objective
(`r_n=ỹ_n−g̃_n`, `P_n=Σ_m ω_{nm}λ_m⁻¹`, `𝔸_n=𝔼_q[r_nr_nᵀ]`):

> `Q(L) = Σ_n [ ½ log|Σ_m ω_{nm} λ_m⁻¹| − ½ Σ_m ω_{nm} tr(λ_m⁻¹ 𝔸_n) ] + log IW(L)`.

The **trace** term is linear in each `λ_m⁻¹` and decouples; the **log-det of a sum**
`log|Σ_m ω_{nm}λ_m⁻¹|` couples all `λ_m`. Its `λ_m⁻¹`-gradient is `½ω_{nm}Λ(x_n)`, so the
exact stationarity is the **coupled fixed point**

> `λ_m = [Σ_n ω_{nm}𝔸_n + IW] / [Σ_n ω_{nm}Λ(x_n) + IW dof]`  (Λ(x_n) depends on all λ),

with **no per-`m` closed form**. The closed-form "weighted average"
`λ_m ← Σ_n ω_{nm}𝔸_n / Σ_n ω_{nm}` arises only after the **Jensen minorization**
`log|Σ_m ω_{nm}λ_m⁻¹| ≥ Σ_m ω_{nm} log|λ_m⁻¹|` (log-det concave, `Σω=1`), which decouples
the determinant per-`m`. So the algorithm is **MM/generalized-EM**: E exact, M maximizes a
Jensen minorizer (ascent on `Q` guaranteed; tight iff all `λ_m` equal, i.e. the gap grows
exactly in the strongly input-dependent regime the method targets). Either label it MM, or
run the coupled fixed point by inner iterations to recover true EM (no longer one-shot).

**Identifiability (referee B 3).** Non-injective: label-switching over `m` (`M!` modes —
anchor by fixing/ordering `x̄_m`); weak identifiability of `h_m`, `x̄_m` (ridges:
`h_m→∞` global, `h_m→0` spike); `M·D(D+1)/2` noise parameters can exceed available residual
moments, so the IW prior is **mandatory** for well-posedness, not optional regularization.

### 3.3 Prediction & complexity — *corrected (referee B 5)*

`g̃(x*)` via the GP conditional; `ỹ(x*) ~ 𝒩(g̃-mean, ν̄(x*)+Λ̂(x*))`. **Dominant cost is the
E-step, redone every iteration:** a multi-output GP solve with a non-block-diagonal `Λ(x)`
is `O(N³D³)` in general (`O(N³R³)` under an imposed rank-`R` latent structure), not the
`O(N³)` claimed earlier. MM M-step: `O(M(ND²+D³))` (surrogate only; the exact fixed point
adds `O(ND³)` per inner sweep). Iteration count is empirical — **no "few iterations"
guarantee**. No sampling (the one genuine win over the paper's full VEM).

## 4. Mean/noise separation and consistency

Both methods estimate `Σ̃(·)` from residuals of a fitted mean. Consistency is **conditional**
(see §2.5): a consistent trend gives residual second moments consistent for `Σ̃` *plus* the
trend-uncertainty term, which IMLHGP does **not** subtract on Method A's path (§0, §2.5).
The mean is kept simple (per-output); a coupled multi-output mean is an orthogonal optional
improvement and does not affect noise-model soundness given a consistent mean.

## 5. Summary table — *corrected*

| Property | PCA-hetero (current) | Method A v1 | Method A full | Method B (PrecMix) |
|---|---|---|---|---|
| Class for `Σ̃(·)` | commuting fields, *and* W=noise basis (Cor. 1c) | **incomparable** to PCA | all PD fields w/ in-class maps | smooth interp. of `M` PD mats |
| PSD | rank-`R`+diag floor | exact (symmetrize) | exact (symmetrize) | exact |
| Input-dep. cross-output noise | ✗ | ✓ (non-commuting only) | ✓ | ✓ |
| Order-independent | ✓ | ✗ (§2.4) | ✗ | ✓ (output-perm) |
| Inference | closed-form | closed-form (IMLHGP) | closed-form (IMLHGP) | exact E / **MM M (Jensen)** |
| Cost class | IMLHGP | IMLHGP | IMLHGP | EM, E-step `O(N³D³)`/iter |
| Bias caveats | misspec. | incomparable | §2.5: bandwidth (1,2 corrected in code) | Jensen gap; identifiability |
| Published basis | — | Pourahmadi 99; Muschinski 22 | same | Lee & Liu 23 |

## 6. Status of open points (post-review)

1. Prop. 1 — tightened for degenerate eigenvalues; split representability (iff commute) from
   the implemented method's exactness (Cor. 1c: needs marginal eigenbasis = noise basis).
2. v1 expressiveness — **corrected**: incomparable to PCA, not strictly greater; only the
   full version strictly contains PCA's commuting class.
3. Estimation bias — added §2.5: misspecification, OLS dof `N−(d−1)`, trend-variance leakage
   (IMLHGP omits the `σ²_f` correction). Implementation must apply dof + trend-variance
   corrections.
4. Method B — **corrected**: exact E, MM (Jensen) M-step, not exact/fast EM; identifiability
   and `O(N³D³)/iter` cost documented. De-prioritized relative to Method A.
5. Numerical: symmetrize Cholesky reconstruction; floor mixture denominator.
