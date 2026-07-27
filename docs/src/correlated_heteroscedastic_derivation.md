# Correlated Heteroscedastic Noise for Multi-Output GPs

<!-- Two independent adversarial referees reviewed this document (Method A/PCA; Method B).
We folded in all fatal and major findings; see §6 for the status log. -->

This document derives and analyzes the soundness of the multi-output heteroscedastic
Gaussian-process noise models in `HeteroscedasticGPs`. Read it adversarially: every claim
states its assumptions and the exact regime where it is exact versus approximate. **This
revision incorporates two hostile-referee reviews. We mark corrected or added material
where it overturns an earlier claim.**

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

The univariate building block is the Improved MLHGP (`MISOImprovedMLHGP`, Zhang & Ni 2020,
refining Kersting et al. 2007). This method has three steps: fit a trend GP; regress the
`v`-th absolute residual moment `z = |r|ᵛ` with a second GP; and recover the **aleatoric**
noise variance `ϵ²(x) = (max(0, μ_z(x))·s_v)^{2/v}`, where `s_v = √π /(2^{v/2} Γ((v+1)/2))`
(`improved_mlhgp.jl:76-80, 117-132`).

**Note (referee A, Issue 5c):** the ImprovedMLHGP noise target is the *raw* `z = |r|ᵛ`,
with **no** trend-posterior-variance term. The `σ²_f` correction
`g² = (|y−μ|² + σ²_f + ϵ²)/2` exists only in the original `MLHGP` (`mlhgp.jl:128-132`),
**not** on the ImprovedMLHGP path. §2.5 analyzes the consequences.

## 1. The current PCA method, formalized

`_fit_pca_mimo` (`fit.jl:80-130`) and `_pca_var`/`_pca_rand` (`pca.jl:178-195`) work as
follows:

1. Fix orthonormal `W ∈ ℝ^{D×R}` (`R ≤ D`). `W` holds the leading eigenvectors of the
   **empirical marginal covariance** of standardized data,
   `Ĉov(ỹ) = Ĉov(g̃) + 𝔼ₓ[Σ̃(x)]` (signal plus noise).
2. Compute scores `c = Wᵀ ỹ`. Assume the components `c_r(x) = h_r(x) + η_r(x)` are
   **mutually independent**. Each has its own heteroscedastic noise, `η_r(x) ~ 𝒩(0, v_r(x))`.
3. Reconstruct. The implied standardized-space noise covariance is:

   > **Σ̃_PCA(x) = W diag(v(x)) Wᵀ + diag(λ_res)**, where `λ_res` is constant
   > (input-independent).

   `_pca_var` returns only `diag(W diag(v(x)) Wᵀ) + λ_res`. `_pca_rand` realizes the full
   rank-`R` term `W diag(v(x)) Wᵀ`, plus an isotropic-per-output floor `diag(λ_res)`.
   **(referee A, 1d)** `λ_res` (`fit.jl:104`) is an isotropic-per-output vector added to
   all outputs. It is *not* literally the diagonal of the discarded PC block. It equals the
   per-output marginal residual variance, `λ_res[d] = Σ_{r>R} W[d,r]² λ_r`.

### 1.1 Representability vs. what the method actually fits

**Proposition 1 (representability ⇔ commutation).** Set `R = D`. Consider the class
`{W diag(v(·)) Wᵀ : v(·) > 0}` for **some** fixed orthogonal `W`. This class contains the
field `Σ̃(·)` **iff** the family `{Σ̃(x) : x}` pairwise commutes:
`Σ̃(x)Σ̃(x′) = Σ̃(x′)Σ̃(x) ∀x,x′`.

*Proof.* (⇐) A pairwise-commuting family of symmetric matrices is *simultaneously*
orthogonally diagonalizable. A single orthogonal `U` exists such that `Uᵀ Σ̃(x) U` is
diagonal for **every** `x` (standard result; holds even with repeated eigenvalues, where we
choose the common eigenbasis jointly, not per-`x`). Set `W = U` and `v(x) = diag(Uᵀ Σ̃(x) U)`.
(⇒) If `Σ̃(x) = W diag(v(x)) Wᵀ` with fixed `W`, the same `U = W` diagonalizes every
`Σ̃(x)`. So they share a common invariant eigenframe, and hence commute. ∎

**Corollary (referee A, 1c — necessary ≠ sufficient for the *implemented* method).**
Proposition 1 concerns the existence of *some* `W`. `_fit_pca_mimo` does **not** search
over `W`. It fixes `W` to the top eigenvectors of the **marginal** covariance,
`Ĉov(g̃) + 𝔼ₓ[Σ̃(x)]`. So the implemented PCA method is exact only under a **strictly
stronger** condition: the field must commute, **and** the marginal-covariance eigenbasis
must equal the common noise eigenbasis `U`.

Commutation alone is *not sufficient*. If the signal covariance `Ĉov(g̃)` is large along a
basis other than `U`, the chosen `W` differs from `U`, and the method is misspecified
despite perfect commutation. Two special cases are sufficient: a white signal
(`Ĉov(g̃) ∝ I`), or a signal that shares `U`.

Truncation `R < D` adds further error. The discarded directions carry input-dependent,
cross-output noise. The method replaces this noise with the constant isotropic floor
`λ_res`.

### 1.2 The diagonalization fallacy, quantified

Project the noise: `Wᵀ e(x) ~ 𝒩(0, Wᵀ Σ̃(x) W)`. The method keeps `diag(WᵀΣ̃(x)W)` and
discards the off-diagonal term `offdiag(WᵀΣ̃(x)W)`. This term is generically nonzero and
**x-dependent**.

For the **`_pca_rand` realizer at `R=D`, with `W` equal to the noise eigenbasis**, the
implied error is:

> `Σ̃_PCA(x) − Σ̃(x) = −W · offdiag(Wᵀ Σ̃(x) W) · Wᵀ`.

**(referee A, 2′)** When `W` is the marginal (not the noise) eigenbasis, an additional term
appears from `W ≠ U`. Also, `_pca_var` (diagonal-only) drops the cross terms entirely. The
formula above covers only the clean `R=D`, `W=U` case.

### 1.3 Canonical counterexample (rotating noise) — *verified*

Let `D = 2` and `Σ̃(x) = R(θ(x)) diag(a², b²) R(θ(x))ᵀ`, with `θ(x) = (π/2)x` and `a ≠ b`.
For `x ≠ x′`, `Σ̃(x)` and `Σ̃(x′)` are rotations of a fixed anisotropic diagonal by
different angles. They **do not commute** (verified: `‖[Σ̃(0.5),Σ̃(1.2)]‖ = 2.787 ≠ 0`; the
isotropic case `a=b` gives `0`). By Proposition 1, no fixed `W` represents this field.

For PCA's fixed angle `θ_W`:

> `offdiag(WᵀΣ̃(x)W) = ½(a²−b²) sin(2(θ(x) − θ_W))`  (verified numerically, `a²=3,b²=1`),

This term is nonzero for generic `x`. This is Test A.

### 1.4 Relation to OILMM

OILMM (Bruinsma et al. 2020) decouples a multi-output GP into independent latent GPs
*exactly*. But its proof requires the observation noise to commute with the projection
(isotropic, `σ²I`-type, in the orthogonal complement). Heteroscedastic noise violates
exactly this commutation condition (Proposition 1). So OILMM works only for homoscedastic
noise, and per-latent heteroscedastic noise cannot repair it.

## 2. Method A — Modified-Cholesky covariance regression (`Cholesky*GP`)

**References.** Pourahmadi (1999), *Biometrika* 86(3) (modified Cholesky / `LDLᵀ`).
Muschinski, Mayr, Simon, Umlauf, Zeileis (2022), "Cholesky-based multivariate Gaussian
regression", *Econometrics and Statistics* (GP/covariate realization).

### 2.1 Model

Fix an output ordering. For each `x`, the precision has a unique `LDLᵀ` factorization:
`Σ̃(x)⁻¹ = T(x)ᵀ D(x)⁻¹ T(x)`, where `T(x)` is **unit lower-triangular** and
`D(x)=diag(d₁,…,d_D)` with `d_d(x)>0`. With `φ_{dj}(x) = −T(x)_{dj}`, this is the
autoregression:

> `ẽ_d(x) = Σ_{j<d} φ_{dj}(x) ẽ_j(x) + ν_d(x)`,  `ν_d(x) ~ 𝒩(0, d_d(x))`, independent
> across `d`,

and `Σ̃(x) = T(x)⁻¹ D(x) T(x)⁻ᵀ`.

**Proposition 2 (pointwise bijection + PD).** (i) For fixed `x`, the map
`(T(x),D(x)) ↦ T(x)⁻¹D(x)T(x)⁻ᵀ`, from {unit lower-triangular}×{positive diagonal} to
`𝕊₊₊ᴰ`, is a bijection. Uniqueness follows from the uniqueness of the `LDLᵀ` factorization
of the SPD precision among unit-lower-triangular factors (Pourahmadi 1999). (ii) For *any*
parameter values (`φ_{dj}∈ℝ`, `log d_d∈ℝ`), `T(x)⁻¹D(x)T(x)⁻ᵀ ≻ 0`. ∎

**(referee A, 3b — finite precision):** Claim (ii) holds only in exact arithmetic.
Reconstruction is a triangular solve, not an eigen-operation. In floating point, restore
symmetry (`(M+Mᵀ)/2`) and keep a conditioning guard. Eigenvalue *flooring* is not needed,
but symmetrization is.

**(referee A, 3c — function-class caveat):** The bijection is **pointwise**. A field
`Σ̃(·)` lies in the model iff its induced coordinate maps, `x↦φ_{dj}(x)` and
`x↦log d_d(x)`, lie in the chosen regression class (GP or additive basis). The entry maps
are analytic, so a smooth PD field induces smooth coordinate maps. But the accurate
statement is **"all PD fields whose Cholesky-coordinate maps lie in the regression
class,"** not "all PD fields."

### 2.2 Expressiveness vs. PCA — *corrected (referee A, Issue 4c, was FATAL)*

There are two sub-models, based on whether the coefficients vary with `x`:

- **v1 (fixed `T`, varying `D(x)`).** This is a fast special case. It is **incomparable to
  PCA — neither class contains the other**. (This overturns the earlier "strictly more
  expressive" claim, which was *false*.)
  - Fixed `T` reaches *non-commuting* fields that PCA cannot reach (verified:
    `‖[T⁻¹D₁T⁻ᵀ, T⁻¹D₂T⁻ᵀ]‖ = 4.95 ≠ 0` for `T=[1,0;−0.7,1]`).
  - But PCA reaches diagonal fields that fixed-`T` cannot reach. For example, `Σ̃*=diag(4,1)`
    needs `D = TΣ̃*Tᵀ = [4,−2.8;−2.8,2.96]`, which is **non-diagonal**, so it is not in the
    fixed-`T` class. Conversely, `T⁻¹diag(2,1)T⁻ᵀ=[2,1.4;1.4,1.98]` is not in the `W=I` PCA
    class.
  - In `D=2`, both are 2-parameter families, so neither nests the other. v1 is exact **iff**
    the true conditional coefficients `φ_{dj}(x)` are input-independent.
- **Full version (varying `T(x)` and `D(x)`).** The hypothesis class is all PD fields with
  in-class coordinate maps (§2.1 caveat). This class **does strictly contain PCA's
  commuting class**, and it reaches non-commuting fields (for example, the rotating noise
  of §1.3). **This is the version required to claim correctness over PCA in general.** v1
  is only a fast approximation.

### 2.3 Estimation (IMLHGP-style; no variational/MCMC)

The conceptual model is the autoregression above. The **implemented** full-version
estimator (`cholesky.jl`, `fit(CholeskyHetGP, …)`) is a fast two-stage plug-in. It avoids
fitting varying-coefficient regressions directly. Instead, it factors the *covariance*
`Σ̃(x) = L(x) D(x) L(x)ᵀ`, where `L` is unit lower-triangular and `D` is diagonal and
positive. This covariance `LDLᵀ` is equivalent in generality to the precision-based
modified Cholesky of §2.1, but reconstruction is a single triangular product with no
inverse:

1. **Mean.** Fit per-output trend GPs (in standardized space) to get residuals `rₙ ∈ ℝ^D`,
   where `rₙ ≈ ẽ(xₙ)`.
2. **Local covariance.** Compute a kernel-smoothed local sample covariance of the residuals
   at each training point: `Σ̂(xₙ) = Σ_m w_{nm} r_m r_mᵀ / Σ_m w_{nm}`, with Gaussian
   weights `w_{nm} = exp(−‖xₙ−x_m‖²/2h²)`. Use **leave-one-out** weights (`w_{nn}=0`) to
   remove the rank-1 self-bias, and set the bandwidth `h` by the median heuristic. Subtract
   the trend posterior variance from the diagonal (the epistemic-leakage correction of
   §2.5). This gives a consistent nonparametric covariance-field estimator; `Σ̂(xₙ) ≻ 0` by
   jitter.
3. **Per-point Cholesky targets.** Factor `Σ̂(xₙ) = L_n D_n L_nᵀ` to get targets `L_n[i,j]`
   (`i>j`) and `log D_n[i,i]`.
4. **Regress the entries.** Fit one `HomoscedasticGP` per entry (`D(D−1)/2` lower entries
   plus `D` log-diagonal entries), giving smooth functions `L(·)` and `D(·)`.
5. **Predict.** Assemble `L(x*)` and `D(x*)` from the entry GPs to get
   `Σ̃(x*) = L D Lᵀ`. Symmetrize, un-permute the output ordering, and de-standardize.

(An alternative realization is the pure autoregression variant: regress `r_d` on `r_{<d}`,
and get the innovation variance via `fit(ImprovedMLHGP, …)`. We implement the
local-covariance plug-in instead, because it reuses standard GP regression on observed
targets and needs no custom varying-coefficient kernel.)

### 2.4 Complexity & order dependence

The method fits `D` univariate trend and innovation models. The GP solves cost `O(N³)`
(shared across stages) and run in parallel over `d`. There is no sampling. This puts it in
the same speed class as IMLHGP.

**Order dependence (caveat).** The factorization depends on output ordering. Pointwise,
every ordering represents `Σ̃(x)` exactly. But the *estimated* field differs under finite
smoothness. Mitigations include: domain-informed ordering; reporting sensitivity (Test D);
ARMA-Cholesky or nested variants; or preferring Method B for order-independence.

### 2.5 Estimation bias — *added (referee A, Issues 5a, 5c)*

The implemented local-covariance plug-in has these bias sources, and these mitigations:

1. **Trend-uncertainty leakage (referee A, 5c) — corrected in code.** The training residual
   has `𝔼[r_d r_d] = Σ̃_dd(x) + Var(μ̂_d(x))`. The second term is the trend GP's epistemic
   posterior variance, `σ²_{f,d}(x)`. Left uncorrected, it inflates the diagonal of `Σ̂`.
   `fit(CholeskyHetGP, …)` **subtracts** `var(trend_d.ρ(x))` from the local-covariance
   diagonal (floored to stay PD). (Note: ImprovedMLHGP itself omits this correction, §0; we
   add it here instead of relying on the IMLHGP path.)
2. **Self-contribution bias — corrected in code.** A point's own `r_n r_nᵀ` is rank-1 and
   biases the local covariance toward it. The **leave-one-out** weights (`w_{nn}=0`) remove
   this bias. This is the cross-output, off-diagonal analogue of the OLS
   degrees-of-freedom correction.
3. **Bandwidth bias (residual, documented).** The kernel smoother trades variance for bias.
   A small `h` undersmooths, giving noisy entries. A large `h` oversmooths, washing out
   fast `Σ̃(x)` variation. The median heuristic is a reasonable default; `bandwidth=` allows
   cross-validation instead. This is the one bias we do not eliminate. It is the analogue
   of choosing the IMLHGP noise-GP lengthscale.

Overall, consistency holds only **conditionally**: given a consistent trend, a bandwidth
that goes to 0 at the proper rate as `N → ∞`, a trend-variance-corrected diagonal, and a
fixed ordering. Stated unconditionally, the claim is false.

## 3. Method B — Precision-mixture HeGP (`PrecisionMixtureGP`, Lee & Liu 2023)

**References.** Lee & Liu (2023), arXiv:2308.15370. Univariate base: Lee & Lawrence (2019),
arXiv:1912.08843. We target the **Gaussian-regression** specialization. The name is
tentative.

> **Correction (referee B, Issue 2):** this is **not** "exact closed-form EM." The E-step
> is exact for the Gaussian case, but the M-step is a **Minorize–Maximize (Jensen)
> surrogate**. So it is *not* IMLHGP-speed, and it is the lower-priority method.

### 3.1 Model

`ỹ(x) | g̃(x) ~ 𝒩(g̃(x), Λ(x))`, `g̃ ~ GP`, with the precision mixture:

> `Λ(x) = ( Σ_{m=1}^{M} ω_m(x) λ_m⁻¹ )⁻¹`,
> `ω_m(x) = 𝒦_{h_m}(x,x̄_m)/Σ_c 𝒦_{h_c}(x,x̄_c) ≥ 0`, `Σ_m ω_m(x)=1`,

Here `{λ_m}` are PD base matrices with inverse-Wishart priors. **PSD:**
`Σ_m ω_m λ_m⁻¹` is a convex combination of PD matrices, so it is PD, so `Λ(x)` is PD.
*(Edge case, referee B 3:* floor the denominator `Σ_c 𝒦` to avoid `0/0` when `x*` is far
from all `x̄_m`.) This model is order-independent over outputs.

### 3.2 Inference — exact E-step, MM M-step

**Lemma (load-bearing, referee B 1).** `Λ(x)` is a deterministic function of `x` and
`{λ_m,x̄_m,h_m}`, and is conditionally independent of `g̃`. So the layered model collapses
to `ỹ|g̃ ~ 𝒩(g̃, Λ(x))`, and the **E-step posterior `q(g̃_X)=𝒩(η,Ψ)` is the exact GP
conditional** (a Gaussian prior times a Gaussian likelihood with known, x-dependent noise).
"Exact" applies only to the `g̃`/`λ` block; bandwidths and induced points are outer
gradient or cross-validation steps.

**M-step is MM, not exact (referee B 2 — the crux).** The expected complete-data objective
is (with `r_n=ỹ_n−g̃_n`, `P_n=Σ_m ω_{nm}λ_m⁻¹`, `𝔸_n=𝔼_q[r_nr_nᵀ]`):

> `Q(L) = Σ_n [ ½ log|Σ_m ω_{nm} λ_m⁻¹| − ½ Σ_m ω_{nm} tr(λ_m⁻¹ 𝔸_n) ] + log IW(L)`.

The **trace** term is linear in each `λ_m⁻¹` and decouples. The **log-det of a sum**,
`log|Σ_m ω_{nm}λ_m⁻¹|`, couples all `λ_m`. Its `λ_m⁻¹`-gradient is `½ω_{nm}Λ(x_n)`. So the
exact stationarity condition is the **coupled fixed point**:

> `λ_m = [Σ_n ω_{nm}𝔸_n + IW] / [Σ_n ω_{nm}Λ(x_n) + IW dof]`  (`Λ(x_n)` depends on all `λ`),

This has **no per-`m` closed form**. The closed-form "weighted average,"
`λ_m ← Σ_n ω_{nm}𝔸_n / Σ_n ω_{nm}`, arises only after the **Jensen minorization**
`log|Σ_m ω_{nm}λ_m⁻¹| ≥ Σ_m ω_{nm} log|λ_m⁻¹|` (log-det is concave and `Σω=1`). This
minorization decouples the determinant per-`m`.

So the algorithm is **MM (generalized EM)**: the E-step is exact, and the M-step maximizes
a Jensen minorizer. This guarantees ascent on `Q`, and is tight only when all `λ_m` are
equal — so the gap grows exactly in the strongly input-dependent regime the method targets.
We can either label this MM, or run the coupled fixed point through inner iterations to
recover true EM (which is no longer one-shot).

**Identifiability (referee B 3).** The model is non-injective: label-switching over `m`
gives `M!` modes (anchor this by fixing or ordering `x̄_m`). It also has weak
identifiability of `h_m` and `x̄_m`, with ridges at `h_m→∞` (global) and `h_m→0` (spike).
The `M·D(D+1)/2` noise parameters can exceed the available residual moments. So the IW
prior is **mandatory** for well-posedness — it is not optional regularization.

### 3.3 Prediction & complexity — *corrected (referee B 5)*

We compute `g̃(x*)` via the GP conditional, giving `ỹ(x*) ~ 𝒩(g̃-mean, ν̄(x*)+Λ̂(x*))`.
**The dominant cost is the E-step, which we redo every iteration.** A multi-output GP solve
with a non-block-diagonal `Λ(x)` costs `O(N³D³)` in general, or `O(N³R³)` under an imposed
rank-`R` latent structure — not the `O(N³)` claimed earlier. The MM M-step costs
`O(M(ND²+D³))` for the surrogate alone; the exact fixed point adds `O(ND³)` per inner
sweep. The iteration count is empirical; we have **no "few iterations" guarantee**. There
is no sampling, which is the one genuine advantage over the paper's full VEM.

## 4. Mean/noise separation and consistency

Both methods estimate `Σ̃(·)` from the residuals of a fitted mean. Consistency is
**conditional** (see §2.5). A consistent trend gives residual second moments that are
consistent for `Σ̃` *plus* the trend-uncertainty term. IMLHGP does **not** subtract this
term on Method A's path (§0, §2.5).

We keep the mean simple (per-output). A coupled multi-output mean is an orthogonal,
optional improvement. It does not affect noise-model soundness, given a consistent mean.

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

1. Prop. 1 — tightened for degenerate eigenvalues. We split representability (iff commute)
   from the implemented method's exactness (Cor. 1c: needs marginal eigenbasis = noise
   basis).
2. v1 expressiveness — **corrected**: incomparable to PCA, not strictly greater. Only the
   full version strictly contains PCA's commuting class.
3. Estimation bias — added in §2.5: misspecification, OLS degrees-of-freedom `N−(d−1)`,
   and trend-variance leakage (IMLHGP omits the `σ²_f` correction). The implementation must
   apply both the dof and trend-variance corrections.
4. Method B — **corrected**: exact E-step, MM (Jensen) M-step — not exact or fast EM. We
   document identifiability and the `O(N³D³)/iter` cost. This method is de-prioritized
   relative to Method A.
5. Numerical: symmetrize the Cholesky reconstruction; floor the mixture denominator.
