# Coupled Noise for Multi-Output GPs

`HeteroscedasticGPs` couples the outputs of a multi-output GP through their observation
noise only. Each output `d` keeps its own (heteroscedastic) GP from an `Independent*` fit,
with signal posterior `f_d` and noise variance `ϵ_d²(x)`. The coupled models add a
dependence model for the standardized noise shocks `ξ`:

> `y(x) = f(x) + ϵ(x) ⊙ ξ(x)`

Signal (epistemic) error stays independent across outputs, so the coupling fades where
the signal posterior is uncertain.

## 1. The residuals

Both coupled models are fit to the same residuals: the exact leave-one-out (LOO) residual
of each output's final signal posterior, divided by its LOO predictive standard deviation
(Rasmussen & Williams 2006, §5.4.2; see §3):

> `z_{d,i} = (y_{d,i} − μ_{d,−i}(x_i)) / σ_{d,−i}(x_i) = α_{d,i} / √[C_d⁻¹]_{ii}`

Dividing by the output's own scale makes `z` measure co-movement ("up or down together"),
not size; each output's size is carried by its own `ϵ_d(x)`.

## 2. The two coupled models

- **[`ResidualCopulaGP`](@ref)** (`corr=ResidualCopula(; family)`, the `corr=true` default): `ξ = Φ⁻¹(U)`,
  `U ~ C`, one constant copula `C` of any Copulas.jl family, fit by rank-based
  pseudo-likelihood (Genest, Ghoudi & Rivest 1995). A `TCopula` gives tail dependence
  (extremes occurring together), which no Gaussian model can.
- **[`ResidualPCAGP`](@ref)** (`corr=ResidualPCA()`): a Gaussian
  copula whose correlation varies with the input,
  `R(x) = cov2cor(W diag(σ²(x)) Wᵀ + W_res W_resᵀ)`, with `W` the principal directions of
  `z`. `σ_k²(x)` stays the constant principal variance unless an input-dependent variance
  model beats it in LOO log score.

Both leave each output's marginal exactly equal to its independent GP's. With every PC
variance constant, `ResidualPCAGP`'s `R` is the Pearson correlation of `z`, which is the
Gaussian `ResidualCopulaGP` up to estimator (Pearson versus normal-score ranks). Neither
contains the other: `ResidualPCAGP` adds an input-dependent correlation, `ResidualCopulaGP`
adds non-Gaussian dependence.

## 3. The leave-one-out (LOO) residual correction

A residual `R_d = (I−H_d)ỹ_d` of output `d`'s signal GP at its training points is an **in-sample** residual: the
signal GP that produced `μ̂_d` was fit to the same data `R_d` is evaluated against. This
systematically shrinks `R_d` relative to the true noise `e_d`, since
`R_d = (I−H_d)g̃_d + (I−H_d)e_d` (for data `ỹ_d = g̃_d + e_d`, signal plus noise) and `H_d`'s diagonal is strictly positive — each training
point's own target leaks into its own posterior mean.

The exact leave-one-out correction for a linear smoother (Rasmussen & Williams 2006, §5.4.2)
rescales each point's residual by `1/(1−H_d[i,i])`:

> `R_corrected[i] = R[i] / (1 − H_d[i,i])`,  equivalently `α_{d,i} / [C_d⁻¹]_{ii}`

where `α_d = C_d⁻¹(ỹ_d − μ_prior)` and `C_d` is the (already-computed, at fit time) Cholesky
factor of `K_d + ϵ_d²I`. This is implemented in `src/HeteroscedasticGPs/core.jl`'s
`_hat_diag`/`_loo_correct_residual`. The coupled models use the exact LOO residual
standardized by the LOO predictive standard deviation, `α_{d,i}/√[C_d⁻¹]_{ii}` (`_loo_z_and_hat`),
and drop points whose hat value exceeds `default_loo_hat_max`. To guard against a near-interpolating
signal GP (`H_d[i,i] → 1`, e.g. from a very small optimized noise `ϵ_d` or near-duplicate
inputs), the hat-matrix diagonal is clamped at `default_loo_hat_max = 0.9` before inverting
— this caps the correction's blow-up factor at `10×` rather than letting a near-zero
in-sample residual amplify floating-point noise into a spuriously large corrected value.

## 4. Single-output MLHGP/ImprovedMLHGP: the same bias, unevenly fixed

§3's residual-attenuation mechanism is not specific to the coupled models. It is a property of any
estimator built from a GP's own in-sample residual: `μ̂(xᵢ)` is a linear smoother
`Hy`, so `yᵢ − μ̂(xᵢ)` is short by a factor related to `H_ii`, that point's own
hat-matrix leverage. `single/fit.jl`'s two heteroscedastic-noise algorithms both build
their noise pseudo-targets from exactly this residual — `AbstractMLHGP`'s `g² =
½[(y−μ̂)² + σ²_f + ϵ²]` and `AbstractImprovedMLHGP`'s `z = |y−μ̂|ᵛ` — so, in principle,
both need the same correction.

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
(`_hat_diag`/`_loo_correct_residual`, same as §3), but the two were validated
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
  toward zero on some draws. This also affects `ResidualPCAGP` with `noise=MLHGP()`, whose
  per-PC variance models (`multi/fit.jl`) call `fit(AbstractMLHGP, ...)` internally.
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
