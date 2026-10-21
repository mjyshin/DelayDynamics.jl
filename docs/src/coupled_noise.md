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

- **[`ResidualCopulaGP`](@ref)** (`multi=ResidualCopula(; family)`): `ξ = Φ⁻¹(U)`,
  `U ~ C`, one constant copula `C` of any Copulas.jl family, fit by rank-based
  pseudo-likelihood (Genest, Ghoudi & Rivest 1995). A `TCopula` gives tail dependence
  (extremes occurring together), which no Gaussian model can.
- **[`ResidualPCAGP`](@ref)** (`multi=ResidualPCA()`): a Gaussian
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
factor of `K_d + ϵ_d²I`. `src/HeteroscedasticGPs/core.jl`'s `_hat_diag` computes
`H_d[i,i]` from it. The coupled models use the exact LOO residual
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
their noise pseudo-targets from exactly this residual — `MLHGP`'s `g² =
½[(y−μ̂)² + σ²_f + ϵ²]` and `ImprovedMLHGP`'s `z = |y−μ̂|ᵛ` — so, in principle,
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

**The math.** Let `C = K + D` (`D = ϵ²I`, or `Diagonal(ϵ²)` for per-point noise),
`α = C⁻¹(y − m)` and `H = KC⁻¹`. Then `I − H = DC⁻¹`, so `rᵢ = Dᵢᵢαᵢ` and
`1 − Hᵢᵢ = Dᵢᵢ[C⁻¹]ᵢᵢ`. Under the fitted model, `Var(αᵢ) = [C⁻¹]ᵢᵢ`. This gives three
candidate residuals:

| Residual | Variance under the model | As a noise-variance estimate |
|---|---|---|
| raw `rᵢ` | `Dᵢᵢ(1 − Hᵢᵢ)` | too small |
| LOO `rᵢ/(1 − Hᵢᵢ) = αᵢ/[C⁻¹]ᵢᵢ` | `1/[C⁻¹]ᵢᵢ = Dᵢᵢ + σ²_{f,−i}(xᵢ)` | too large by the LOO signal variance |
| studentized `rᵢ/√(1 − Hᵢᵢ)` | `Dᵢᵢ` | exact |

The LOO residual answers "how wrong is a prediction without point `i`". That error
includes signal uncertainty, so it over-corrects a noise estimate. The studentized
residual is Gaussian, so `correction_factor(v)` applies to it for any `v`.

A fixed-`f` (frequentist) view gives `E[rᵢ² | f] = σ²[(I−H)(I−H)ᵀ]ᵢᵢ + bᵢ²`, with smoother
bias `b = (I−H)f`. Averaged over `f ~ GP(0, K)`, this equals `σ²(1 − Hᵢᵢ)`, so the two
views agree. If `f` is smoother than the prior (`bᵢ ≈ 0`), the studentized residual is
slightly low, by `O(Hᵢᵢ)`.

With heteroscedastic truth `Σ` and a homoscedastic `gp_1`, `Cov(r) = ϵ⁴C⁻¹(K + Σ)C⁻¹`.
The studentized estimate is then pulled toward the pooled `ϵ²` by about
`Hᵢᵢ·|σᵢ² − ϵ²|`. The correction is first-order only: every remaining error is `O(Hᵢᵢ)`.

**`ImprovedMLHGP`.** `loo_correct=true` (the default) studentizes `r` before the
`v`-th power (`_studentize_residual`). Synthetic check (`y = sin(6x) + σ(x)ξ`,
`σ(x) = 0.05 + 0.3x`, `Matern52Kernel()`, 8 draws, 2000 held-out points each):

| `N` | residual | held-out mean `z²` | 90% coverage |
|---|---|---|---|
| 100 | raw | 1.088 | 0.888 |
| 100 | LOO `1/(1−H)` | 0.920 | 0.913 |
| 100 | studentized | 1.000 | 0.900 |
| 600 | raw | 1.00 | 0.902 |
| 600 | LOO `1/(1−H)` | 0.97 | 0.907 |

**`ImprovedMLHGP` noise-GP bound and noise minimum.** The targets `|rᵢ|ᵛ` are very noisy
(coefficient of variation ≈ 0.76 for `v = 1`). Without a bound, the noise GP can reach
optima with very short lengthscales that follow single residuals, and the start decides which
optimum it reaches. `l_min` (default 0.5) bounds each noise-GP lengthscale below by `l_min`
times the median pairwise spacing of the inputs along that input. The noise GP's mean can also
fall below 0 where the true noise is small; the bare `max(0, ·)` then leaves almost no noise
(test NLPD ≈ 1e6 in one Williams (1996) case, n = 400). The noise std is therefore at least
`default_noise_sd_min` (1 %) of the noise GP's global level. Both apply to the noise GPs of
`ResidualPCA` too. Evidence (held-out NLPD on z-scored data, 4 independent seed sets, smooth,
correlated and localized noise, n = 100–1000): with the bound, the mean NLPD was not worse
than without it in any test case, up to 0.66 nats per point better for `ResidualPCA` at
n = 100. The spread over optimizer starts fell to near 0 for single-output fits and to
0.01–0.20 nats for `ResidualPCA`. `l_min = 0.25` was worse; `1.0` was better for smooth noise
but worse for a localized noise feature.

**`MLHGP`.** At a training point, `σ²_{f,i} = [K − KC⁻¹K]ᵢᵢ = Hᵢᵢ·Dᵢᵢ`. So the raw
`E[rᵢ² + σ²_{f,i}] = Dᵢᵢ` exactly: Kersting et al.'s `g²` already corrects for leverage, and
the EM loop uses the raw residual. The remaining bias is in the log target. With the raw
residual, `g²/D = ½[(1−H)X + 1 + H]` with `X ~ χ²₁`, so `E[log g²] = log D + κ(H)` with
`κ(H) = E log(½[(1−H)U² + 1 + H])`, `U ~ N(0,1)` (`_log_target_offset`; `κ(0) = −0.160`,
`κ(0.5) = −0.044`, `κ(1) = 0`). The loop fits the noise GP to `log g²ᵢ − κ(Hᵢ)`. The
noise GP's posterior mean is linear in its targets with rows that sum to 1, so the offset
stays exact after smoothing. The loop feeds the current noise back into `g²`, which
multiplies any one-step bias by 2–4×, so `κ` must be per point. A constant `κ(0)` leaves
about +5% (std) bias at `N = 30`.

An earlier version rescaled the residual by `1/(1−H)` (the LOO residual) instead. That
over-corrects, `E[g²] ≈ D(1 + H)`, and only offset the Jensen bias near an average `H`
of about 0.15. Comparison (same draws; `σ(x) = 0.05 + 0.3x` as above, `Matern52Kernel()`, 8
draws, 2000 held-out points each; constant noise `σ = 0.5`, `N = 30`, 200 draws, `SEKernel()`):

| Noise target | constant-noise std bias | `N = 100`: `z²` / cov90 | `N = 600`: `z²` / cov90 |
|---|---|---|---|
| LOO residual, `log g²` (old) | −3.5% | 1.42 / 0.843 | 1.45 / 0.829 |
| raw residual, `log g²` | −18.5% | 1.74 / 0.807 | 1.50 / 0.821 |
| raw residual, `log g² − κ(Hᵢ)` | −2.7% | 1.12 / 0.882 | 0.99 / 0.900 |

The old target was overconfident, and more so as `N` grew: the leverage that drove its
offset shrinks with `N`, but the Jensen bias does not. The last row uses `refit = 2`, the
default: the noise GP's hyperparameters are optimized in the first two EM iterations and
kept afterwards, so later iterations cost one Cholesky factorization each. This changed
no result above, and it made the fit 5–7× faster on Lorenz data (`N = 150`: 2.6 s → about 0.5 s;
`N = 600`: 35 s → 7 s). The small-`N` excess `z²` comes from neither the noise GP's own
posterior variance (adding it changes `z²` by < 0.01) nor the offset.

Validating this also found an unrelated bug in the `MLHGP` EM loop,
now fixed: Step 5 assigned the noise **variance** `g̃²` to `θ.ϵ`, which is a **std**
everywhere else (`build_het_post` squares it). Every EM iteration after the first was
fit against `g̃²²`.

**Known limitation: correlated errors in delay-embedded data.** On noisy Lorenz data
(iid noise, `σ = 0.15`, 3-step delay embedding, `Matern52Kernel()`), the default
`ImprovedMLHGP` held-out 90% coverage is 0.883 (temporal split) and 0.861 (random split),
while exact-LOO coverage is 0.991. The random split is worse than the temporal one, so
this is not train/test shift, and the synthetic check above is calibrated. The likely
cause is that consecutive delay windows share noisy observations, so the residuals are
correlated along the trajectory. This breaks the GP's independent-noise assumption. A
fix belongs to the embedding or the noise model, not to the residual correction.

Regression tests are in `test/subpkg/test_heteroscedastic_gps.jl` and
`test/subpkg/test_loo_correction.jl`.
