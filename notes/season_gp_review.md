# Time-indexed signal deviation — independent review (2026-10-10)

Review of `notes/season_gp.md`, main object §3a (no season labels):

    k((z, t), (z', t')) = k_f(z, z') + σ_g² k_g(z, z') · k_t(t, t')

The season-label form (§3) is a comparison only. Read-only review: no package code
changed, no runs. Tags: **[V]** verified (code read or math checked), **[C]** conjecture.

## Summary

§3a is the right family. It nests three useful models:
`l_g → ∞` gives `f + η(t)` (a pure time-persistent deviation); a block `k_t` gives the
season model; finite `l_g`, `l_t` gives "this region behaves differently on this visit".
The data so far point at persistence in time: without measurement noise, a stationary
SIRS with **no** season term is 2.6–2.8× overconfident at `h = 4` at every `d`, with
error growth `≈ h^1.7` (log, review). **[V, from log]** Recommendation: fit §3a with
**`l_g` tied to `l_f`** (two new hyperparameters: `σ_g`, `l_t`), MAP priors, and a
plug-in, per-trajectory consistent draw of `g`. Test it in a scripted experiment with
the `l_g → ∞` limit as the cheaper rival. No package change first.

## §3b. Autonomy: does a time kernel break the embedding's purpose?

**Framing under review.** `f(z)` stays autonomous; `k_t` is stationary (`|t − t'|`
only, no calendar time); `t` in `g` stands for a slow hidden state missing from `z`.

1. **Sound, with one correction.** **[V, math]**
   - A stationary `k_t` is time-shift invariant: the joint model has no calendar
     dependence. Calendar time enters only through the explicit week covariate.
   - The product kernel is the second-moment form of a latent slow input. Let
     `g(z, t) = a(z)·h(t)` with `a ~ GP(0, k_g)` and `h ~ GP(0, k_t)` independent.
     Then `Cov = k_g(z, z')·k_t(t, t')`. This is `f(z, h) ≈ f(z, 0) + h_t·∂f/∂h(z)`,
     linear in an unobserved slow state `h` with stationary dynamics. A sum of several
     such drivers tends to a GP. So §3a is autonomous in `(z, h)`; `t` only indexes
     the prior on `h`'s path. Conditioning `g` on recent residuals is a filter for `h`.
   - Correction: a slow hidden state is **not the only** cause of consistent
     variation at the same `z`. Others: `z` is not a full embedding (`d` too small,
     PCA truncation drops a *fast* coordinate); exogenous forcing (the simulator's
     `η` is external, not a system state); changes in the observation process
     (reporting). §3a absorbs all of these, so a fitted `σ_g > 0` does not prove a
     slow state. **[C]**
2. **Autonomous alternatives.**
   - **(a) Richer embedding / long-memory covariates.** For example, an
     exponentially weighted mean of `log y` (half-life ~1 year) as an extra input
     row. Fully autonomous, standard, no new code. It recovers a slow state only if
     the state is a function of past `y` (immunity from past attack sizes: largely
     yes **[C]**). It cannot recover exogenous drivers (strain mix, `η`): by Stark's
     forced-embedding results, unobserved *stochastic* forcing is not a function of
     the past of `y`. **[V, theory]** It also adds an input dimension (H4 cost).
   - **(b) Accept the variation as `ϵ`; calibrate globally (Student-t process).**
     Reject. The TP posterior scale factor is `(ν + β)/(ν + n − 2)` with
     `β = yᵀK⁻¹y`. It is global, not local, and as `n` grows it tends to the ML
     amplitude rescaling that the GP already does. **[V, math]** More important: the
     observed defect is *across steps*. One-step intervals are calibrated (log); the
     fan grows too slowly because errors persist. Any per-step variance fix keeps
     steps independent and cannot produce `h^1.7` growth. **[V, logic]**
   - **(c) Explicit latent input** (GP-SSM, latent force model, or a GP-LVM latent per
     trajectory). A per-trajectory *constant* latent needs segment labels again. A
     *time-varying* latent with Markov dynamics is the explicit form of §3a (point 1).
     It is principled but needs variational or MCMC inference; I know no maintained
     JuliaGPs GP-SSM package (Turing would work, at high cost). **[C]**
3. **Recommendation.** Use **§3a with stationary `k_t` and `l_g = l_f`** as the main
   model: it is the cheap, exact-GP surrogate of (c), and it is the only option that
   produces persistent multi-step deviations. Add **(a)** as a complementary arm,
   because it is autonomous and free, and on real flu it may capture immunity, so it
   should leave less for `g` to carry. Reject (b) as the fix.
   Experiment change: arm M4 = M0 + long-memory covariate; arm M5 = M2 + covariate.
   Prediction: in the SIRS simulator, M4 alone does not fix the h = 4 spread ratio (`η`
   is exogenous); M5 ≈ M2 with a smaller `σ_g` if the covariate takes the immunity part.

## A. Is the §2 diagnosis correct?

1. With fixed hyperparameters and noise, `σ_f²(z)` depends only on inputs and only
   shrinks with more data. **[V, math]** Refits of `σ`, `l`, `ϵ(z)` each season relax this.
2. Targets that disagree at the same `z` go to noise (or to a shorter lengthscale).
   **[V, math]** In `ImprovedMLHGP`, `σ`, `l` come from the homoscedastic stage-1 fit
   only (`single/fit.jl`: step 5 reuses `gp_1.θ`); the pooled stage-1 `ϵ` takes the
   disagreement, and the noise GP then puts it where visits disagree. **[V, code]**
3. Redrawn noise is filtered at large `d` (IRF 0.74 at `h = 4`, `d = 12`). **[V, log]**
4. **The missing term is persistence, not season identity.** The simulator's driver
   `η(t)` is a Matérn-5/2 GP in time, `l = 6.5` weeks (`user_sirs.jl`); it enters the
   growth rate of `log y` additively. With IRF ≈ 1, a persistent additive term
   integrates, so errors grow faster than `√h`. **[C, consistent with h^1.7]**
5. Other explanations to keep open:
   - `d*` instability may be selection noise: `L^(s)(d)` varies mostly between seasons,
     with ~10 effective samples. Check paired `ΔL(d, d')` and its SE first. **[C]**
   - §1 shows WIS only. Real-data coverage and spread ratio by horizon are not shown. **[C]**
   - H3: overlapping windows inflate effective `N` and tighten `ϵ`. **[C]**

## B. Model choice (comparisons)

| Option | Verdict |
| --- | --- |
| **§3a, `l_g = l_f`** | **Recommended.** `g` decorrelates in both `z` and `t`; `l_t` from evidence; 2 new hyperparameters. |
| §3a, free `l_g` | Second step only. `l_g` and `l_t` lie on a ridge (C2). |
| `l_g → ∞`: `f + η(t)` | Cheapest rival. Forecast `η` needs no path dependence (D). Cannot express "only this region deviates". |
| Season block `k_t` (§3) | Comparison only. Needs labels. Equals exchangeable ICM over seasons. |
| Constant offset per season | Block `k_t` with `l_g → ∞`. Cannot follow in-season drift. |
| Amplitude / time shift per season | Reject: models curves `y(t)`, not the one-step map; nonlinear; no JuliaGPs support. |
| Free ICM/LMC over seasons | Reject: too many parameters, no rule for a new season. |
| Student-t likelihood | Reject as the fix: outliers, not persistence. |
| Hyperpriors on `σ_g`, `l_t` | Use **with** §3a (C3). |

## C. Identifiability (§3a)

1. **`f` vs `g`: repeat visits only.** `f` is the part shared across visits; `g` the
   part that is not. Within one visit, `z(t)` is a 1-D curve and any smooth deviation
   along it fits `f` or `g` equally. **[V, math]** So `σ_g²` is informed only where the
   path returns near itself after a lag ≫ `l_t`. With annual epidemics: ~10 returns
   per region. A variance from ~10 groups has relative SE ≈ √(2/9) ≈ 0.47, and ML
   variance components are biased low and often hit 0. **[V, math]**
2. **`l_t` vs `l_g`: a ridge along the path.** Within a visit, `Δz ≈ v·Δt` (path speed
   `v`). For SE kernels the product is SE with along-path lengthscale
   `1/l_eff² = (v/l_g)² + 1/l_t²` (Matérn: approximately). Only `l_eff` is identified
   from within-visit data; across visits, `l_t` is identified only as "≪ or ≫ the
   revisit gap" (~52 weeks). Values of `l_t` between ~10 and ~40 weeks give nearly the
   same evidence. **[V, math for SE; C for Matérn]** Tying `l_g = l_f` breaks the ridge
   (`l_f` is pinned by the cross-visit structure). Forecasts depend mostly on `l_eff`,
   so the ridge matters less if forecast paths move at training speeds; it matters at
   slow points (troughs) vs fast points (rises). **[C]**
3. **`g` vs `ϵ`.** As `l_eff → 0`, `g` is white noise and merges with `ϵ`. **[V, math]**
   Bound `l_t` below (≥ 2 steps) and put a log-normal prior on `σ_g` (MAP: a log-prior
   term added to the loss).
4. **Overlapping delay windows.** Consecutive `z` share `d − 1` coordinates, so
   `k_g ≈ 1` between neighbours and the lag-1 correlation of `g` is set by `k_t`
   alone. **[V, math]** The dense, near-duplicate inputs overstate information (H3)
   and sharpen a possibly wrong split. At `d = 12`, returns near the same `z` are
   rarer (more dimensions), so `g` may take dynamics that `f` should hold; `f` then
   oversmooths and forecasts relax towards it. **[C]** The measurement-noise bounce
   (negative lag-1 residual correlation, log) is not representable by `g` (`k_t ≥ 0`
   correlations) nor by `ϵ`; expect `ϵ` to keep it. **[C]**
5. **`ImprovedMLHGP` interactions.** **[V, code]**
   - `build_prior(k, θ) = GP(m, σ² · with_lengthscale(k, l))`; `θ` holds only
     `σ, l, ϵ, m`. Parameters inside a composite kernel are **not optimized**. `σ_g`,
     `l_t` need new `θ` fields and a `build_prior` change.
   - `with_lengthscale` applies one ARD vector to every input row, including `t`.
     Use `k_f ∘ SelectTransform(1:P) + σ_g² (k_g ∘ SelectTransform(1:P)) *
     (k_t ∘ SelectTransform([P+1]))`, each with its own `ScaleTransform`.
     (`k_g ⊗ WhiteKernel()` in §3 fails for `P > 1`: `KernelTensorProduct` needs one
     kernel per coordinate.)
   - The noise GP `gp_2` reuses `kernel` and `X`; it would gain a time term. It needs
     the plain `z` kernel and `z` rows.
   - The `g`/`ϵ` split is set under stage 1's homoscedastic `ϵ` and never refit.
   - Leverage rises; the studentization clamp `H_ii ≤ 0.9` may bind more. **[C]**
6. **Main risk.** Fitted `ϵ` shrinks. If the forecast then drops `g` or redraws it per
   step, the fan gets **narrower** than the baseline. **[V, logic]**

## D. Extrapolation and consistent sampling

- **Extrapolation.** At `t* > t_last`, `g(z*, t*)` correlates with recent data through
  `k_t(t* − t_i)·k_g(z*, z_i)`. Its variance grows from the conditioned level back to
  `σ_g²` as `t* − t_last` grows or `z*` leaves recent data. **[V, math]** Old visits add
  ~nothing (`k_t ≈ 0` at lag 52 for `l_t ≲ 15`).
- **Plug-in conditioning (recommended).** Fix `f` at its posterior mean `μ_f`. Then
  `g | data` is a GP on residuals `r = y − μ_f`, and only the last `m ≈ 3 l_t` points
  matter (truncate where `k_t < 1e-3`): `m ≈ 20–40`. **[V, math; truncation is an
  approximation]** This ignores the `f`–`g` posterior covariance; check its size at a
  few origins against the exact joint posterior. **[C]**
- **Sampling per trajectory.** Future `z_j` depend on the draw, so sample
  sequentially: at step `j`, draw latent `g_j` at `(z_j, t_j)` given the `m` residuals
  and `g_1..g_{j−1}`, add `μ_f(z_j)` and noise, step. With AbstractGPs:
  `post = posterior(GP(k_g·k_t)(X_m, ϵ²_m), r_m)`, then per step
  `post = posterior(post([x_j], 1e-9), [g_j])` (sequential conditioning,
  `exact_gpr_posterior.jl:46`). **[V, API exists]** Cost per step `O((m + j)²)`; for
  300 trajectories × 4 steps × m = 40: ~10⁶–10⁷ flops per origin: negligible.
- **Exact joint version** (`f` and `g` together): `O(N²)` per step, `N ≈ 500–1500`:
  ~1–5 s per origin single-threaded. **[C]** Use only as the check above.
- **`l_g → ∞` rival:** `η(t+1:t+h)` does not depend on the path; draw it jointly once
  per origin, `rand(rng, post_η(t_fut, 1e-9), n_traj)`: one `h × h` Cholesky.
- Keep `f`'s own epistemic part marginal (as now); H5 is ≤ 15% of the gap (log).
- Current protocol trains once per season and never conditions on in-season data.
  The `g` conditioning above uses the recent window, which the rollout already has;
  give the baseline nothing extra, and state this.
- **Fit cost.** One `N × N` Cholesky per evaluation, as now; 2 extra gradients. **[V]**

## E. Minimal experiment (no season labels in any model)

Scripted outside the package (`experiments/season_gp/`, own environment): AbstractGPs,
KernelFunctions, ParameterHandling, Optim. One process, BLAS threads = 1. Homoscedastic
noise in all arms (the simulated noise is iid), so `ImprovedMLHGP` is not in the first
test. Time `t` in weeks, one extra input row.

**Data** (`user_sirs.jl`). The current driver `η` is in-season only (`l = 6.5` weeks,
sd 0.05 on `R̄₀ = 1.55`); seasons also differ by waning immunity. **[V]** Add, in the
experiment copy, a second, slow driver component (sd `σ_slow`, `l = 40` weeks): this
makes year-to-year heterogeneity without labels. Scenarios:

- S0 `σ = σ_slow = 0` (null: `σ_g → ~0`, WIS no worse);
- S1 `σ = 0.05` (existing);
- S2 `σ = 0.05, σ_slow = 0.05`.
Measurement noise ∈ {0, 0.05}; `d ∈ {2, 12}`; 30 years after discard.
Optional later: Lorenz (no seasonality; irregular returns) to test the label-free claim.

**Arms.** M0 baseline (marginal per step = package behaviour; check one cell against
Phase 0). M1 `f + η(t)`. M2 §3a with `l_g = l_f`. M3 §3a free `l_g` (one scenario
only). M4 M0 + long-memory covariate (§3b). M5 M2 + that covariate. Reference only:
season-block `k_t` (uses labels).

**Protocol.** Expanding window; refit at 5, 10, 15, 20, 25 training years (warm
start); posterior update only between refits. Forecast origins: epidemic weeks of
years 11–30; 300 trajectories; `h = 1..4`.

**Metrics.** Per `h`: 50/80/95% coverage, spread ratio (sd of actual error / mean
forecast sd), WIS (log and natural scale), PIT. Block bootstrap over contiguous
52-week blocks (evaluation only). Paired `ΔWIS(12 − 2)` with SE; `d*` (Eq. 8) by
year. Fitted `σ_g`, `l_t`, `l_f`, `ϵ`, and `σ_f²` share against training length.

**Pass.** S1, S2 without noise: `h = 4` spread ratio from ~2.7 to a CI that covers 1,
at both `d`, WIS no worse than M0. S0: `σ_g → ~0`. If M1 ≈ M2, prefer M1 (simpler).

**§5 diagnostic, label-free (one fit per training length, no rollouts).** The plot in
§5 alone is weak: `σ_f` shrinks with more data under any hypothesis. Add: from the M0
fit's LOO residuals (closed form, `_hat_diag`), the empirical residual correlation
binned by **time lag** `Δt` and **phase distance** `‖Δz‖`. Reading:

- high at small `Δt` for any `‖Δz‖` → `η(t)` (M1);
- high only at small `Δt` **and** small `‖Δz‖` → §3a product (M2);
- high at small `‖Δz‖` for all `Δt` → `f` misfit (lengthscale), not a new term.
Run it on the **real flu data** too. It needs no labels and costs one fit.

## Package rules

All parts are standard JuliaGPs (`SelectTransform`, sum/product kernels; AbstractGPs
sequential `posterior`; ParameterHandling). A package change needs new `θ` fields in
`build_prior`, a separate noise-GP kernel, and a per-trajectory `g` state in the
rollout. NaN rule unaffected. Pushed commits before 2026-11-05 carry `[skip ci]`.
