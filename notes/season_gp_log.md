# Time-indexed signal deviation — results log

Dated results, oldest first. Plan: [season_gp.md](season_gp.md) §3a; agreed design:
[season_gp_review.md](season_gp_review.md). Scripts and results: `experiments/season_gp/`.

## Setup (all runs)

- **Data.** Oscour, `age == "all"`, `region == "National"`. Seasons 2019-20, 2020-21 and
  2021-22 are dropped; the rest is spliced, and `t` is the contiguous week index (661 weeks,
  2010-11 to 2025-26, the last one partial). No zeros, no NaN.
- **Inputs.** `u = log y`. The package `Embedding` (delay on `u` only, `PCAReducer(pratio =
  0.9)`) is fit on the training rows; it encodes the full series. GP input
  `x_i = [u_i; z_i]` (z includes the raw season week `w`, as in the notebook), standardized
  with training statistics; `t_i = i` is appended for `k_t`.
- **Target.** `Δu_{i+1} = u_{i+1} − u_i` (delta mode only; the package default is the
  delta/value mixture `JointMode`). Standardized.
- **Kernels.** Matérn 5/2 everywhere. `k_f = σ² k_z`, `k_z` with ARD lengthscales `l` on the
  `x` rows (`SelectTransform`). M1: `k_f + σ_g² k_t`. M2: `k_f + σ_g² k_z k_t` (`l_g = l_f`).
  `k_t` on the `t` row only, with its own `ScaleTransform`.
- **Fit.** MAP with ParameterHandling + the package's `optimize_loss` (LBFGS, Zygote,
  `default_g_tol`). Prior `σ_g ~ LogNormal(log 0.2, 1)` on the standardized scale;
  `l_t ∈ [2, 520]` weeks (`bounded`). Homoscedastic noise. M1/M2 start from M0's `θ`.
- **Rollout.** Per step: `Δ = μ_f(x) + √(σ_f²(x) + ϵ²) ξ + g`. `μ_f`, `σ_f²` come from the
  f-component posterior (`PosteriorGP(GP(k_f), post.data)`). M0 has no `g` (package
  behaviour). M1/M2: `g` is conditioned on the last `m = clamp(⌈5 l_t⌉, 8, 156)` one-step
  residuals `r = ỹ − μ_f` before the origin, then drawn per trajectory step by step
  (`posterior(post(x, 1e-9), g)`). These residuals include in-season weeks; M0 does not
  use them.
- **Compute.** One Julia process, `BLAS.set_num_threads(1)`.

## 2026-10-10 — Step 1: label-free residual diagnostic

Script `diag.jl`; `results/diag_loo_corr.{csv,png}`, `results/diag_block_corr.csv`,
`results/diag.log`. M0 fit on all weeks before 2024-25 (11 seasons). Runtime 1 min.

| d | n | σ | ϵ (Δ log y) | lengthscales `[u, z…, w]` (standardized) |
| --- | --- | --- | --- | --- |
| 2 | 571 | 1.19 | 0.53 (std. units) | 3808, 2.0, 3.9, 0.20 |
| 12 | 561 | 1.33 | 0.55 (std. units) | 1.66, 1.70, 2.94, 0.24 |

**Single-point LOO residuals** (standardized, `e_i = α_i/√[C⁻¹]_ii`), binned by `|Δt|` and by
the distance in the `k_f` metric:

- Lag 1: −0.10 (d = 2) and −0.09 (d = 12). This is the measurement-noise bounce.
- Lags 2–58: all bins within ±0.06, except small bins (≤ 61 pairs).
- No pattern of "high at small `|Δt|` and small distance" (M2) or "high at small
  `|Δt|` for all distances" (M1).

Single-point LOO keeps the neighbours `i ± 1`. Their delay windows nearly coincide, so f
absorbs a smooth in-visit deviation (review C1). So I add a **leave-block-out** check: fixed
26-week blocks (not season labels), `r_B = [C⁻¹]_BB⁻¹ α_B`, compared with the correlation
that M0 itself implies for these residuals.

- All weeks: empirical − implied is within ±0.1 at lags 1–12 for both `d`. No excess
  persistence.
- Weeks with `u` above its 75th percentile (epidemic weeks, label-free): excess correlation at
  lags 1–3 is +0.14, +0.10, +0.11 (d = 2; 114, 94, 77 pairs) and +0.36, +0.06, −0.12
  (d = 12; 127, 115, 105 pairs). Lags 4–8 are negative (−0.04 to −0.31). SE ≈ 0.1.

**Reading.** The real-flu one-step residuals show little persistence overall. There is a
short (1–3 week) positive persistence in epidemic weeks, strongest at d = 12. This supports
a small `σ_g` with a short `l_t`, not a slow, year-scale deviation. It does not separate
M1 from M2.

## 2026-10-10 — Step 2: unit checks

Script `unit_checks.jl`; `results/unit_checks.log`. Runtime 1 min. All pass.

1. M0 fit here against the package `fit(AbstractHomoscedasticGP, …; kernel =
   Matern52Kernel())` on a toy series: max relative difference in `σ, l, ϵ` = 2.5e-12.
2. M2 at `σ_g = 1e-6` against M0: max |Δμ_f| = 1.5e-11, max |Δσ_f²| = 7e-13; max |g| =
   1.2e-4 (the 1e-9 jitter per draw). Full flu rollout (300 × 4 steps, same RNGs): max
   |Δ log y| = 1.1e-4.
3. Sequential `g` draw (`g_step`) against the joint posterior along a fixed 4-step path,
   20,000 draws: max |Δmean|/SE = 0.99; max |ΔΣ|/max|Σ| = 0.006; corr(g₁, g₄) 0.597 against
   0.601.
4. Recovery on a toy series with `η ~ GP(0, 0.3² Matérn52(6))`: M1 `σ_g` = 0.25, `l_t` = 5.7;
   M2 `σ_g` = 0.24, `l_t` = 5.6. Without `η`: M2 `σ_g` = 0.016 (prior median 0.2·sΔ = 0.16).
   Log posterior gain of M1 over M0: 148 nats with `η`, 0.7 without.

## 2026-10-10 — Step 3: flu TSCV, M0 / M1 / M2

Scripts `tscv.jl`, `summarize.jl`; `results/tscv.csv` (per origin × h × arm),
`results/tscv_fits.csv`, `results/summary.txt`, `results/summary_*.csv`,
`results/summary.png`, `results/tscv.log`.

Config: validation seasons 2012-13 to 2025-26 (2 to 12 training seasons; 11 seasons);
each is trained once on every earlier season. Origins: epidemic period, weeks
`start − 1 … end − 1`. `H = 4`; 300 trajectories per arm; common `ξ` random numbers across
arms. `d ∈ {2, 4, 6, 8, 12}`. Runtime: 25 min in all (fits 0.1–18 s, rollouts 1–5 s per
season). 2024-25 is excluded from the summaries below (10 seasons, 114 origins).

**Spread ratio** (sd of actual log errors / forecast sd from the 80% width) and 90% coverage:

| d | M0 spread h = 1, 4 | M2 spread h = 1, 4 | M0 h = 4, 90% CI (season bootstrap) | M0 cov90 h = 4 | M2 cov90 h = 4 |
| --- | --- | --- | --- | --- | --- |
| 2 | 1.17, 1.38 | 1.12, 1.37 | 1.08–1.60 | 0.75 | 0.75 |
| 4 | 1.22, 1.71 | 1.12, 1.61 | 1.35–1.98 | 0.64 | 0.70 |
| 6 | 1.26, 1.81 | 1.15, 1.70 | 1.41–2.14 | 0.68 | 0.73 |
| 8 | 1.25, 1.90 | 1.15, 1.76 | 1.52–2.19 | 0.65 | 0.68 |
| 12 | 1.25, 1.86 | 1.18, 1.81 | 1.51–2.14 | 0.67 | 0.68 |

M1 is between the two (h = 4: 1.38, 1.63, 1.71, 1.73, 1.77).

- **The real-data problem is reproduced.** M0 is overconfident at every `d`, and more so at
  `d ≥ 4` (h = 4: 1.38 at d = 2, 1.71–1.90 at d ≥ 4). Unlike the SIRS (Phase 0), it is
  already overconfident at h = 1 (1.17–1.26).
- **M2 does not fix it.** It lowers the h = 4 spread ratio by 0.01–0.14, far from 1, and it
  keeps the d-dependence. M1 does the same.
- **M2 makes WIS worse at d ≥ 4.** L(M2)/L(M0) over seasons: 1.01 (d = 2), 1.05, 1.07, 1.11,
  1.12 (d = 12); range 0.86–1.50. M1: 1.00 to 1.11. Single bad seasons: 2018-19 at d ≥ 6
  (M2 72–80 against M0 53–54) and 2016-17 at d = 4.

**L(d)** (mean WIS over origins and h = 1..4, ×10⁻⁴): see `results/summary.txt`.

| arm | mean (max − min)/mean across d | sd log L between seasons | sd log L between d | ΔL(12 − 2) ± SE |
| --- | --- | --- | --- | --- |
| M0 | 0.23 | 0.40 | 0.10 | −0.02 ± 2.09 |
| M1 | 0.31 | 0.39 | 0.13 | 3.2 ± 2.8 |
| M2 | 0.31 | 0.42 | 0.13 | 4.3 ± 3.6 |

The best `d` changes from season to season in every arm. M1/M2 make L more sensitive to `d`,
not less.

**Fitted parameters** (σ_g, ϵ in Δlog y per week; full table in `summary.txt`):

- M2 `σ_g` grows with training seasons at d ≥ 4: ~0.02 (2–4 seasons) → 0.07–0.13 (5–9)
  → 0.12–0.15 (12). At d = 2 it stays 0.01–0.07.
- M2 `l_t`: at the lower bound (2 weeks) with 2–3 seasons; 130–430 weeks with 5–9 seasons;
  17–43 weeks once 2022-23 is in the training set (10–12 seasons). This is the C2 ridge
  plus a real change after the splice.
- M1 `l_t` is 4–11 weeks (a short, in-season driver), `σ_g` 0.02 → 0.18–0.22 (d ≥ 4).
- `ϵ`: M0 0.13–0.16, flat with training seasons. M2 lowers it by ≤ 0.03 (0.117 at 12
  seasons, d = 12, against 0.145).

**2024-25** (separate): every arm fails at d ≥ 4 (M0 cov90 h = 4: 0.08–0.33). M1 at
d = 12 is best (WIS 61 against M0 111; cov90 0.83). One season only.

**Reading.**

1. The fit does learn a time-persistent deviation, and its size grows with the number of
   seasons, as the user expected. But it does not widen the fan.
2. Checked (`gcheck.jl`, `results/gcheck.log`; M2 `g` posterior along the observed path,
   summed over h = 1..4, mean over origins). At d = 2, `g` is negligible (sd of Σg 0.04–0.09
   against 2ϵ = 0.27). At d = 12, `g` is **not** tight: sd of Σg is 0.23–0.40, about the size
   of the 4-step noise (2ϵ = 0.24–0.26). But its mean |E Σg| is 0.13–0.36, about as large as
   its sd. So `g` is mostly a confident correction of the forecast mean from the recent
   residuals; `ϵ` shrinks at the same time (0.145 → 0.117), and the feedback through `f`
   damps the added variance (IRF < 1 at large d, forecast-calibration log). The net
   widening is small, and the mean correction is often wrong.
3. The h = 1 overconfidence (1.17–1.26) says the homoscedastic `ϵ` is too small in epidemic
   weeks: it is pooled over all 52 weeks, most of them quiet. This is a per-step defect
   that no `g` term can fix. The package's heteroscedastic noise (`ImprovedMLHGP`) is the
   first thing to add back in stage 2.
4. Step 1 agrees: excess residual persistence exists only in epidemic weeks and only at
   lags 1–3.

## 2026-10-10 — Step 4 (reduced): SIRS scenario S2

Script `sirs_s2.jl`; `results/sirs_s2{,_fits}.csv`, `results/sirs_s2.log`. Runtime 8 min.

Config: `user_sirs.jl` plus a slow driver `η_slow ~ GP(0, 0.05² Matérn52(40))` added to
`R₀(t)`; fast driver as before (sd 0.05, `l` = 6.5). **No measurement noise.** 30 years
after a 10-year discard. Refit at 15, 20, 25 training years; each fit forecasts the next 5
years. Origins: weeks above a threshold set for 10 weeks per year (153 origins). `d ∈ {2,
12}`; 300 trajectories; same pipeline as flu (the week `w` is in `z`).

| d | arm | spread h = 1..4 | cov90 h = 1..4 | WIS ×10⁻⁴ | mean abs log error h = 1..4 |
| --- | --- | --- | --- | --- | --- |
| 2 | M0 | 1.36, 1.79, 2.07, 2.31 | 0.77, 0.65, 0.60, 0.56 | 4.05 | 0.057 |
| 2 | M1 | 0.52, 0.76, 0.87, 0.93 | 0.99, 0.95, 0.93, 0.94 | 2.05 | 0.028 |
| 2 | M2 | 0.57, 0.82, 0.95, 1.01 | 0.99, 0.93, 0.93, 0.93 | 2.07 | 0.029 |
| 12 | M0 | 1.52, 2.10, 2.47, 2.68 | 0.73, 0.63, 0.58, 0.56 | 6.50 | 0.082 |
| 12 | M1 | 0.22, 0.55, 0.84, 1.03 | 1.00, 0.99, 0.93, 0.87 | 2.50 | 0.031 |
| 12 | M2 | 0.27, 0.63, 0.91, 1.08 | 1.00, 0.97, 0.91, 0.88 | 2.38 | 0.031 |

Fitted: M2 `σ_g` 0.014–0.016 (d = 2) and 0.044–0.051 (d = 12); `l_t` 2.8–3.0 (d = 2) and
5.2–5.5 weeks (d = 12). M1 is similar (`l_t` 3.0–6.5).

- **The review's pass criterion is met.** h = 4 spread ratio 2.3–2.7 → 0.93–1.08 at both `d`;
  WIS halves; the d-dependence of the h = 4 ratio is gone.
- `l_t` matches the **fast** driver (6.5 weeks), not the slow one (40 weeks). The slow part is
  not separately identified with 15–25 years.
- h = 1–2 are now too wide (0.22–0.82): the model has no per-step noise to trade against, and
  `g`'s per-step variance shows directly at h = 1.
- M1 ≈ M2. By the review's rule, prefer M1 here.
- Caveat: M1/M2 condition on the in-season residuals before the origin; M0 does not. Part of
  the WIS gain is this extra information (the mean error halves).

## Summary of stage 1

- On the SIRS with a persistent driver and no measurement noise, §3a (and M1) fixes the
  h = 4 overconfidence at every `d`.
- On real flu it does not: the h = 4 spread ratio drops by ≤ 0.14 (1.86 → 1.81 at d = 12),
  WIS gets 5–12% worse at d ≥ 4, and L(d) becomes more sensitive to `d`. The fit learns a
  growing `σ_g`, but it acts as a confident mean correction, not as extra spread.
- Real flu is already overconfident at h = 1 (1.17–1.26). The first missing piece is
  per-step noise in epidemic weeks (heteroscedastic `ϵ`), which this stage left out by
  design. Persistence on top of that is short (1–3 weeks, step 1).

## 2026-10-10 — Why is the h = 4 forecast too narrow at large d? (analogs, AR(1) kicks)

Script `analogs.jl` (M0 only, flu TSCV setup; `rollout` gained an optional AR(1) kick,
default off and RNG-identical). Results `results/analogs_w4.{csv,log}`,
`results/analogs_summary_w4.txt` (main), `results/analogs_summary.txt` (no calendar
window), `results/analogs_phi*.csv`. Runtime about 6 min per run. 300 trajectories; 100 for
the analogs' mean rollouts.

Columns: sd of the h-step change `u_{k+h} − u_k`, pooled over origins as root mean square.
- 1a: analogs. In each earlier training season, the point nearest to the origin in the
  standardized GP inputs without `w`. sd of their real changes.
- 1b: sd of (analog's real change − M0 mean rollout from that analog's own origin).
- 2: M0 rollout. 3: M0 with AR(1) kicks (`ξ_1 = ν_1`, then `ϕ ξ + √(1−ϕ²) ν`;
  `ϕ = ρ₃/ρ₂` of the training LOO standardized residuals, clamped to [0, 0.95], 0 if ρ₂ ≤ 0).
- 4: as 1b, with `w` in the distance.
- realized: RMS of truth − median (M0 / AR).

Without a calendar window, 33–43% of the analogs were more than 4 weeks from the origin's
week. So the main run uses `|w_j − w_k| ≤ 4`. The no-window run gives the same picture (1b/2
at h = 4: 0.76, 0.83, 0.84).

Main run (window ±4), 10 seasons, 114 origins, 2024-25 excluded:

| d | h | 1a | 1b | 2 | 3 | 4 | realized M0 / AR | 1b/2 [90% CI] | 3/2 [90% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 1 | 0.23 | 0.135 | 0.171 | 0.171 | 0.135 | 0.196 / 0.196 | 0.79 [0.70, 0.88] | 1.00 |
| 2 | 4 | 0.716 | 0.372 | 0.445 | 0.445 | 0.377 | 0.587 / 0.587 | 0.84 [0.75, 0.91] | 1.00 |
| 6 | 1 | 0.281 | 0.144 | 0.178 | 0.178 | 0.147 | 0.219 / 0.219 | 0.81 [0.67, 0.95] | 1.00 |
| 6 | 4 | 0.695 | 0.297 | 0.355 | 0.504 | 0.297 | 0.604 / 0.606 | 0.84 [0.67, 1.00] | 1.42 [1.15, 1.70] |
| 12 | 1 | 0.238 | 0.138 | 0.178 | 0.178 | 0.14 | 0.218 / 0.218 | 0.78 [0.68, 0.88] | 1.00 |
| 12 | 4 | 0.56 | 0.287 | 0.346 | 0.383 | 0.288 | 0.607 / 0.607 | 0.83 [0.66, 1.03] | 1.11 [1.00, 1.30] |

(h = 2, 3 are in `analogs_summary_w4.txt`.)

AR(1) estimates (mean over seasons): ρ₁ = −0.10 / −0.12 / −0.12 (d = 2 / 6 / 12),
ρ₂ = −0.11 / −0.03 / −0.05, ρ₃ = 0.02 / 0.04 / 0.03. ρ₂ ≤ 0 in most fits, so ϕ = 0. Where
ρ₂ > 0 it is ≤ 0.06, so ρ₃/ρ₂ hits the 0.95 clamp: d = 6 in 5 of 10 seasons, d = 12 in
2 of 10. The lag-3/2 estimator is degenerate here. Lag-1 estimates are the negative bounce;
ρ₂/ρ₁ is 1.5 / 0.11 / 0.44.

**Reading.**

- (a) One-step noise is too narrow, but only by 1.15–1.23 (realized/2 at h = 1). This is
  the h = 1 overconfidence seen before.
- (b) Training residuals show no positive memory at lags 1–3. Where the clamp forces
  ϕ = 0.95, the fan widens (3/2 = 1.42 at d = 6), but the realized error does not change, and
  the fan is still too narrow (0.50 against 0.60). Memory is not the main cause.
- (c) The raw analog spread (1a, 0.56–0.72 at h = 4) has the same size as the realized
  error (0.59–0.61). Relative to M0's own rollouts from the analogs' origins, the spread
  falls to 0.29–0.37, below M0's fan. So in-sample, f follows each training season's path
  from similar z. On held-out seasons, the error is 1.6–2.1× larger than in-sample (0.60
  against 0.29–0.37). This is (c) in a specific form: f memorizes how past seasons went on
  from a given z, so their disagreement does not reach its variance. The same holds with
  `w` in the distance (column 4 ≈ 1b).
- Caveat: 1b is in-sample (the analogs are training points). The direct test is a
  leave-season-out 1b: fit without the analog's season. This needs one refit per training
  season, so it was not run.

## 2026-10-10 — Held-out one-step calibration (A) and AR(1) kicks (B)

Script `calib.jl` (M0 signal fit and hyperparameters unchanged; only the rollout noise
changes; `rollout` gained an optional per-point noise `ϵfun`, default off). Results
`results/calib{,_params}.csv`, `results/calib_summary.txt`, `results/calib.log`. 300
trajectories; 10 seasons, 114 origins (2024-25 excluded). Runtime about 8 min.

Method: leave-block-out residuals from the M0 fit in closed form, `r_B = Σ_B α_B`,
`Σ_B = ([C⁻¹]_BB)⁻¹`; contiguous blocks of training pairs; the splice is a block edge.
- A_hom: `ϵ_new² = max(mean(r_i² − Σ_ii + ϵ²), ϵ²)`.
- A_het: the ImprovedMLHGP noise stage (v = 1, `correction_factor`), signal not refit.
  Pseudo-targets `|r_i| ϵ/√Σ_ii` (variance ϵ² under the model). Noise GP: the package's
  homoscedastic fit on the inputs without `t`, Matérn 5/2. `ϵ(x) = max(s_v μ(x), ϵ)`.
- B: A_het + AR(1) kicks. ϕ from the within-block autocorrelation of `r_i/√Σ_ii`: ρ₂/ρ₁ if
  ρ₁ > 0, else ρ₃/ρ₂, capped at 0.95.
Primary block 52 weeks. Ratio = RMS realized error (truth − median) / RMS forecast sd.

| d | arm | h = 1 ratio [90% CI] | cov90 h = 1 | h = 4 ratio [90% CI] | cov90 h = 4 | WIS ×1e4 h = 4 |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | M0 | 1.14 [0.98, 1.25] | 0.87 | 1.32 [1.05, 1.54] | 0.75 | 49.6 |
| 2 | A_hom | 1.14 [0.98, 1.25] | 0.87 | 1.31 [1.04, 1.54] | 0.75 | 49.6 |
| 2 | A_het | 1.09 [0.93, 1.21] | 0.87 | 1.27 [1.00, 1.49] | 0.75 | 49.5 |
| 2 | B | 1.09 [0.93, 1.21] | 0.87 | 1.21 [0.94, 1.46] | 0.76 | 49.8 |
| 6 | M0 | 1.23 [1.07, 1.36] | 0.80 | 1.70 [1.35, 2.07] | 0.68 | 46.0 |
| 6 | A_hom | 1.22 [1.06, 1.35] | 0.80 | 1.69 [1.33, 2.04] | 0.70 | 45.9 |
| 6 | A_het | 1.16 [1.00, 1.29] | 0.82 | 1.62 [1.27, 1.97] | 0.71 | 45.6 |
| 6 | B | 1.16 [1.00, 1.29] | 0.82 | 0.96 [0.78, 1.14] | 0.88 | 45.3 |
| 12 | M0 | 1.22 [1.07, 1.35] | 0.82 | 1.76 [1.45, 2.05] | 0.67 | 46.7 |
| 12 | A_hom | 1.22 [1.07, 1.34] | 0.82 | 1.75 [1.45, 2.05] | 0.67 | 46.6 |
| 12 | A_het | 1.14 [0.96, 1.28] | 0.82 | 1.65 [1.35, 1.94] | 0.69 | 46.4 |
| 12 | B | 1.14 [0.96, 1.28] | 0.82 | 1.04 [0.85, 1.24] | 0.83 | 45.6 |

h = 2, 3 are in `calib_summary.txt`. M0 WIS ×1e4 by h = 1..4: 20.1, 36.5, 46.5, 49.6 (d = 2);
22.5, 36.6, 43.9, 46.0 (d = 6); 22.5, 37.0, 44.4, 46.7 (d = 12). So WIS rises with h; it is
lowest, not highest, at h = 1.

Stability (block d + H / 26 / 52; mean over seasons):
- `ϵ_new` hardly moves from `ϵ`: mean r²/Σ = 0.98–1.04 at every block size. A_het rms ϵ is
  0.152–0.153 against ϵ = 0.139–0.142.
- ρ₁..₄ (block 52): d = 2: 0.08, −0.03, 0.02, 0.05; d = 6: 0.14, 0.10, 0.09, 0.03;
  d = 12: 0.15, 0.09, 0.09, 0.03.
- ϕ (block d + H / 26 / 52): d = 2: 0.51 (capped 4/10) / 0.05 / 0.05; d = 6: 0.77 (3/10
  capped) / 0.63 (1/10) / 0.69 (1/10); d = 12: 0.52 / 0.63 / 0.59 (none capped). The short
  block is noisy; 26 and 52 agree.

**Reading.**
- Leave-block-out residuals on the training data match the model's own variance
  (r²/Σ ≈ 1). So A finds almost nothing to add. The h = 1 gap (1.14–1.23) is not
  window leakage within the training set; held-out seasons are harder than any
  training block.
- A alone does not calibrate h = 4 at d ≥ 6 (1.62–1.75). The user's hypothesis fails here:
  h-step spread does not follow from the one-step noise when the kicks are independent.
- B is needed at large d. With ϕ ≈ 0.6–0.7 (positive block-residual memory, absent in
  single-point LOO), the h = 4 ratio is 0.96 (d = 6) and 1.04 (d = 12), cov90 0.83–0.88, and
  WIS is slightly better. At d = 2, ϕ ≈ 0.05; B ≈ A, and h = 4 stays at 1.21–1.27.
  h = 1 stays 1.09–1.16 for every arm.

## 2026-10-10 — One-step noise model with memory: gate (fails; refit not run)

Script `srs.jl` (stage `gate`; the `refit` stage is written and smoke-tested on one
season, but not run, because the gate failed). `rollout` gained an optional kick split `c`,
default off. Results `results/srs_gate{,_params}.csv`, `results/srs_gate_summary.txt`,
`results/srs_gate.log`. 300 trajectories; runtime about 15 min. Rule: fit only one-step
quantities; nothing is tuned on h.

Kick model: `s(x)(√c a_t + √(1 − c) w_t)`. `s(x)` = A_het noise sd (calib.jl). `a` unit
AR(1) with ϕ, `a_1 ~ N(0, 1)`; `w` white; the f draw stays independent per step. (c, ϕ) =
least squares of `ρ_k = c ϕ^k`, k = 1..4 (grid on ϕ, c in closed form, clamped to [0, 1]),
on the 52-week leave-block-out residuals standardized by their model-implied sd.
Block-bootstrap SEs (300 resamples).

**G1, training (c, ϕ).**

| d | mean ρ₁..₄ | model-implied ρ₁..₄ | c (mean, SE) | ϕ (mean, SE) | 12-season fit c, ϕ |
| --- | --- | --- | --- | --- | --- |
| 2 | 0.08, −0.03, 0.02, 0.05 | 0.09, 0.04, 0.02, 0.01 | 0.64 (0.40) | 0.33 (0.32) | 0.17 ± 0.25, 0.54 ± 0.25 |
| 6 | 0.14, 0.09, 0.09, 0.03 | 0.16, 0.07, 0.03, 0.01 | 0.22 (0.24) | 0.74 (0.25) | 0.24 ± 0.14, 0.66 ± 0.16 |
| 12 | 0.15, 0.09, 0.09, 0.03 | 0.18, 0.09, 0.04, 0.02 | 0.24 (0.25) | 0.71 (0.25) | 0.26 ± 0.17, 0.60 ± 0.16 |

The empirical block-residual correlation is at or below what M0 itself implies at lag 1
(shared f uncertainty within a block). So the training data show little or no extra kick
memory; the fitted (c, ϕ) mostly reflect the model-implied part.

**G1 rollouts** (ratio = RMS realized / RMS forecast sd [season-bootstrap 90% CI], cov90):

| d | h | M0 | B (calib.jl) | G1 |
| --- | --- | --- | --- | --- |
| 2 | 1 | 1.14 [0.98, 1.25], 0.87 | 1.09 [0.93, 1.21], 0.87 | 1.09 [0.93, 1.21], 0.88 |
| 2 | 4 | 1.32 [1.05, 1.54], 0.75 | 1.21 [0.94, 1.46], 0.76 | 1.23 [0.97, 1.44], 0.77 |
| 6 | 1 | 1.23 [1.07, 1.36], 0.80 | 1.16 [1.00, 1.29], 0.82 | 1.16 [0.99, 1.30], 0.81 |
| 6 | 4 | 1.70 [1.35, 2.07], 0.68 | 0.96 [0.78, 1.14], 0.88 | 1.46 [1.13, 1.81], 0.75 |
| 12 | 1 | 1.22 [1.07, 1.35], 0.82 | 1.14 [0.96, 1.28], 0.82 | 1.14 [0.97, 1.27], 0.82 |
| 12 | 4 | 1.76 [1.45, 2.05], 0.67 | 1.04 [0.85, 1.24], 0.83 | 1.49 [1.21, 1.76], 0.71 |

h = 2, 3 are in the summary file. G1 fails: its h = 4 CI excludes 1 at d = 6 and 12.

**G2, held-out one-step errors** (M0 from `tscv.csv`, `e = (truth − median)/sd` at
consecutive origins within a season, 114 errors per d, season-bootstrap SE):

| d | ρ₁..₄ | c ± SE | ϕ ± SE |
| --- | --- | --- | --- |
| 2 | 0.30, 0.11, −0.01, −0.23 | 1.00 ± 0.11 | 0.28 ± 0.08 |
| 6 | 0.53, 0.13, −0.12, −0.26 | 1.00 ± 0.00 | 0.38 ± 0.08 |
| 12 | 0.53, 0.14, −0.12, −0.33 | 1.00 ± 0.00 | 0.38 ± 0.07 |

G2 fails: c = 1.0 held-out against 0.22–0.26 in training (difference > 3 SE). ϕ is closer
(0.38 ± 0.08 against 0.60–0.74 ± 0.16–0.25). The held-out ρ turns negative at lags 3–4, so
the held-out errors are not AR(1)-shaped. ρ is uncentred, so a per-season mean error
also adds to it.

**Verdict: both gate conditions fail. Stop; R1/R2 not run.**

**Reading.**
- Kick memory exists in held-out errors (ρ₁ = 0.53 at d ≥ 6) but not beyond the model-implied
  level in training residuals, even leave-block-out. One-step training statistics cannot see
  it, so a one-step-only fit cannot set it.
- This matches the analog result: in-sample, f follows each training season, and the
  persistence appears only out-of-sample. B's success at d ≥ 6 came from its ϕ rule
  (ρ₂/ρ₁ ≈ 0.6–0.7 applied to the whole kick, c = 1). That rule was not tuned on h, but
  c = 1 is what the held-out errors show, not what the training residuals show.

## 2026-10-10 — F1 (memory in epidemic weeks) and F2 (timing error)

Script `f12.jl`; results `results/f1.csv`, `results/f2{,_flips}.csv`,
`results/f12_summary.txt`. No new GP fits: the M0 fits are recomputed (deterministic, the
same as `tscv.jl`) because the block residuals were not saved. Held-out errors come from
`tscv.csv` (M0). Runtime 1.5 min.

**F1.** Training: 52-week leave-block-out residuals of each TSCV fit, standardized by the
model-implied sd, kept only in each training season's epidemic window (start − 1 … end − 1).
Held-out: one-step errors at the origins, `(truth − median)/sd`. ρ_k over pairs of
consecutive weeks both inside a window, centred (per-season mean removed) or not. Season
bootstrap. The training set pools the windows of all 10 fits (66 windows, many repeated
across the expanding training sets), so its SEs are too small by roughly √6.

| d | source | centred | ρ₁ ± SE | ρ₂ | ρ₃ | ρ₄ | sd of season means |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | training | yes | 0.12 ± 0.04 | −0.09 | −0.14 | −0.12 | 0.32 |
| 2 | training | no | 0.21 ± 0.04 | 0.03 | 0.00 | 0.01 | |
| 2 | held-out | yes | 0.25 ± 0.08 | 0.03 | −0.11 | −0.34 | 0.27 (6% of var) |
| 2 | held-out | no | 0.30 ± 0.07 | 0.11 | −0.01 | −0.23 | |
| 6 | training | yes | 0.35 ± 0.03 | −0.10 | −0.29 | −0.31 | 0.43 |
| 6 | training | no | 0.45 ± 0.03 | 0.08 | −0.07 | −0.08 | |
| 6 | held-out | yes | 0.45 ± 0.06 | −0.04 | −0.34 | −0.48 | 0.48 (14% of var) |
| 6 | held-out | no | 0.53 ± 0.07 | 0.13 | −0.12 | −0.26 | |
| 12 | training | yes | 0.36 ± 0.03 | −0.10 | −0.29 | −0.32 | 0.40 |
| 12 | training | no | 0.45 ± 0.03 | 0.06 | −0.09 | −0.11 | |
| 12 | held-out | yes | 0.46 ± 0.05 | 0.01 | −0.30 | −0.52 | 0.45 (13% of var) |
| 12 | held-out | no | 0.53 ± 0.05 | 0.14 | −0.12 | −0.33 | |

The AR(1) form `c ϕ^k` does not fit: ρ₂ ≈ 0 and ρ₃, ρ₄ < 0. Every fit gives c = 1 and
ϕ = ρ₂/ρ₁-like values (training 0.10–0.36, held-out 0.22–0.38; full table in
`f12_summary.txt`). Compare ρ₁ instead.

**F2.** One-step and h = 4 errors (truth − median, log), aligned by target week − the
season's observed peak week; season-bootstrap 90% CI; counts in brackets.

| d | h | ≤ −3 | −2..−1 | 0 | 1..2 | ≥ 3 | sign flips before/after peak (pos → neg) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 1 | 0.06 [−0.01, 0.17] (19) | 0.10 [0.03, 0.17] (20) | 0.09 [0.02, 0.17] (10) | −0.05 [−0.14, 0.04] (20) | −0.03 [−0.08, 0.00] (45) | 5 (5) / 10 |
| 2 | 4 | −0.44 (2) | 0.37 [0.10, 0.64] (8) | 0.44 [0.29, 0.58] (9) | 0.19 [−0.03, 0.44] (20) | −0.14 [−0.29, 0.01] (75) | 4 (3) / 5 |
| 6 | 1 | 0.02 [−0.04, 0.12] | 0.05 [−0.01, 0.12] | 0.13 [0.05, 0.23] | −0.05 [−0.14, 0.05] | 0.03 [−0.08, 0.10] | 6 (5) / 10 |
| 6 | 4 | −0.42 (2) | 0.19 [0.00, 0.38] | 0.27 [0.14, 0.39] | 0.14 [−0.06, 0.39] | 0.04 [−0.23, 0.24] | 4 (3) / 5 |
| 12 | 1 | 0.03 [−0.03, 0.13] | 0.05 [−0.01, 0.10] | 0.13 [0.04, 0.22] | −0.04 [−0.13, 0.06] | 0.02 [−0.09, 0.08] | 5 (4) / 10 |
| 12 | 4 | −0.39 (2) | 0.22 [0.01, 0.38] | 0.26 [0.12, 0.38] | 0.11 [−0.06, 0.28] | −0.01 [−0.29, 0.20] | 4 (3) / 5 |

(Few h = 4 origins have a target before the peak, so only 5 seasons count for flips.)

**Reading.**
- The memory is visible in training epidemic weeks. Centred ρ₁ is 0.35–0.36 in training
  against 0.45–0.46 held-out at d ≥ 6 (0.12 against 0.25 at d = 2). The earlier gate missed
  it because it averaged over all 52 weeks. Held-out errors are still somewhat more
  persistent, and season offsets add 6–14% of the variance.
- The shape is not AR(1): the correlation is positive at lag 1, then negative at lags 3–4.
  This is an oscillation over about 6–8 weeks, not a decaying memory.
- Timing: the model is too low up to and at the peak (h = 1: +0.09 to +0.13 at the peak
  week; h = 4: +0.26 to +0.44) and slightly too high after it. This is a lag or
  damped-peak bias. It is systematic on average, but only about half of the seasons flip
  sign from positive to negative.

## 2026-10-10 — The one-step mean at epidemic peaks (S1–S3)

Script `peak.jl`; results `results/peak_s1{.csv,_summary.txt,.log}`,
`results/peak_s3{.csv,_fits.csv,_summary.txt,.log}`. `common.jl` gained two kernel arms
(K1, K2); the g-related code now keys on M1/M2 explicitly, and earlier arms behave as
before. Homoscedastic noise and independent kicks in all arms; evidence fits only.
Runtime: S1 3 min, S3 about 35 min (300 trajectories, h = 1..min(12, data left)). Weeks
are aligned by target week − the season's observed peak week. Training rows are kept only
in each training season's epidemic window, and pooled over the TSCV fits.

**S1, M0, mean residual (log units) by bin.**

| d | quantity | ≤ −3 | −2..−1 | 0 | 1..2 | ≥ 3 |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | in-sample | 0.019 | 0.076 | 0.025 | −0.016 | −0.019 |
| 2 | block-LOO (52 w) | 0.036 | 0.110 | 0.036 | −0.017 | −0.031 |
| 2 | held-out h = 1 | 0.060 | 0.099 | 0.091 | −0.050 | −0.035 |
| 6 | in-sample | 0.016 | 0.038 | 0.070 | −0.025 | −0.007 |
| 6 | block-LOO | 0.026 | 0.071 | 0.103 | −0.023 | −0.013 |
| 6 | held-out | 0.024 | 0.054 | 0.135 | −0.046 | 0.025 |
| 12 | in-sample | 0.017 | 0.044 | 0.070 | −0.025 | −0.010 |
| 12 | block-LOO | 0.031 | 0.074 | 0.094 | −0.026 | −0.017 |
| 12 | held-out | 0.033 | 0.046 | 0.132 | −0.036 | 0.017 |

f posterior sd is flat across bins (0.061–0.068). The median distance to the nearest
other-season training point (k_f metric) is not larger at the peak (0.08–0.15) than off it
(0.16–0.23). Peak states are not sparse.

**S2, fitted hyperparameters** (means; full lines in `peak_s3_summary.txt`). K1: σ_lin =
0.04 / 0.08 / 0.07 (d = 2 / 6 / 12; several fits at 0); −log ML better than M0 by 0.3–1.0.
K2: α → 10⁵–10⁷ in most fits (the RQ kernel collapses to SE; minimum 0.46–1.08); −log ML
within ±0.2 of M0.

**S3, mean error at the peak bin (truth − median) and RMSE.**

| d | arm | bias h = 1 (peak) | RMSE h = 1 | bias h = 4 (peak) | RMSE h = 4 / 8 / 12 |
| --- | --- | --- | --- | --- | --- |
| 2 | M0 | 0.091 | 0.196 | 0.445 | 0.587 / 0.765 / 0.701 |
| 2 | K1 | 0.092 | 0.191 | 0.467 | 0.559 / 0.717 / 0.658 |
| 2 | K2 | 0.096 | 0.196 | 0.445 | 0.579 / 0.747 / 0.681 |
| 6 | M0 | 0.135 | 0.219 | 0.266 | 0.604 / 0.768 / 0.683 |
| 6 | K1 | 0.140 | 0.228 | 0.273 | 0.602 / 0.770 / 0.686 |
| 6 | K2 | 0.138 | 0.221 | 0.266 | 0.627 / 0.823 / 0.713 |
| 12 | M0 | 0.132 | 0.218 | 0.261 | 0.607 / 0.797 / 0.703 |
| 12 | K1 | 0.134 | 0.224 | 0.262 | 0.590 / 0.761 / 0.681 |
| 12 | K2 | 0.131 | 0.220 | 0.264 | 0.616 / 0.806 / 0.706 |

Spread ratio, h = 1 / 4 / 8 / 12:
- d = 2: M0 1.14 / 1.32 / 1.25 / 1.11; K1 1.12 / 1.27 / 1.25 / 1.18; K2 ≈ M0.
- d = 6: M0 1.23 / 1.70 / 1.62 / 1.39; K1 1.28 / 1.84 / 1.91 / 1.71; K2 1.25 / 1.74 / 1.59 / 1.23.
- d = 12: M0 1.22 / 1.76 / 1.67 / 1.37; K1 1.26 / 1.84 / 1.91 / 1.75; K2 1.24 / 1.78 / 1.69 / 1.38.

WIS by h: K1 is 1–6% lower than M0 at d = 2 for all h, and within ±2% at d ≥ 6. K2 is up to
+9% (h = 12, d = 6). CIs and cov90 are in the summary file.

**Reading.**
- The peak under-prediction is learnable from training data. The block-LOO residual at the
  peak bin (0.09–0.10 at d ≥ 6) is close to the held-out bias (0.13). The in-sample fit
  already under-predicts the peak (0.07). The f sd and the nearest-neighbour distances are
  not worse at the peak. So this is shrinkage of a smooth, stationary f at the fastest
  rise, not sparse data.
- Neither remedy reduces it at h = 1 (peak bias 0.09–0.14 in every arm). K2's evidence fit
  goes to α → ∞ (plain SE), so it adds no reach. K1 adds only a small linear term; it
  improves RMSE and WIS a little at d = 2, but widens the spread ratio at d ≥ 6 (its mean
  error goes up after the peak).
- Nothing carries to longer h: the h = 4 peak bias (0.26–0.47) and the spread ratios are
  unchanged or worse.

## 2026-10-10 — Heteroscedastic noise (arm H, package ImprovedMLHGP)

Script `hetero.jl`; results `results/hetero_{fit,s1,s3}.csv`, `results/hetero_summary.txt`,
`results/hetero.log`. Runtime about 25 min. H = the package's
`fit(AbstractImprovedMLHGP, X, ỹ; kernel = Matern52Kernel() ∘ SelectTransform(1:P))` with
defaults (v = 1, loo_correct = true), on the same standardized inputs; the time row is
ignored by both the signal and the noise GP. Rollout: mean and f variance from H's final
signal posterior. The per-step noise variance comes from the package's `_noise_var` (noise
GP + `moment_to_noise_var`) at the current input. Kicks are independent. M0 numbers are
reused from `peak.jl` (same seeds). The package keeps the stage-1 σ and lengthscales for the
final signal, so H's lengthscales equal M0's.

**1. Noise sd (log units).** H's ϵ(x) at training points, by peak bin (epidemic windows)
and off-season, against M0's ϵ:

| d | ≤ −3 | −2..−1 | 0 | 1..2 | ≥ 3 | off-season | M0 ϵ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 0.158 | 0.145 | 0.134 | 0.137 | 0.133 | 0.139 | 0.142 |
| 6 | 0.148 | 0.127 | 0.131 | 0.135 | 0.136 | 0.137 | 0.139 |
| 12 | 0.153 | 0.137 | 0.135 | 0.139 | 0.132 | 0.138 | 0.141 |

On the log scale the noise is almost flat: 3–8% lower at the peak than off-season.

**2. Peak bias, M0 / H** (mean residual, log): in-sample, block-LOO and held-out h = 1
differ by ≤ 0.005 in every bin. At the peak bin with d = 12: in-sample 0.070 / 0.072,
block-LOO 0.094 / 0.093, held-out 0.132 / 0.132. Full table in `hetero_summary.txt`.

**3. Held-out, M0 → H.**

| d | bias peak h = 1 / 4 | RMSE h = 1/4/8/12 | ratio h = 1 [CI] | ratio h = 4 [CI] | ratio h = 8/12 | cov90 h = 1/4/8/12 |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 0.091 → 0.088 / 0.445 → 0.443 | 0.196/0.587/0.765/0.701 → 0.195/0.579/0.754/0.686 | 1.14 → 1.13 [0.95, 1.26] | 1.32 → 1.30 [1.01, 1.55] | 1.25/1.11 → 1.27/1.15 | 0.87/0.75/0.75/0.73 → 0.86/0.75/0.74/0.72 |
| 6 | 0.135 → 0.133 / 0.266 → 0.252 | 0.219/0.604/0.768/0.683 → 0.216/0.598/0.762/0.668 | 1.23 → 1.26 [1.08, 1.42] | 1.70 → 1.76 [1.38, 2.16] | 1.62/1.39 → 1.70/1.44 | 0.80/0.68/0.65/0.63 → 0.77/0.68/0.65/0.63 |
| 12 | 0.132 → 0.132 / 0.261 → 0.260 | 0.218/0.607/0.797/0.703 → 0.215/0.596/0.785/0.690 | 1.22 → 1.23 [1.05, 1.38] | 1.76 → 1.80 [1.48, 2.13] | 1.67/1.37 → 1.76/1.45 | 0.82/0.67/0.63/0.61 → 0.81/0.68/0.58/0.56 |

WIS by h changes by ≤ 4% either way (in the summary file).

**Reading.**
- On the log scale, the fitted noise has almost no structure (peak ϵ ≈ 0.13 against 0.14
  off-season). The log transform already stabilizes the variance, so the low-noise-at-peaks
  mechanism is too weak to let f follow the turn: the peak bias is unchanged (0.13 at d ≥ 6).
- One-step calibration does not improve (h = 1 ratio 1.13–1.26 against 1.14–1.23).
- Nothing carries to h = 12: RMSE is about 1–2% lower, but the spread ratio is slightly
  worse at d ≥ 6 (h = 12: 1.44–1.45 against 1.37–1.39).

## 2026-10-10 — How the season-week covariate enters (W_raw, W_none, W_cos)

Script `weekcov.jl`; `common.jl` gained `make_inputs(...; week = :raw | :none | :cos)`
(default `:raw`, unchanged). Results `results/weekcov_{fits,resid,s3}.csv`,
`results/weekcov_summary.txt`, `results/weekcov.log`. Runtime about 30 min. M0 setup
otherwise. W_raw reproduces the earlier M0 numbers exactly.

Hypothesis tested: f is mostly a calendar-week model (w lengthscale ≈ 0.2 against ≈ 2 on z).
Averaging seasons that peak at different weeks would then flatten the predicted peak, which
would explain both the peak bias and the oscillating residual correlation.

**1. Lengthscales (12-season fit) and ϵ.** W_none: ϵ rises from 0.14 to 0.175–0.186.
W_cos: the cos/sin rows get lengthscales 0.42–0.63 and 0.63–2030 (the sin row is often off);
ϵ = 0.14, as W_raw.

**2. Peak bias (in-sample / block-LOO / held-out h = 1) at bins −2..−1 and 0:**

| arm | d = 2 | d = 6 | d = 12 |
| --- | --- | --- | --- |
| W_raw | .08/.11/.10, .03/.04/.09 | .04/.07/.05, .07/.10/.14 | .04/.07/.05, .07/.09/.13 |
| W_none | .16/.17/.18, .02/.02/.11 | .17/.20/.23, .10/.11/.20 | .17/.20/.21, .11/.12/.17 |
| W_cos | .07/.10/.08, .02/.04/.09 | .03/.06/.04, .07/.10/.13 | .04/.07/.04, .07/.09/.13 |

W_none also over-predicts after the peak (bin 1..2: −0.05 to −0.13).

**3. Centred ρ₁..₄** (training block-LOO in epidemic windows | held-out):
- W_raw: d = 12: 0.36, −0.10, −0.29, −0.32 | 0.46, 0.01, −0.30, −0.52.
- W_none: d = 12: 0.46, −0.18, −0.54, −0.49 | 0.52, −0.09, −0.51, −0.64 (stronger at every
  d ≥ 6).
- W_cos: d = 12: 0.35, −0.11, −0.30, −0.32 | 0.45, −0.01, −0.30, −0.50 (as W_raw).

**4. Held-out.**

| arm | d | RMSE h = 1/4/8/12 | ratio h = 1 [CI] | ratio h = 4 [CI] | ratio h = 8/12 | WIS h = 1/4/12 |
| --- | --- | --- | --- | --- | --- | --- |
| W_raw | 2 | .196/.587/.765/.701 | 1.14 [.98, 1.25] | 1.32 [1.05, 1.54] | 1.25/1.11 | 20.1/49.5/12.2 |
| W_raw | 6 | .219/.604/.768/.683 | 1.23 [1.07, 1.36] | 1.70 [1.35, 2.07] | 1.62/1.39 | 22.5/46.0/12.7 |
| W_raw | 12 | .218/.607/.797/.703 | 1.22 [1.07, 1.35] | 1.76 [1.45, 2.05] | 1.67/1.37 | 22.5/46.7/13.3 |
| W_none | 2 | .202/.685/.963/1.285 | 1.02 [.93, 1.09] | 1.06 [.97, 1.14] | 1.00/1.13 | 21.1/53.5/26.3 |
| W_none | 6 | .250/.715/.918/.825 | 1.29 [1.17, 1.39] | 1.62 [1.38, 1.85] | 1.38/1.09 | 26.3/57.9/13.9 |
| W_none | 12 | .257/.667/.796/.733 | 1.34 [1.13, 1.53] | 1.75 [1.35, 2.11] | 1.50/1.31 | 27.2/55.0/12.3 |
| W_cos | 2 | .193/.601/.751/.668 | 1.14 [.99, 1.25] | 1.38 [1.11, 1.62] | 1.27/1.12 | 19.9/51.1/12.4 |
| W_cos | 6 | .216/.592/.760/.688 | 1.21 [1.03, 1.35] | 1.70 [1.32, 2.07] | 1.72/1.57 | 22.0/44.5/12.6 |
| W_cos | 12 | .215/.590/.776/.704 | 1.20 [1.04, 1.35] | 1.74 [1.41, 2.09] | 1.80/1.67 | 22.1/45.2/13.1 |

**5. Sensitivity to d** (L = mean WIS over h = 1..4):
- W_raw: L by d 36.9 / 36.1 / 36.9; per-season (max − min)/mean 0.20; h = 4 ratio range 0.44.
- W_none: L 40.8 / 46.1 / 43.9; 0.36; range 0.69.
- W_cos: L 37.6 / 35.3 / 36.0; 0.22; range 0.36.

**Reading.**
- The hypothesis is rejected. Removing w makes the flattened peak and the streaks worse
  (peak-approach bias 0.17–0.23 against 0.05–0.11; ρ₃,₄ down to −0.5 to −0.6). Smoothing w
  (cos/sin) changes nothing. So w helps f place the peak; it is not the cause of the
  flattening.
- W_none at d = 2 is the only well-calibrated case (h = 1/4/8 ratios 1.02/1.06/1.00), but
  only because its errors are larger (RMSE h = 12: 1.29 against 0.70; WIS +7–115%).
- W_none is more d-sensitive (L spread 0.36; h = 4 ratio range 0.69). W_cos is as
  d-sensitive as W_raw (0.22 against 0.20).

## 2026-10-10 — Phase-space RNN against the package GP

Script `rnn.jl`; `results/rnn_summary.txt`, `results/rnn_{gp,rnn,robust}{.csv,.log,_time.csv}`.
The engineer agent stopped (API session limit) after the runs finished; this section was
written from its outputs, and the script was checked against the spec.

Arms (10 seasons, 2024-25 excluded; 300 trajectories; h = 1..12; d ∈ {2, 6, 12}):
- `GP_pkg`: the package forecaster as used in practice: `Propagator(embedding, y;
  prop_mode = JointMode(), extend_phase = true)`, package defaults (ImprovedMLHGP,
  Matérn 5/2, Mixture aggregator).
- `RNN`: GRU (hidden 32, window 40, burn-in 10, batch 32, Adam 3e-3) on the GP's inputs
  `[u; z; w]`, with two Gaussian heads (Δu and u), rolled out with the Mixture rule (delta or
  value head with probability 1/2 per step and trajectory). Iterations by early stopping on
  the last training season's one-step NLL (≤ 3000), then a refit on all training seasons.
  Robustness at d = 6: hidden 16 and 64; seeds 1 and 2.
- `M0`, `M0+B` (AR(1) kicks, c = 1) from earlier, extended to h = 12.

| arm | d | L (h=1..4) | WIS h=1/4/8/12 | spread ratio h=1/4/8/12 |
| --- | --- | --- | --- | --- |
| GP_pkg | 2 | 34.9 | 18.9/44.4/27.2/9.9 | 0.90/1.06/1.20/1.17 |
| GP_pkg | 6 | 36.2 | 22.7/43.8/31.3/12.4 | 1.21/1.90/2.15/1.98 |
| GP_pkg | 12 | 36.6 | 23.0/44.4/32.8/13.5 | 1.18/1.87/2.13/2.02 |
| M0 | 6 | 37.3 | 22.5/46.0/31.0/12.7 | 1.23/1.70/1.62/1.39 |
| M0+B | 6 | 36.6 | 22.4/45.3/40.5/90.3 | 1.16/0.96/0.69/0.45 |
| M0+B | 12 | 37.0 | 22.6/45.6/36.2/27.7 | 1.14/1.04/0.82/0.58 |
| RNN | 2 | 51.0 | 26.5/66.4/47.2/26.0 | 0.85/1.54/1.99/2.21 |
| RNN | 6 | 53.2 | 32.5/63.7/41.3/21.4 | 1.19/1.87/2.09/2.07 |
| RNN | 12 | 59.8 | 35.2/73.0/47.2/23.4 | 1.05/1.88/2.16/2.24 |

- RNN robustness at d = 6: L 47.8–60.4 across hidden size and seed; h = 4 ratio 1.43–1.87.
  The chosen iterations range from 100 to 2800. Validation NLL at 3000 iterations is 5–100×
  worse than at the best iteration (strong overfitting).
- d-sensitivity, per-season (max − min)/mean of L: M0 0.20, M0+B 0.18, GP_pkg 0.26, RNN 0.35.
- Wall time per season (fit / forecast): GP_pkg 7.3 / 1.6 s; RNN 21 / 1.6 s.

Reading.
1. The package GP is the best arm overall (lowest L at every d) and is calibrated at d = 2
   (h = 4 ratio 1.06). At d ≥ 6 it is the most overconfident at long h (ratio about 2 at h = 8, 12).
2. The RNN is 40–60% worse in WIS at every d, is not better calibrated, and is the most
   sensitive to d and to its own hyperparameters. On this data it does not beat the GP.
3. AR(1) kicks with c = 1 are too wide beyond h = 4 (ratio 0.45–0.82 at h = 8, 12; WIS at h = 12
   up to 7× worse). The memory must decay or oscillate, not persist.
