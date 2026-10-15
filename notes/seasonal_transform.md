# `Seasonal` transform — design note (plan only, 2026-10-12)

Status: decisions settled 2026-10-15 (see "Decisions" and "Implementation plan" below);
branch `feature/seasonal` from `main`. Motivation and evidence: branch `investigate/d-sensitivity`
(`notes/d_sensitivity_log.md`, entries of 2026-10-12 on the week encoding).

## Motivation

On French flu data, the raw season-week covariate (a 1..52 sawtooth) gave the value-mode
signal GP two optima ~5 nats apart. Which one the default start reached changed with d, and
that made the risk L(d) jump between neighbouring d. Encoding the week as cos/sin (or as a
delay-embedded cos) raised the evidence by ~15 nats, left one optimum, and made L(d) nearly
flat in d (2025 and 2023, d = 2..5). Users should not have to pick a delay d for a clock.

## Proposed interface

    transform = [1 => log, 2 => Seasonal(period = [7, 365.25/12, 365.25])]   # daily t
    transform = 2 => Seasonal(period = 365.25/7)                             # weekly t

For each period T, variable t becomes the pair `cos.(2π .* t ./ T)`, `sin.(2π .* t ./ T)`.

- The pairs are GP **inputs only**: never outputs, never propagated, no GP is trained for
  them, no inverse transform.
- Not delay-embedded by default (the pair already fixes the phase).
- Future values are generated automatically: `t_last + increment·h`, with
  `Seasonal(increment = 1)` as the default. A user-supplied `yt` entry for t overrides the
  automatic value (e.g. to reset the clock); the increment continues from the given value.

## Open design points

1. **Clock, not calendar label.** t should be a uniform clock in fixed units (rows, days,
   weeks), with `period` in the same units. Calendar labels with uneven spacing (month 1..12
   on weekly or daily data) have no fixed increment. Options: require a numeric clock and
   document it; or accept `Vector{Date}` with Dates periods (`period = [Week(1), Year(1)]`),
   converting to days internally and taking the increment from the date spacing.
   "Monthly" seasonality is then the approximate cycle `period = 365.25/12` days; month-of-year
   effects are better captured by a yearly period with harmonics.
2. **Harmonics.** Optional `harmonics = K` adds `cos(kφ)`, `sin(kφ)` for k ≤ K, for seasonal
   shapes sharper than one sine.
3. **Resets.** A reset is harmless only when the reset interval equals the period (e.g. a
   season week reset every ~52.18 weeks). Otherwise the phase jumps: the discontinuity that
   hurt the raw week. Document it, or warn when a supplied `yt` breaks phase continuity.
4. **Dimension change.** One input becomes 2·(number of periods)·K covariates. Embedding,
   `propagate`, known-covariate handling (`yt`) and output shapes must treat them as known
   covariates.
5. **Fit with the per-variable `transform` keyword** (PR #33: transform once, invert at
   output) and the keyword naming rules.

## Related (implement separately)

Log-lengthscale prior in the GP loss (`src/HeteroscedasticGPs/core.jl` `loss`), e.g.
Σ(log lᵢ)²/(2s²) on standardized inputs with s = 2 by default. Tests on the same data: it
bounds lengthscale runoffs (88–560 → 20–41) and makes the optimum unique across starts
(evidence spread ≤ 0.05) at a cost of 0.1–1.4 nats; it does not speed up the default fit.

## Decisions (2026-10-15)

1. User syntax stays `transform = [1 => log, 2 => Seasonal(...)]`. Inside, t stays **one raw
   row** in ambient space (`y`, `y0`, `yt`, outputs keep their row numbers). The encoder makes
   the features at the delay-reduction step, from raw t.
2. No delay on a Seasonal row. A scalar `d`/`τ` skips Seasonal rows (they get 1). A per-row
   `d > 1`, or a `reduce_delay` entry, on a Seasonal row throws: for a uniform clock the delayed
   pair is a rotation of the current pair, so it adds no information.
3. Numeric clock only. Docs show `Dates.value.(dates .- origin)` for dates.
4. `Seasonal(; period, harmonics = 1, increment = 1)`; one `harmonics` for all periods.
   Duplicate features are found by frequency, `isapprox(k₁/T₁, k₂/T₂; rtol = √eps(Float64))`
   (robust to the rounding of `365.25/12`); the duplicate is dropped with one `@warn`.
5. Seasonal rows are left out of the defaults of `propagate`, `decode` and `extend_phase`
   (`nothing` and `true`). Naming one there, or in `bound`, throws.
6. Forecast clock: `t_next = t_last + increment` per step, unless `yt` gives a finite value,
   which resets it; the increment continues from the reset. Resets are documented, not warned.
7. Exported name `Seasonal`; fields `period`, `harmonics`, `increment`.

## Implementation plan

Files: new `src/preproc/seasonal.jl` (spec + fitted model); edits in `preproc/transform.jl`,
`encoding/fit.jl`, `encoding/types.jl`, `propagation/fit.jl`, `decoding/fit.jl`,
`dynamics/{sciml,step,types}.jl`, `DelayDynamics.jl` (export), `docs/src/usage.md`.

**A. Types.** `Seasonal` (public spec; validates `period > 0`, finite, `harmonics ≥ 1`,
`increment > 0`). `SeasonalFeatures{T}` (fitted): angular frequencies `ω::Vector{T}`
(`2πk/Tⱼ`, deduplicated, ordered by period then k) and `increment::T`.
`MultivariateStats.predict(::SeasonalFeatures, X)` maps a 1×n block to `[cos.(ω t); sin.(ω t)]`
(2m×n; vector method too); `_reducer_outdim = 2m`. It sits in the `DelayReducer` of its row
as an ordinary reducer, so `_var_row_spans`, `PhaseReducer` pooling, `_predict_masked` (NaN
clock → NaN features) and `predict_step!` work unchanged. `reduce_phase` may pool the
features.

**B. Parsing.** `_fit_transf` parses `transform` values as `Union{Function, Seasonal}` and
splits them: function rows → `RowTransform` as now; Seasonal rows → identity there (no
monotone/inverse/edge checks). `bound` on a Seasonal row throws. `_fit_embedding` gets the
Seasonal rows before `_parse_delay` and applies rule 2. `_parse_reduce_delay` throws for a
Seasonal row named explicitly; the default `PCAReducer()` covers only `d > 1` rows already.
A fitted `RowTransform` passed back as `transform` (the `emb.encoder.transform` reuse path)
cannot carry Seasonal rows; that path keeps working for function rows only, and passing
`Propagator(emb, y)`/`Decoder(emb, y)` needs nothing new because they read the encoder.

**C. Standardization.** `std_data` is identity (mean 0, scale 1) on Seasonal rows, so the
features see raw t. `std_phase` scales the features as for any phase coordinate.

**D. Fit-time check.** `@warn` if the median of `diff(t)` (finite entries) is not
`≈ increment`, e.g. weekly rows with t in days and `increment = 1`. Resets do not trigger it
(median).

**E. Row selection.** `_vars_seasonal(enc)` (rows whose delay reducer is a
`SeasonalFeatures`). Default `propagate`/`decode` = all rows minus these; explicit inclusion
throws. `extend_phase = nothing/true` drops them from `_vars_reduced`; explicit inclusion
throws.

**F. Rollout.** `_vars_exogenous` leaves out Seasonal rows (no `yt` needed). In
`_shift_write_y!`, after the sampled rows and the bound clamp and before `_overlay_yt!`, write
`u.Y_buf[i, end] + increment` into each Seasonal row; the overlay then resets it where `yt` is
finite, and the next step continues from the buffer. The clock row has identity transform, so
u = raw t. A NaN clock in the last column of `y0` throws (no anchor). `PhaseDynamics` with
`filter_phase = false` would let a GP predict the features: throw in that case (v1).

**G. Tests** (`test/crosscutting/test_seasonal.jl`): exact features for one and several
periods and harmonics; duplicate drop + warn; rules 2 and 5 errors; spacing warning;
NaN clock in training; `Embedding` row layout/outdim; `predict(emb, y) == emb.z`;
rollout clock increments, `yt` reset then continue, no `yt` required; DataDynamics,
ExtendedDataDynamics, filtered PhaseDynamics; unfiltered PhaseDynamics throws; Float32.
Full `Pkg.test()`, formatter, docs build locally (no CI until 2026-11-05).

**H. Check on data (small, one process, BLAS threads 1).** Synthetic: seasonal signal with a
sawtooth season-week clock vs `Seasonal(period = 52.18)` — one fit each, compare evidence and
a 20-step forecast. Then flu (2025, d = 2..5) as in the d-sensitivity log, if cheap.

**I. Docs.** `Seasonal` docstring (contract + reset caveat + Dates recipe); one line in the
`transform` keyword docs of `_fit_embedding`; `usage.md` example.

## Plan review (2026-10-15)

Independent expert: APPROVE WITH CONDITIONS. All seven conditions adopted:
1. Seasonal rows are added to the `DelayReducer` even when `reduce_delay` builds nothing.
2. Only `Embedding` takes `Seasonal`; the shared `_fit_transf` throws on it.
3. `DataDynamics`/`ExtendedDataDynamics`/`PhaseDynamics` throw when propagated, extended
   or decoded rows include a clock row (e.g. a propagator fit on `emb.z` directly).
4. Aliasing on the increment grid: features are compared by folded frequency
   `min(a, 1 − a)`, `a = f·increment mod 1`; an alias (4/7 vs 3/7) is dropped with a
   `@warn`; folded 0 (constant) or ½ (sin ≡ 0) throws.
5. A scalar `bound` skips clock rows; a named one throws. Reusing `emb.encoder.transform`
   carries no Seasonal rows (documented).
6. `transform = Seasonal(...)` for every row, or a clock-only embedding, throws.
7. The `extend_phase` default removes clock rows before its emptiness check.
Optional items taken: Float64 `sincospi` of `mod(t, T)` (exact for large t in Float32);
spacing check on finite `diff(t)`; short-span warning; NaN clock in `y0`'s last column
throws when the initial state is built (z at the anchor is NaN, so `yt` cannot rescue it).
Not taken: dropping clock rows from `plot(sol)` defaults (a solution does not know its
clock rows; use `idxs`).

## Literature (read and verified, 2026-10-15)

Only papers read in full are cited here.

- **Stark (1999)**, Delay embeddings for forced systems I, *J. Nonlinear Sci.* 9, 255–332.
  Thm 3.1 (p. 264): from the forced variable alone, d ≥ 2(m+n)+1 embeds system and forcing.
  Thm 3.2 and §3.3 (pp. 265–266): with the forcing state y known independently, d ≥ 2m+1;
  the predictor takes y as a separate argument, φᵢ₊d = G_{yᵢ}(φᵢ, …, φᵢ₊d₋₁) — "we do not
  waste resources in trying to reconstruct the dynamics of g". Basis for clocks as exact,
  separate inputs. Caveat (§3.4, Thm 3.3, pp. 266–268): a rotation with sampling step /
  period rational of small denominator (q < d) breaks the hypotheses; only the q phases are
  reconstructed (same degeneracy as the constant / Nyquist alias checks). Says nothing about
  GPs, forecast error growth, or pooling.
- **Girard, Rasmussen, Quiñonero-Candela, Murray-Smith (2003)**, GP priors with uncertain
  inputs, NIPS 15. §4: iterated k-step forecasts treat lagged outputs as random inputs;
  ignoring their variance gives unrealistically small error bars (pH example, §4.1.2: L₃
  1980.2 naive vs 0.62 propagated). Eq. (7)/(9): input variance adds ∂μ/∂x Σₓ ∂μ/∂x to the
  output variance; eq. (14) is the Monte Carlo form our ensemble rollout uses.
- **Kocijan, Girard, Banko, Murray-Smith**, Dynamic systems identification with Gaussian
  processes (preprint version read; not the 2005 journal version). Eq. (10)–(11), Fig. 2:
  GP-NARX; output lags fed back as estimates, exogenous input u fed as given through its own
  delays. Fig. 6: GP variance grows away from training data.

Inference, not cited: a phase GP forecasting clock coordinates would add their error to the
forecast variance through eq. (9) of Girard et al. Untested: phase drift of a learned clock
in unfiltered rollouts. Pending: Deyle et al. (2016), PNAS (influenza drivers).
