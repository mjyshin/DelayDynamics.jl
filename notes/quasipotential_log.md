# Quasipotential dynamics — results and decision log

Dated record of results, decisions, and dropped ideas, oldest first. New entries go at the
end. The current method and the theory are in
[quasipotential_summary.md](quasipotential_summary.md); the forward plan is in
[quasipotential_plan.md](quasipotential_plan.md). Scripts and result tables are in
`experiments/quasipotential/`.

Errors are relative RMS errors against the exact field, on held-out stationary points,
unless stated otherwise.

## 2026-10-07 — Planning decisions

- **Source note corrected.** The pasted note mixed two decompositions. We use the exact
  potential–flux form `μ = 𝐃∇log ρ + ∇·𝐃 + J/ρ`, `∇·J = 0` (any noise level), not the
  small-noise Freidlin–Wentzell form. Errors in the note:
  1. `∇U·C = 0` alone does not keep `ρ` stationary; the condition is `∇·(ρC) = 0`.
  2. A pure gradient model with noise does not "freeze": it samples `ρ`, with no
     circulation. Without noise it freezes in the minima.
  3. Noise-free Lorenz has a fractal natural measure, so `−log ρ` exists only for a smoothed
     or noisy density.
  4. A "GP density estimator" is not a standard tool.
- **Notation.** The potential is `U(z)`; the drift is `μ(z)` (renamed from `b`); the backward
  drift is `μ̄`.
- **Aim.** Interpretability first: understand the system, a step toward interpretable ML
  forecasting. Stable rollouts and better forecasts later.
- **Scope.** Standalone experiment. The only input is `emb.z` from `Embedding(...)`. No
  `Decoder` or `Dynamics`. The drift fit is the phase delta propagator
  `Propagator(emb.z; prop_mode = DeltaMode(), Δt = 1)`.
- **Week covariate.** The flu week `w` is a raw passthrough row of `emb.z` (no reducer
  claims it). It resets to 1 every summer, in the trough. It has zero noise and a known
  drift, so its GP is discarded. Use `d = 1` for `w`.
- **Dimension.** PCA with `m̃ = 2` for the first experiments; limiting (Lorenz `x(t)` gives
  `m̃ > 2` at 90% variance).
- **No neural networks.** The Freidlin–Wentzell `U₀` comes from minimum action on the GP
  drift (CriticalTransitions.jl), not from a learned network. The orthogonal split alone is
  not unique (`U₀ = const`, `ℓ = μ` satisfies it).

## 2026-10-07 — Stage 1: the density route fails, time reversal works

Scripts `stage1.jl`, `stage1_score.jl`, `stage1_reversal.jl`; tables `results/stage1.tsv`,
`results/stage1_reversal.tsv`. Two 2-D systems with the exact flux `J/ρ = ωRz` (rotating
linear SDE; Stuart–Landau), `n = 500`, `Δt ∈ {0.12, 0.3, 0.6}` (`0.12` ≈ 52 samples per
rotation, like weekly flu data).

**The KDE score is the weak link.** Its error is 44–70%. With independent samples, a LOO
bandwidth, and only the central 95% of points, it is still 31–63%. Estimating the gradient of
a density from 500 points is too noisy. Scott's rule also over-smooths the ring (LOO picks
half its bandwidth). So the flux error with the density route is 30–70%.

**Time reversal removes the density estimate.** A stationary diffusion run backward has
drift `μ̄ = −μ + 2𝐃∇log ρ + 2∇·𝐃` (Haussmann & Pardoux 1986). Fit one phase delta
propagator on `z_t` and one on the reversed series:

    flux            J/ρ     = (μ − μ̄)/2        (the time-odd part of the drift)
    landscape term  𝐃∇log ρ = (μ + μ̄)/2 − ∇·𝐃   (the time-even part)

| system | Δt | flux, KDE | flux, reversal | landscape, reversal |
| --- | --- | --- | --- | --- |
| rotating OU | 0.12 | 0.70 | 0.33 | 0.29 |
| rotating OU | 0.3 | 0.51 | 0.25 | 0.17 |
| rotating OU | 0.6 | 0.69 | 0.52 | 0.13 |
| Stuart–Landau | 0.12 | 0.33 | 0.23 | 0.37 |
| Stuart–Landau | 0.3 | 0.30 | 0.15 | 0.53 |
| Stuart–Landau | 0.6 | 0.40 | 0.20 | 0.78 |

**Error sources.** Euler bias of the one-step chord: for the rotating SDE the flux shrinks
by `e^{−Δt}·sin(Δt)/Δt` (11.5% at 0.12, 27% at 0.3, 49% at 0.6; measured values match at 0.3
and 0.6), and `𝐃̂/D = (1 − e^{−2Δt})/(2Δt)` (measured exactly). The landscape term is almost
unbiased for that system. For stiff directions (Stuart–Landau radial rate 2), the landscape
bias grows fast with `Δt`. At `Δt = 0.12`, statistical noise from the short series
(`T = nΔt = 60`) is most of the error.

**Decision.** Time reversal replaces the density route. **Dropped with it:** the KDE
(`MixtureModel` of `MvNormal`s, Scott/LOO bandwidth, closed-form mean-shift score) and the
plan to extend it past `m̃ = 2` by kernel score matching. Time reversal works in any `m̃`.

## 2026-10-07 — Stage 1b: step bias against series length

Script `stage1b.jl`, table `results/stage1b.tsv` (2 seeds, averages below). Lags `[1, 2]`
forward and backward; `x` = Richardson extrapolation `2f₁ − f₂`.

| system | Δt | n | flux 1 | flux x | land 1 | land x | 𝐃 1 | 𝐃 x |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rotating OU | 0.12 | 250 | 0.36 | 0.42 | 0.22 | 0.34 | 0.12 | 0.15 |
| rotating OU | 0.12 | 500 | 0.35 | 0.39 | 0.34 | 0.49 | 0.15 | 0.15 |
| rotating OU | 0.12 | 1000 | 0.17 | 0.16 | 0.15 | 0.22 | 0.10 | 0.10 |
| rotating OU | 0.3 | 250 | 0.30 | 0.20 | 0.19 | 0.28 | 0.23 | 0.20 |
| rotating OU | 0.3 | 500 | 0.29 | 0.25 | 0.15 | 0.24 | 0.28 | 0.13 |
| rotating OU | 0.3 | 1000 | 0.24 | 0.15 | 0.13 | 0.18 | 0.27 | 0.14 |
| Stuart–Landau | 0.12 | 250 | 0.17 | 0.20 | 0.80 | 1.18 | 0.18 | 0.30 |
| Stuart–Landau | 0.12 | 500 | 0.22 | 0.22 | 0.60 | 0.75 | 0.12 | 0.13 |
| Stuart–Landau | 0.12 | 1000 | 0.16 | 0.16 | 0.38 | 0.42 | 0.13 | 0.19 |
| Stuart–Landau | 0.3 | 250 | 0.19 | 0.22 | 0.98 | 1.52 | 0.30 | 0.47 |
| Stuart–Landau | 0.3 | 500 | 0.14 | 0.14 | 0.48 | 0.44 | 0.26 | 0.26 |
| Stuart–Landau | 0.3 | 1000 | 0.12 | 0.12 | 0.40 | 0.35 | 0.26 | 0.23 |

- At the flu-like step (`Δt = 0.12`) the error is noise, not bias. Extrapolation never
  helps and often hurts. The error falls with the series length `T`.
- Extrapolation helps only for a coarse step on a long series (rotating OU, `Δt = 0.3`,
  `n = 1000`: flux 0.24 → 0.15, 𝐃 0.27 → 0.14).
- The flu data (~13 seasons) sits between `n = 500` and `n = 1000` here (~10 and ~20 loops):
  expect roughly 20–35% error in 2-D. Good for qualitative pictures, rough as numbers.
- The weakest part is a stiff non-linear pull (Stuart–Landau landscape ≈ 0.4 even at
  `n = 1000`).
- Seed-to-seed spread is large at `n ≤ 500` (for example landscape 0.12 vs 0.32).

**Decision.** Use the one-step (lag 1) fit for flu-like data. Use extrapolation only for a
coarse step and a long series.

## 2026-10-07 — Seasonal transport: ρ-weighted, not plain Helmholtz

For the forced linear SDE, the exact flux is `J/ρ = m′(w) + ωR(z̃ − m(w))`: the cloud moves
at `m′`, and the system rotates around the moving centre. A plain Helmholtz split of `J`
(curl-free + div-free) does not return `m′`, because `ρ·m′` is not curl-free.

**Decision.** Use the ρ-weighted split `J/ρ = ∇ψ + rest`, with `∇·(ρ∇ψ) = −∂_w ρ`: the
least-kinetic-energy (optimal transport) velocity of the moving landscape. Here `∇ψ = m′`
exactly. It needs no density: the data points at week `w` sample `ρ(z̃|w)`, so `∇ψ` is the
least-squares fit of a gradient field to the flux estimates at the data points (a GP on the
scalar `ψ(z̃, w)` with gradient observations). **Dropped:** the plain Helmholtz GP on
`Ĵ = ρ̂(…)`, and the per-week KDE `ρ̂(z, w)` with a bandwidth `h_w`.

## 2026-10-07 — Stage 1c: forced (seasonal) linear SDE

Script `stage1c.jl`, table `results/stage1c.tsv`. `dz̃ = −B(z̃ − c(w))dt + √(2D)dW`,
`B = I − 0.5R`, `D = 0.5`, `c(w) = (1.5 cos Ωw, 0)`, season `P = 52` steps at `Δt = 0.12`, and
the week `w = t mod P` as a raw third row of `z`. Exact: `ρ(z̃|w) = N(m(w), D·I)` (checked
by simulation), landscape pull `−(z̃ − m(w))`, flux `m′(w) + ωR(z̃ − m(w))`. About 75% of the
true flux is cloud transport `m′`. Time-reversal split on `z = (z̃, w)`, lag 1, `w`-row GP
discarded. Averages over 2 seeds:

| seasons | flux | flux, inner weeks | landscape |
| --- | --- | --- | --- |
| ~10 (`n = 500`) | 0.40 | 0.38 | 0.64 |
| ~19 (`n = 1000`) | 0.24 | 0.23 | 0.29 |

- The method works with the week as a raw row of `z`. No special handling beyond dropping
  the `w`-row GP.
- The error halves from ~10 to ~19 seasons. With ~13 flu seasons, expect about 30–35% for the
  flux and more for the landscape.
- The weeks next to the reset add little error (inner weeks = 10%–90% of the season).

## 2026-10-07 — Figures

`figures.jl` → `results/fig_fields.png` (truth vs estimate arrows on a grid near the data,
`Δt = 0.12`, `n = 1000`) and `results/fig_error.png` (error against loops/seasons).

- Where the data are dense, the estimate sits on the truth for both the flux and the
  landscape pull, in all three systems.
- **GP shrinkage in sparse regions.** The Stuart–Landau landscape pull is too weak away from
  the ring (outside it and near the centre). There the drift GP has few points and reverts
  to its prior mean, so the strong restoring pull is underestimated. This, not the time step,
  is why that panel has the largest error (0.47 on the grid). Expect the same at the edges
  of the flu cloud: the landscape there will look flatter than it is.
- The grid errors weight the sparse edges more than the held-out stationary points do, so
  they are a little larger than the tables.

## 2026-10-07 — Gradient-observation GP: no maintained package

Needed for `U` and `ψ`. Checked: Stheno.jl's differentiation example (finite differences,
1-D inputs only); KernelFunctions.jl issue #298 (open since 2021) and draft PR #508
("Introduce DiffPt", `k(DiffPt(x, partial = i), y) = Cov(∂ᵢZ(x), Z(y))` by AD on the base
kernel; a draft since 2023, last updated 2026-04, unreviewed); DifferentiableKernelFunctions.jl
(the PR's prototype, inactive since 2023). GPyTorch has `RBFKernelGrad` in Python and warns
that the gradient Gram matrix is ill-conditioned (keep a noise floor). CriticalTransitions.jl
(for Route B) is active (JuliaCon 2026).

**Decision.** Write it in the scripts to the `DiffPt` interface of PR #508 (AD on the base
kernel), so the official version can replace it if the PR merges. Named reason: no
maintained Julia package.

## 2026-10-07 — Write-ups restructured

The plan file had grown into a mix of plan and results, with stale sections. Split into
three files: the summary (current method and theory), the plan (forward only), and this log.
Older versions are in git history (up to commit `34283ff`).

## 2026-10-07 — Seasonality without special handling: a delay-embedded clock

Question: must the week be modelled explicitly (raw `w` row, its GP discarded, landscape
conditioned on `w`)? Or does the generic split recover the seasonality if the clock is just
another embedded variable?

Script `stage1c_clock.jl`, tables `results/stage1c_clock.tsv` (heteroscedastic noise) and
`results/stage1c_clock_homo.tsv` (`noise = Homoscedastic()`). The forced system of Stage 1c,
but the season enters as `cos(2πw/P)`, delay-embedded (`d = 4`) and reduced by its own
`reduce_delay` PCA to two rows, built with `Embedding(...)`. Those rows are one cos-like and
one sin-like component (|correlation| ≈ 0.98 with `cos θ`, `sin θ`; phase-shifted by the
PCA), and `std_phase` makes the clock about a circle. The generic split runs on all four
rows of `emb.z`; nothing is dropped.

| seasons | seed | flux | landscape, homosc. | landscape, heterosc. | Stage 1c raw `w` (mean) |
| --- | --- | --- | --- | --- | --- |
| ~10 | 1 | 0.46 | 0.39 | 3.43 | 0.64 |
| ~10 | 2 | 0.42 | 0.54 | 0.91 | 0.64 |
| ~19 | 1 | 0.18 | 0.21 | 0.33 | 0.29 |
| ~19 | 2 | 0.23 | 0.25 | 1.12 | 0.29 |

(flux columns are the homoscedastic run; the heteroscedastic flux was the same within 0.03)

- **The clock plane comes out as pure flux, unaided.** In every run: clock flux = the
  clock's velocity to ~10⁻⁷, clock noise ≈ 0 (ratio to the epidemic noise ≤ 10⁻⁹), and a
  clock landscape pull of exactly 6.0% of the speed. The 6.0% is the chord bias of a
  rotation: `(1 − cos δ)/δ ≈ δ/2` with `δ = 2π/52`. Not an estimation error.
- **The epidemic rows are as good as or better than Stage 1c** (homoscedastic).
- **Heteroscedastic noise broke the landscape.** Cause: the `∇·𝐃̂` term. The noise GPs
  overfit (some lengthscales 0.03–0.07 in z-scored units), and the derivative of an
  overfit noise field is large and spurious. Without the term, the heteroscedastic
  landscape errors were 0.38 and 0.54 (seed 1, 2 at ~10 seasons); the term itself was
  3.4× and 0.7× the size of the true pull. The true `𝐃` is constant here. More inputs (the
  clock adds a fourth) give the noise GP more room to overfit.

**Decisions.**

1. Seasonality needs no explicit model. Feed the clock as `cos(2πw/T)` (the season fraction,
   so week 53 fits), delay-embed it, reduce it with its own `reduce_delay` PCA, and leave it
   out of any `reduce_phase` group. Run the generic split on all rows. The season appears
   as a noise-free rotation in the clock plane, i.e. pure flux. The raw-`w` handling
   (dropping its GP) is no longer needed.
2. `U` still needs care in the clock directions: the cloud has no thickness there (`𝐃` is
   singular), so `U` exists only along the noisy rows at each clock phase, `U(z̃ | θ)`. Use
   `𝐃̂⁻¹` on the noisy rows only.
3. Do not trust `∇·𝐃̂` from a heteroscedastic noise GP by default. Choose between
   `Homoscedastic()` and a heteroscedastic noise model by evidence (marginal likelihood or
   LOO), and report the landscape with and without the `∇·𝐃̂` term.
4. Open: the earlier stages (1, 1b, 1c) used heteroscedastic noise with a constant true `𝐃`,
   so their landscape errors may be inflated by the same effect.

## 2026-10-07 — Noise model and the `∇·𝐃` term

Script `stage1_noise.jl`, tables `results/stage1_noise_test1.tsv`, `results/stage1_noise_test2.tsv`
(lag 1, `Δt = 0.12`, 2 seeds, averages).

**Test 1: true `𝐃` constant.** Stage 1–1c systems refit with `noise = Homoscedastic()`,
against the earlier heteroscedastic (`ImprovedMLHGP`) runs (different series, same settings):

| system | seasons | flux, homosc. | flux, heterosc. | land, homosc. | land, heterosc. |
| --- | --- | --- | --- | --- | --- |
| rotating OU | ~10 | 0.24 | 0.35 | 0.26 | 0.34 |
| rotating OU | ~20 | 0.21 | 0.17 | 0.16 | 0.15 |
| Stuart–Landau | ~10 | 0.21 | 0.22 | 0.59 | 0.60 |
| Stuart–Landau | ~20 | 0.13 | 0.16 | 0.48 | 0.38 |
| forced (raw `w`) | ~10 | 0.39 | 0.40 | 0.24 | 0.64 |
| forced (raw `w`) | ~20 | 0.27 | 0.24 | 0.28 | 0.29 |

The spurious `∇·𝐃̂` is an occasional failure (forced, ~10 seasons: 0.64 vs 0.24; the clock
run's 3.43), not a uniform bias. Most cells agree within the seed spread; one goes the
other way (Stuart–Landau, ~20 seasons).

**Test 2: true `𝐃` varies.** A system built from a known answer: `ρ = N(0, I)`,
`𝐃 = d(z)·I`, `d(z) = 0.25(1 + |z|²)`, flux `ωRz`, so `μ = −d(z)z + ∇d + ωRz` (sample
variance of `z` 1.03–1.08 at `n = 1000`, as expected).

| noise | n | flux | land | land, no `∇·𝐃̂` | `𝐃` | `∇·𝐃` |
| --- | --- | --- | --- | --- | --- | --- |
| Homoscedastic | 500 | 0.36 | 0.54 | 0.54 | 0.53 | 1.00 |
| Homoscedastic | 1000 | 0.29 | 0.52 | 0.52 | 0.57 | 1.00 |
| ImprovedMLHGP | 500 | 0.38 | 0.51 | 0.56 | 0.32 | 0.72 |
| ImprovedMLHGP | 1000 | 0.29 | 0.47 | 0.55 | 0.34 | 0.63 |

- The heteroscedastic model gets the level of `𝐃` about right (0.33 vs 0.55), and its
  `∇·𝐃̂` term helps the landscape a little, though the derivative stays rough (0.6–0.7).
- A constant `𝐃̂` does not improve with more data (a model bias).
- The flux does not depend on the noise model.

**Decisions.**

1. Choose the noise model per data set: heteroscedastic when the noise varies (flu noise
   grows with incidence), constant otherwise. Report the landscape with and without the
   `∇·𝐃̂` term; a large difference flags an overfit noise GP.
2. For `U` (Stage 1d), avoid the derivative of the noise GP. For a scalar `𝐃 = d·I`, the even
   drift is `(μ + μ̄)/2 = d∇log ρ + ∇d = d∇log(dρ)`. So fit `U_eff = −log(dρ)` from
   `(μ̂ + μ̄)/(2d̂)` with the gradient-observation GP, then `Û = U_eff + log d̂`. This uses `d̂`
   but not `∇d̂`. Test it against the `∇·𝐃̂` route in Stage 1d, on this varying-noise system.

## 2026-10-07 — Stage 1d: `U` and `ψ` by a gradient-observation GP

Tool `gradgp.jl`: a scalar GP observed through its gradient along chosen input coordinates,
to the `DiffPt` interface of KernelFunctions.jl PR #508. Closed-form σ²·SE-ARD derivative
covariances, checked against ForwardDiff on the base kernel (max difference 9×10⁻¹⁶).
Hyperparameters by Nelder–Mead on the marginal likelihood. Synthetic check
(`f = sin x₁ + ½x₂²`, noisy gradients at 300 points): `f` recovered to 0.9% up to a
constant, noise 0.051 (true 0.05).

Script `stage1d.jl`, tables `results/stage1d.tsv`, `results/stage1d_cases_1_3.tsv` (rerun of
cases 1 and 3 with the two fixes below). One seed, `n = 1000`, `Δt = 0.12`, 400 data points
for each gradient GP. `U` errors are up to a constant (per week for the forced system).

| system | noise | `U` (a) | `U` (b) | pull raw | pull from `Û` | leftover curl | `∇ψ̂` | circulation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rotating OU | homosc. | 0.21 | 0.21 | 0.15 | 0.15 | 0.02 | 0.006 (true 0) | 0.14 |
| Stuart–Landau | homosc. | 0.44 | 0.43 | 0.32 | 0.31 | 0.07 | 0.04 (true 0) | 0.14 |
| forced (raw `w`) | homosc. | 0.70 | 0.73 | 0.48 | 0.48 | 0.05 | 0.31 (vs `m′`) | 0.48 |
| varying noise | heterosc. | 0.30 | 0.29 | 0.60 | 0.71 | 0.11 | 0.15 (true 0) | 0.26 |

(`∇ψ̂` and circulation for OU and forced use `ψ` lengthscales fixed to `U`'s; the other two rows
are free-lengthscale fits)

- **`U` is recovered.** Figure `results/fig_U.png` (`figures_U.jl`): the Stuart–Landau ring
  valley, central bump and walls, and the forced system's moving well at week 13, are all
  in the right place. The walls are too low (about 8 vs 13 for Stuart–Landau): the edge
  shrinkage again.
- **Route (b) (no slope of the noise GP) is as good as route (a)**, slightly better with
  varying noise (0.29 vs 0.30). Prefer it: it avoids the fragile `∇·𝐃̂`.
- **The gradient fit does not denoise the pull.** The leftover curl is small (2–11%): the
  time-even drift is already almost a pure gradient, so there is little curl noise to
  remove. With varying noise, `−𝐃̂∇Û` is worse than the raw pull (0.71 vs 0.60): multiplying
  by `𝐃̂` again adds its error.
- **`U(z̃ | w)` is fixed only up to a constant per week.** The gradient is observed only along
  `z̃`, so nothing ties the weeks' constants together; the first metric (one global constant)
  gave a meaningless 3.79. The truth has the same freedom.
- **`ψ` needs fixed lengthscales.** With free lengthscales, the marginal likelihood chose
  short ones on the rotating OU and passed 26% of a pure rotation off as a wiggly gradient
  (true transport 0), which doubled the circulation error (0.30). With `ψ`'s lengthscales
  fixed to `U`'s: 0.6% and 0.14. On the forced system the free fit already had `U`-like
  lengthscales, so no change; `∇ψ̂` points along `m′` but is too short at the edges.
- **Forced `U` is the weak case (0.70):** in this seed the raw pull itself is poor (0.48,
  against 0.24–0.28 in earlier seeds), and each week slice has few points.

**Decisions.** Use route (b) for `U`. Fit `ψ` with `U`'s lengthscales. Report `U(z̃ | w)`
per week, each with its own zero. Stage 1d gate: passed for the valley structure and the
direction of transport; magnitudes at the edges are too small (shrinkage).

## 2026-10-07 — Stage 2 (Lorenz): flux is robust; the landscape was a chord artifact

Script `stage2_lorenz.jl`, tables `results/stage2_lorenz*.tsv`, figures
`results/fig_lorenz_het_s1.png`, `results/fig_lorenz_het_s1_fine_chord.png`
(`figures_lorenz.jl`). Stochastic Lorenz (σ = 10, ρ = 28, β = 8/3, additive noise `s = 1`),
observed through `x(t)`, `Embedding(x, 8, τ; PCAReducer(pratio = 0.9))` → `m̃ = 3`
(4 at 95%, 5 at 99%). `n = 1000`. `U` by route (b). No exact answer in `z`, so diagnostics.

| run | Δt (per loop) | flux share | even share | curl | `Û` spread (sd) | lag-1 acf | var ratio (14) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| heterosc., seed 1 | 0.05 (~15) | 0.96 | 0.046 | 0.25 | 112 | −0.01, −0.53, 0.58 | 1.8, 0.5, 2.7 |
| heterosc., seed 2 | 0.05 (~15) | 0.96 | 0.047 | 0.23 | — | 0.33, −0.46, 0.60 | — |
| homosc., seed 1 | 0.05 (~15) | 0.96 | 0.045 | 0.25 | — | −0.15, −0.53, 0.51 | — |
| + obs. noise 0.15 | 0.05 (~15) | 0.92 | 0.078 | 0.30 | — | −0.69, −0.82, −0.42 | — |
| short window `d = 4, τ = 1` (`m̃ = 2`) | 0.05 (~15) | 0.81 | 0.098 | 0.40 | 142 | 0.34, 0.52 | 2.1, 2.5 |
| chord-corrected | 0.05 (~15) | 0.96 | 0.0095 | 0.19 | 25 | as seed 1 | as seed 1 |
| fine | 0.01 (~75) | 0.998 | 0.0019 | 0.20 | 34 | 0.12, −0.06, 0.44 | 2.5, 0.8, 5.3 |
| fine, chord-corrected | 0.01 (~75) | 0.998 | 0.00016 | 0.29 | **0.90** | as fine | as fine |

(even share = mean |even drift|² / mean |μ̂|²; curl = leftover curl of the `U` fit; var ratio
= Var(sum of 14 residuals) / (14 · one-step variance), 1 for white noise)

- **Flux dominates and is robust.** 96–99.8% of the drift is flux in every run; Lorenz is
  far from equilibrium. `∇ψ̂ ≈ 0` (no season) whenever `U`'s lengthscales are sensible.
- **`Û` without correction was a chord artifact.** The even drift equals the chord bias of
  sampling a curved path: `|even|/|μ| = √0.046 = 0.21 = δ/2` with `δ = 2π/15`, and 0.044 vs
  `δ/2 = 0.042` at `Δt = 0.01`. Divided by a small `d̂`, it gave a `Û` spread of ~100 over the
  data — impossible for `−log ρ` at points sampled from `ρ`.
- **Chord correction.** The Itô–Taylor expansion gives both one-step means an extra
  `+(Δt/2)(μ·∇)μ` (the acceleration along the path), which lands in the even part. Subtract
  it, using the Jacobian of the drift GP (AD). At ~15 samples per loop: spread 112 → 25. At
  ~75 samples per loop: spread 34 → **0.90**, a sane scale. For the clock it cancels the 6%
  to leading order.
- **Lorenz has almost no landscape** at this noise level (even share 0.016% after
  correction). The remaining `Û` is O(1) but jittery (tiny lengthscales, curl 29%): at the
  limit of what ~13 loops can support.
- **Delay coordinates have memory.** Residual autocorrelation and variance ratios up to 5,
  from overlapping windows. A shorter window does not fix it: with `m̃ = 2` the attractor is
  not unfolded, and the memory returns because `z` no longer fixes the state.
- **Observation noise shows up as false landscape** (even share 4.6% → 7.8%, strongly
  negative lag-1 acf): its bounce-back is time-symmetric. Matters for flu (reporting noise).
- `Û` shape was reproducible before correction (correlation 0.95 across noise models, 0.90
  across data sets), but that shape was mostly the artifact.

**Decisions.**

1. Make the chord correction standard for the even part (and so for `U`).
2. The landscape needs enough samples per loop: the raw chord bias is `δ/2` of the speed, so
   it swamps the true even drift when the system is mostly flux. Flu has 52 steps per
   season (`δ/2 ≈ 6%`).
3. Treat Lorenz as a flux-only case. Move to synthetic SIRS, which has a real restoring pull
   (the epidemic burns out) and the flu sampling (52 per season).
4. Open: the delay-coordinate memory (variance ratios 2–5) may still bias `𝐃̂` and so the
   scale of `U` by a factor of a few. Not resolved.

## 2026-10-07 — Chord correction per direction; Stage 1 rerun

The Lorenz correction used the forward drift only. In general each direction has its own
second-order term: forward `(Δt/2)(μ·∇)μ`, backward `(Δt/2)(μ̄·∇)μ̄`. So each fitted drift is
corrected with its own Jacobian before the split (`drift_corrected` in `stage1.jl`). This also
removes the flux's `O(Δt)` bias: for the rotating OU the leftover is
`(Δt/4)(B² − Bᵀ²)z = −Δt·ωRz`, the leading term of the measured `e^{−Δt} sin Δt / Δt`. For
Lorenz (`μ̄ ≈ −μ`) nothing changes.

Script `stage1_chord.jl`, table `results/stage1_chord.tsv` (`n = 1000`, `Δt = 0.12`, 2 seeds,
averages):

| system | flux raw | flux corrected | land raw | land corrected |
| --- | --- | --- | --- | --- |
| rotating OU | 0.25 | 0.19 | 0.12 | 0.13 |
| Stuart–Landau | 0.17 | 0.16 | 0.42 | 0.39 |
| forced (raw `w`) | 0.27 | 0.27 | 0.25 | 0.25 |
| varying noise | 0.22 | 0.24 | 0.47 | 0.45 |

At 52 steps per loop the correction is neutral to slightly helpful (clearest: the rotating
OU flux, the case with the largest true step bias). It is essential where sampling is coarse
relative to the motion (Lorenz; the SIRS clock: chord-corrected even part 0.04% of speed vs
6% raw). **Decision:** on by default. With raw `w`, the `w` row's known velocity (1) must be
passed, since the Jacobian is over all inputs.

## 2026-10-07 — Stage 2: synthetic seasonally forced SIRS

Model `sirs.jl` (weeks): `β(t) = β₀(1 + a cos(2πt/52))`, `R₀ = 1.6`, infectious ≈ 4 days,
immunity ≈ 1.5 years, imports `ϵ = 10⁻⁵`, environmental noise `σ = 0.3` on transmission;
simulated in `(S, log I)`. Observed `y = βSI` (incidence rate), used as `log y`. One epidemic
per year; peak sizes vary ~15-fold, attack 2–54%. Embedding: `log y` (`d = 6`, PCA to 90% →
2 rows) and the clock `cos(2πθ)` (`d = 4`, its own PCA → 2 rows). Heteroscedastic noise;
chord-corrected drifts; `U` by route (b) with slope noise `∝ 1/d̂`; `ψ` with `U`'s
lengthscales. Scripts `stage2_sirs.jl`, `figures_sirs.jl`; tables `results/stage2_sirs.tsv`;
figures `results/fig_sirs_<tag>.png`.

Fixes needed on the way (in `gradgp.jl`):

- **Per-point slope noise.** `d̂` varies ~100–200-fold over the cloud, so the slopes
  `−g/d̂` span 0.1–245. With equal weights the gradient GP called everything noise and went
  flat (leftover curl 1.0). Slope error `∝ 1/√d̂` (drift error `∝ √d̂`, divided by `d̂`), so
  the noise variance is now `∝ 1/d̂ᵢ` (option `noise_scale`).
- **Bounded lengthscales with restarts.** A single Nelder–Mead start landed at lengthscales
  `[9210, 0.004, …]`. Now bounded to 0.05–50× each input's spread, with three restarts.
  Some lengthscales still sit at the lower bound (the data push toward fine structure).

Results (`n` = 13 or 26 seasons, 2 seeds):

| run | pull | transport (`ψ` fit) | circulation (`ψ` fit) | transport (robust) | circulation (robust) | `Û` sd in week | of which `U_eff` / `log d̂` | size vs `Û` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| seed 1, 13 | 0.09 | 0.39 | 0.53 | 0.34 | 0.60 | 0.75 | 0.17 / 0.71 | +0.65 |
| seed 2, 13 | 0.05 | 0.89 | 0.06 | 0.36 | 0.60 | 1.21 | 0.99 / 0.61 | +0.69 |
| seed 1, 26 | 0.10 | 0.48 | 0.43 | 0.37 | 0.54 | 1.66 | 1.47 / 0.60 | +0.68 |
| seed 2, 26 | 0.07 | 0.83 | 0.09 | 0.38 | 0.56 | 1.34 | 1.13 / 0.55 | +0.67 |

(robust columns from `figures_sirs.jl`, whose landscape-pull shares are 0.04–0.09; "size vs
`Û`" = correlation of a season's mean `Û` anomaly with its log attack)

- **Clock clean in every run:** flux error 0.7%, chord-corrected even part 0.04% of the
  speed, noise ≈ 0.
- **Little memory**, unlike Lorenz: lag-1 autocorrelation 0.2–0.5, variance ratio ≈ 1. The
  6-week window is short against the 52-week season.
- **Landscape pull is small:** 4–10% of the epidemic drift.
- **The `ψ`-based transport/circulation split is unstable** (6–53% circulation by seed, not
  helped by more data): `ψ`'s smoothness is borrowed from `U`'s lengthscales, which vary.
- **Robust transport.** Within a week slice, circulation satisfies `∇·(ρw) = 0`, which forces
  `𝔼[w | θ] = 0`. So the mean flux in each week, `𝔼[v | θ]`, is pure transport: the velocity of
  the cloud's centre, `d/dt 𝔼[z̃ | θ]`. No `ψ` fit needed; changes of the cloud's shape count as
  circulation. Stable across all runs (transport 34–38%, circulation 54–60%). Data check:
  `𝔼[v̂ | θ]` against the week-to-week movement of the mean of `z̃` agrees in shape (relative
  error 0.37–0.60; about 8 sampled points per week make both sides noisy).
- **Through the season** (figure): the landscape pull is largest in the trough and
  pre-season (up to ~45% around week 10), transport dominates onset and peak (weeks 15–35,
  ~40–50%), and circulation dominates the decline (weeks 38–50, ~70%).
- **Larger seasons sit higher on the landscape** (+0.65 to +0.69 in all four runs): they
  are less typical than average for their weeks.
- **`Û` within a week is driven partly by the noise level** (`log d̂`): in the 13-season seed-1
  run, almost entirely (0.71 vs 0.17). The model's transmission noise `σβS` varies strongly
  through the season, so where the noise is strong the system spends less time.

**Decisions.** Use the robust (mean-flux) transport for the seasonal story; keep `ψ` only as
an optional refinement for shape changes. Next: the flu data.

## 2026-10-07 — Stage 2 on the user's SIRS simulation

Source: the user's notebook `phase-predict/src/sirs/sirs copy.ipynb`, copied into
`user_sirs.jl` (same model and defaults). It is a **deterministic** SIRS ODE (`Rodas5`), driven
by a smooth GP shock `η(t)` on `R₀(t)` (Matern-5/2, lengthscale 6.5 weeks, `σ = 0.05`), with iid
**observation** noise on `log y` (5% of its sd), weekly, 10 seasons after a 10-season burn-in.
The week `w` resets at the minimum of `R₀` (the trough). Embedding as in the user's pipeline:
`[log y; cos(2π(w − 1)/52)]`, each with its own `reduce_delay` PCA. Script `stage2_user.jl`;
tables `results/stage2_user*.tsv`; figures `results/fig_sirs_user_*.png`.

This system breaks the method's main assumption: its random part is a slow hidden driver
(memory ~6.5 weeks) plus measurement noise, not white-noise kicks.

| run | seasons | obs. noise | `d` (log y) | pull | transport | circulation | transport check | lag-1 acf | var ratio | `Û` sd in week | size vs `Û` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R1 | 10 | 0.05 | 2 | 0.88 | 0.10 | 0.03 | 0.30 | −0.09, −0.11 | 1.3, 1.3 | 4.0 | −0.25 |
| R2 | 10 | 0.05 | 6 | 0.005 | 0.89 | 0.10 | 0.08 | 0.01, 0.25 | 0.7, 1.1 | 1.4 | +0.29 |
| R3 | 10 | 0 | 2 | 0.001 | 0.89 | 0.11 | 0.08 | 0.79, 0.79 | 2.6, 2.6 | 2.0 | +0.88 |
| R4 | 30 | 0.05 | 2 | 0.88 | 0.09 | 0.03 | 0.26 | −0.05, −0.06 | 1.5, 1.5 | 4.8 | +0.12 |

(shares are the robust split; clock clean in every run: flux error 0.7%, even 0.04%)

- **The 88% "landscape" with `d = 2` is observation noise.** It vanishes without the noise
  (R3) or with a 6-week window (R2), whose PCA averages it out. In the trough weeks the true
  motion is tiny, so the noise's time-symmetric bounce-back is all the split sees (figure
  `user_d2`: pull ≈ 100% in weeks 0–18 and 45–52, `Û` jumping by ±20). More data (R4) does not
  remove it: it is a bias, not noise.
- **The real decomposition** (R2, R3, which agree): ~89% seasonal transport, ~10%
  circulation, essentially no landscape pull. The season carries the epidemic around; there
  are no random kicks for a restoring pull to balance. The transport check is the cleanest
  so far (0.08).
- **Memory.** Without observation noise the one-step residuals have lag-1 autocorrelation
  0.79 and variance ratio 2.6: the slow driver. With observation noise, its negative bounce
  nearly cancels this, so the series *looks* close to Markov (R1) when it is not.
- **`U` is not interpretable here.** Its spread depends on the window (4.0 at `d = 2`, 1.4 at
  `d = 6`), the leftover curl reaches 58% (R3), and the season-size relation flips sign
  between runs and vanishes with more data (R4: +0.12). With a slow driver instead of white
  noise, `U = −log ρ` has no link to the even drift.

**Decisions.**

1. For the user's pipeline: the `d = 2` window lets observation noise dominate the trough.
   For this analysis use `d ≈ 6` (or handle measurement noise explicitly).
2. Report flux, seasonal transport, and circulation for this kind of data; do not report `U`
   when the residual diagnostics show memory (lag-1 acf or variance ratio far from 0 and 1).
3. A check worth adding to every run: the residual diagnostics **with** a noise-free control
   when one is available, because observation noise can mask memory.

## 2026-10-07 — The user's simulation without the week (incidence only)

`stage2_user.jl` runs 5–7: the same 10 seasons with observation noise, `log y` alone
(`d = 6` and `d = 12`), and the clock run again (`d = 6`) for reference. The true week is used
only to *report* (slice by week), never as an input. "Phase in `z`" = R² of a linear fit of
`(cos θ, sin θ)` on `z`.

| run | phase in `z` (cos / sin) | pull | transport* | circulation* | lag-1 acf | var ratio | curl |
| --- | --- | --- | --- | --- | --- | --- | --- |
| with clock, `d = 6` | 1.00 / 1.00 | 0.005 | 0.89 | 0.10 | 0.01, 0.25 | 0.65, 1.13 | 0.24 |
| incidence only, `d = 6` | 0.67 / 0.48 | 0.004 | 0.85 | 0.15 | 0.11, 0.38 | 0.93, 1.65 | 0.53 |
| incidence only, `d = 12` | 0.63 / 0.65 | 0.001 | 0.86 | 0.14 | 0.55, 0.82 | 2.7, 3.9 | 0.50 |

(*sliced by the true week)

- **The flux still carries the season.** Without the clock, the incidence embedding holds
  about half to two-thirds of the phase (linearly), and the split, read by the true week, is
  almost unchanged (85/15 vs 89/10). The seasonal loop appears as time-odd motion either way.
- **The missing phase shows up as memory.** Residual autocorrelation and variance ratios rise
  (most with the longer window), and the leftover curl doubles. The part of the phase the
  embedding cannot see (mostly in the quiet trough, where every week looks alike) acts as a
  hidden variable.
- **Without the clock, "transport" is not something the method can name by itself**: it
  needs the phase to slice by. From the method's own point of view, the season is part of
  one autonomous circulation.

## 2026-10-07 — Assessment: utility and priorities

**Established (validated on known answers):** the time-reversal split of a learned drift into
flux (time-odd) and even parts; seasonal transport as the mean flux per week
`𝔼[v | θ]`, with a data check; diagnostics that flag when stronger claims fail (residual memory,
clock check, leftover curl, noise-free control).

**Weak:** the potential `U` (needs Markov coordinates with white kicks, fine sampling, low
measurement noise — plausibly all violated by epidemic data; on the user's simulation the
landscape is ≈ 0 and `U` is not interpretable). In every epidemic test the landscape is
0–10% of the motion: the useful product is a flux/irreversibility analysis, not a
quasipotential.

**Forecasting implications:**

- **Residual memory → too-narrow intervals.** The propagator samples step noise
  independently, but residuals are correlated (lag-1 acf 0.79, variance ratio 2.6 on the
  user's noise-free simulation; ratios up to 5 on Lorenz). A variance ratio of 2.6 means the
  true 6-step spread is ~2.6× (in variance) what independent sampling gives. Likely cause of
  the documented Lorenz coverage gap (`docs/src/coupled_noise.md`, 0.86–0.88). Candidate fix:
  correlated (for example AR(1)) residual sampling in rollouts, or horizon-wise calibration
  by the variance ratio. Testable on the user's simulation, where the truth is known.
- Feeding the phase matters (without it, the missing phase acts as hidden memory).
- No forecasting gain expected from: the chord correction (rollouts use the one-step map as
  is), a structural model with stationary law `ρ̂` (the landscape is small; the 2026-10-03
  study found landscape constraints hurt coverage in unusual seasons), or the backward model.

**Other propagators.** The split needs a one-step conditional mean in some state space:
phase value propagator → `(f̂(z) − z)/Δt` (trivial); data propagators (the user's default)
→ the implied phase drift (shift the window, append the predicted `y`, re-encode; linear for
PCA up to the dropped components), or work in delay space (shifted coordinates are noise-free,
like the clock). Not built.

**Recommendation.** (1) Next: test memory-aware residual sampling for forecast coverage.
(2) Keep the flux/transport/circulation split as a low-cost interpretation tool (possible
paper section). (3) Deprioritise `U`, the structural model, and the Freidlin–Wentzell route.
(4) Time-box: the coverage test, plus the data-propagator version of the split if the
interpretation figure is wanted for the user's actual model.

