# Quasipotential (landscape + flux) dynamics in phase space — plan

Status: Stage 1 (autonomous systems) done 2026-10-07. This branch may not merge.
Overview of the idea and the estimators: [quasipotential_summary.md](quasipotential_summary.md).
Notation: `μ` is the drift (renamed from `b`), `μ̄` the backward drift.

## 1. Idea

Learn the phase-space dynamics of `z(t)` as a drift with two parts:

- a **landscape** part, set by the stationary density `ρ(z)` of the phase-space cloud;
- a **flux** (circulation) part, which moves trajectories around the cloud without changing
  `ρ`.

A model built this way has `ρ` as its stationary law by construction. Long rollouts then stay
on the cloud, and the potential `U(z) = −log ρ(z)` and the flux field give a picture of the
attractor that we can interpret. This plan calls the potential `U(z)` everywhere.

The main purpose is **understanding the system**, not only forecasting it. The
decomposition tells which part of the motion is a pull toward typical states, which part is
seasonal forcing, and which part is intrinsic circulation. This is a step toward
interpretable ML forecasting. Better rollouts and forecasts are later aims (Stage 0).

**Scope (2026-10-07).** This is a standalone experiment. Its only input is the output of
`Embedding(...)`: the series `z_t = emb.z` (`m × n`). For seasonal data, the week `w_t` is
already a raw row of `emb.z` when it is left out of the reducers (the encoder passes it
through). Section 2b explains how that row is handled. It does not use `Decoder` or `Dynamics`, and it does not try to fit the package framework.
It does use the phase propagator for the drift fit (Section 1b).

## 1a. Stage 1 result (2026-10-07): use time reversal, not a density estimate

Scripts and tables: `experiments/quasipotential/` (`stage1*.jl`, `results/*.tsv`). Two 2-D
systems with the exact flux `J/ρ = ωRz` (rotating linear SDE; Stuart–Landau), `n = 500`,
`Δt ∈ {0.12, 0.3, 0.6}` (`0.12` ≈ 52 samples per rotation, like weekly flu data).

**The KDE score is the weak link.** Its error is 44–70%. With independent samples, a LOO
bandwidth, and only the central 95% of points, it is still 31–63%. Estimating the gradient of
a density from 500 points is too noisy. Scott's rule also over-smooths the ring (LOO picks
half its bandwidth). So the Route A flux error is 30–70%.

**Time reversal removes the density estimate.** A stationary diffusion run backward has
drift `μ̄ = −μ + 2𝐃∇log ρ + 2∇·𝐃` (Haussmann & Pardoux 1986). Fit one phase delta
propagator on `z_t` and one on the reversed series:

    flux            J/ρ     = (μ − μ̄)/2        (the time-odd part of the drift)
    landscape term  𝐃∇log ρ = (μ + μ̄)/2 − ∇·𝐃   (the time-even part)

Both are GP regressions on the series. No KDE is needed, so this works in any `m̃`.

| system | Δt | flux, KDE | flux, reversal | landscape, reversal |
| --- | --- | --- | --- | --- |
| rotating OU | 0.12 | 0.70 | 0.33 | 0.29 |
| rotating OU | 0.3 | 0.51 | 0.25 | 0.17 |
| rotating OU | 0.6 | 0.69 | 0.52 | 0.13 |
| Stuart–Landau | 0.12 | 0.33 | 0.23 | 0.37 |
| Stuart–Landau | 0.3 | 0.30 | 0.15 | 0.53 |
| Stuart–Landau | 0.6 | 0.40 | 0.20 | 0.78 |

(relative RMS error against the exact field, 500 held-out stationary points)

**Error sources.** Euler bias of the one-step chord: for the rotating SDE the flux shrinks
by `e^{−Δt}·sin(Δt)/Δt` (11.5% at 0.12, 27% at 0.3, 49% at 0.6; measured values match at 0.3
and 0.6), and `𝐃̂/D = (1 − e^{−2Δt})/(2Δt)` (measured exactly). The landscape term is almost
unbiased for that system. For stiff directions (Stuart–Landau radial rate 2), the landscape
bias grows fast with `Δt`. At `Δt = 0.12`, statistical noise from the short series
(`T = nΔt = 60`) is most of the error.

**Then `U` itself, by GP.** `−∇U = ∇log ρ = 𝐃̂⁻¹[(μ̂ + μ̄)/2 − ∇·𝐃̂]` is a gradient
observation. A GP prior on the scalar `U` with gradient observations is a linear-Gaussian
model, so exact GP regression gives `U` (a curl-free GP; Berlinghieri et al. 2023). The KDE
stays only as a cross-check picture in 2-D.

**Next.** (1)–(3) done (Stages 1b, 1c below). (4) `U` and `ψ` by a gradient-observation GP.

### Stage 1b (2026-10-07): step bias against series length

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

**Decision:** use the one-step (lag 1) fit for flu-like data. Use extrapolation only for a
coarse step and a long series.

### Stage 1c (2026-10-07): forced (seasonal) linear SDE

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

### Figures (2026-10-07)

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

### Gradient-observation GP: no maintained package (2026-10-07)

Needed for `U` and `ψ`. Checked: Stheno.jl's differentiation example (finite differences,
1-D inputs only); KernelFunctions.jl issue #298 (open since 2021) and draft PR #508 ("Introduce
DiffPt", `k(DiffPt(x, partial = i), y) = Cov(∂ᵢZ(x), Z(y))` by AD on the base kernel; a draft
since 2023, last updated 2026-04, unreviewed); DifferentiableKernelFunctions.jl (the PR's
prototype, inactive since 2023). GPyTorch has `RBFKernelGrad` in Python and warns that the
gradient Gram matrix is ill-conditioned (keep a noise floor). **Decision:** write it in the
scripts to the `DiffPt` interface of PR #508 (AD on the base kernel), so the official version
can replace it if the PR merges. Named reason: no maintained Julia package.

### Change for seasonal data: ρ-weighted transport, not plain Helmholtz

For the forced linear SDE, the exact flux is `J/ρ = m′(w) + ωR(z̃ − m(w))`: the cloud moves
at `m′`, and the system rotates around the moving centre. A plain Helmholtz split of `J`
(Section 2b) does not return `m′`, because `ρ·m′` is not curl-free. Use the ρ-weighted
split instead: `J/ρ = ∇ψ + rest`, with `∇·(ρ∇ψ) = −∂_w ρ`. This is the least-kinetic-energy
(optimal transport) velocity of the moving landscape, and here `∇ψ = m′` exactly. It needs no
density. The data points at week `w` sample `ρ(z̃|w)`, so `∇ψ` is the least-squares fit of
a gradient field to the flux estimates at the data points: a GP on the scalar `ψ(z̃, w)` with
gradient observations, the same tool as for `U`. Check: for an autonomous system, `∇ψ ≈ 0`.

## 1b. Two routes from `z_t` to a quasipotential

Both routes start the same way: regress the increments `Δz_t` on `z_t` with a GP. This is
exactly the phase delta propagator with one lag:
`Propagator(emb.z; prop_mode = DeltaMode(), Δt = 1)`. Its GP mean is `μ̂·Δt` (drift). Its
heteroscedastic noise variance is `2𝐃̂·Δt` (diffusion). With `correlate = ResidualCopula()`,
the copula gives the off-diagonal entries of `𝐃̂`. The propagator also fits a GP to the `w`
row. Discard that GP, and use the known drift of `w` (Section 2b).

What comes from where: the cloud of points (no time order) gives `ρ̂` and `U`. The
consecutive pairs (time order) give `μ̂` and `𝐃̂`. The flux is the difference, by arithmetic. Then:

**Route A — landscape + flux, at the actual noise level** (Section 2). Estimate the density
`ρ̂` of the cloud, set `U = −log ρ̂`, and get the flux as the rest of the drift:
`Ĵ/ρ̂ = μ̂ − 𝐃̂∇log ρ̂ − ∇·𝐃̂`. Exact for any noise level. It needs a density estimate, which
needs much data when `m > 2`.

**Route B — Freidlin–Wentzell quasipotential `U₀`, from the drift only.** Use the convention
`dz = μ dt + √(2ϵ) dW`, so `ρ ≈ exp(−U₀/ϵ)` as `ϵ → 0`. Then `μ = −∇U₀ + ℓ` with `∇U₀·ℓ = 0`.
This is the same as the Hamilton–Jacobi equation `|∇U₀|² + μ·∇U₀ = 0`.

Do **not** fit `U₀` from the split alone. The split is not unique: `U₀ = const` with
`ℓ = μ` meets both conditions exactly. `U₀` is defined by minimum action. It is the least
action `S = ¼∫|ż − μ|²_{𝐃⁻¹} dt` over noise paths from the attractor to `z`. So `U₀` follows
from the GP drift `μ̂` by an optimization over paths, with no second learned model (no neural
network). Use the minimum-action / geometric-minimum-action / string methods of
CriticalTransitions.jl (JuliaDynamics) on `μ̂`. Route B needs no density. It costs one path
optimization for each target point, so compute it on a coarse grid or along chosen paths
(for example, typical season → unusual season).

**What each route shows.**

- Route A: where the system spends its time (valleys of `U`) and how it circulates.
- Route B: the cost to push the system off its usual path. On a limit cycle or a chaotic
  attractor, `U₀` is flat (≈ 0) on the attractor. It carries information only away from
  the attractor, for example the barrier height to an unusual season. Kramers/Arrhenius
  gives that rate as `≈ exp(−ΔU₀/ϵ)`.
- Check: as the noise gets small, `U ≈ U₀/ϵ`. On the 2-D test systems, the two routes must
  agree in that limit.

Recommendation: do Route A first (closed form after the GP fits, so it is easy to check).
Do Route B on the same data in `m = 2`.

## 2. Correct mathematics (corrections to the source note)

The source note mixes two different decompositions. This plan uses the exact one.

**Exact potential–flux decomposition** (Wang, Xu & Wang, PNAS 2008; Graham 1989). Take the
Itô SDE `dz = μ(z) dt + σ(z) dW`, with diffusion matrix `𝐃 = σσᵀ/2`. The Fokker–Planck
equation is `∂ρ/∂t = −∇·J`, with probability current `J = μρ − ∇·(𝐃ρ)`. At stationarity,
`∇·J = 0`. Solve for the drift:

    μ = 𝐃∇log ρ + ∇·𝐃 + J/ρ,      ∇·J = 0.

With constant isotropic `𝐃 = D·I` and `U = −log ρ`, this is `μ = −D∇U + J/ρ`. This holds for
any noise level, not only small noise.

**Freidlin–Wentzell quasipotential** is the small-noise limit `U(z) ≈ ϵ⁻¹U₀(z)`, so
`ρ ≈ exp(−U₀/ϵ)`. Only in that limit does `μ = −∇U₀ + ℓ` with `∇U₀·ℓ = 0` hold. Our noise is not small (flu data), so
we do not use this form.

**Errors in the source note:**

1. The condition `∇U·C = 0` alone does not keep `ρ` stationary. The correct condition is
   `∇·(ρC) = 0`, which is `∇·C = C·∇U` for `𝐃 = D·I`.
2. A pure gradient model with noise does not "freeze". It samples `ρ`, but with no
   circulation. Without noise it freezes in the minima.
3. Lorenz without noise has a fractal natural measure. `−log ρ` does not exist there. It
   exists only for a smoothed (noisy or kernel) density.
4. A "GP density estimator" is not a standard tool (the logistic GP density of Adams et al.
   2009 is costly). A kernel density, or a direct estimate of the score `∇log ρ`, is the
   standard choice.

**Structural flux.** Write `J = ∇·A`, with `A(z)` an antisymmetric `m×m` matrix field
(`(∇·A)ᵢ = Σⱼ ∂ⱼAᵢⱼ`). Then `∇·J = Σᵢⱼ ∂ᵢ∂ⱼAᵢⱼ = 0` for every `A`. For `m = 2`, `A` is one
stream function `ψ`, and `J = (∂₂ψ, −∂₁ψ)`. In general `A` has `m(m−1)/2` free functions.

The drift is **linear in `A`**. A GP prior on `A` therefore gives a GP prior on `μ` (a
derivative kernel). Given `ρ̂` and `𝐃̂`, the fit is exact GP regression on increments. No
ODE/SDE solver is needed in the training loop.

## 2b. Seasonal data: the time in the period as a covariate

**`w` is already in `z`.** If `w` is a row of `y` and no reducer claims it, the encoder
passes it through raw, so `emb.z = (z̃, w)`. Here `z̃` is the reduced coordinates. In the
scripts, split the rows of `emb.z` into `z̃` and `w`, and handle them differently:

- `w` is a coordinate with a known drift (`+1` per week, then a reset) and **zero noise**.
  Do not regress its increments with a GP. The reset is a large jump, and its noise is
  exactly 0.
- The diffusion `𝐃` is singular in the `w` direction. So the decomposition on the full
  space `(z̃, w)` is the same as the conditional form below. The flux component along `w` is
  `J_w = ρ·1`, and the `z̃` part satisfies `∇·J = −∂_w ρ`.
- Use one delay (`d = 1`) for `w`. With `d > 1`, the extra rows are exact shifted copies,
  so the cloud lies on a lower-dimensional set and a density estimate breaks.
- The drift GP regresses `Δz̃` on all of `emb.z`, which includes `w`. The phase propagator
  does this already.
- The `w` row is in encoder units. If a `transform` scales it, its drift is `1/s` per week,
  not 1. Use that value in `J_w` and in `∂_w ρ`.
- Route B on `(z̃, w)`: the action penalizes only the noisy directions (`z̃`). The path in
  `w` is fixed. This is the Freidlin–Wentzell quasipotential for a periodically forced
  system, so `U₀` is defined on the extended space.

`w` does not need to be periodic. It is a covariate, so week 53 is only a rare value.

**Conditional landscape.** `w` moves deterministically (`dw/dt = 1` per week). Assume each
season has the same law at the same week (cyclostationarity). Then the density at week `w`
is `ρ(z | w)`, and the potential is `U(z | w) = −log ρ(z | w)`: one landscape per week, which
moves through the season. The Fokker–Planck equation on `(z, w)` gives

    μ(z, w) = 𝐃∇log ρ(z|w) + ∇·𝐃 + J/ρ(z|w),      ∇·J = −∂_w ρ(z|w).

The current `J` is no longer divergence-free. The source term `−∂_w ρ` is the seasonal
movement of the cloud. The Helmholtz decomposition `J = ∇φ + ∇·A` splits it into two parts:

- **seasonal transport** `∇φ/ρ`, with `Δφ = −∂_w ρ`: the flow that moves the cloud as the
  landscape changes from week to week;
- **circulation** `(∇·A)/ρ`: the flow along this week's contours of `U`.

So the drift has three interpretable parts: landscape pull, seasonal transport, and
circulation. The split is unique for fields that decay away from the cloud (`ρ → 0`). With
no covariate, `∂_w ρ = 0` and `φ = 0`, which gives Section 2 again.

**No Poisson solve.** The diagnostic does not need to solve `Δφ = −∂_w ρ` on a grid. Compute
`Ĵ = ρ̂(μ̂ − 𝐃̂∇log ρ̂ − ∇·𝐃̂)` at the data points, then fit a Helmholtz GP (Berlinghieri et
al. 2023: curl-free + div-free kernels) to `Ĵ`. The curl-free part is the seasonal transport
and the div-free part is the circulation. The test `∇·(curl-free part) ≈ −∂_w ρ̂` checks the
result for free.

**Practical points.**

- **Data per week.** The flu data has about 13 seasons, so about 13 points per week. Estimate
  `ρ(z, w)` with a joint kernel, with a bandwidth `h_w` of a few weeks. Then
  `ρ(z|w) = ρ(z, w)/ρ(w)`, and `∂_w ρ` is the analytic derivative of the kernel. Report the
  results across `h_w`.
- **Where the week resets.** A non-periodic `w` is fine only if the reset falls in the
  off-season trough. A reset in the middle of the season (calendar week 52 → 1, near the
  flu peak) puts a false jump in `ρ(z|w)` between two adjacent weeks. A season week, for
  example MMWR week 40 = week 1, avoids this. The other option is `(sin, cos)` of the week.
- **Flu data (decided).** `w` resets to 1 every summer, so this case is safe. Two checks:
  `ρ̂(z|w = 1)` and `ρ̂(z|w = 52/53)` are both summer states and must be close (a free
  consistency test). The kernel in `w` loses mass at both ends of the range. The ratio
  `ρ(z, w)/ρ(w)` cancels most of that loss, but `∂_w ρ̂` at the first and last weeks is
  biased. Report the edge weeks with that caution.
- **Year-to-year change.** Strain and immunity change between seasons, so `ρ(z|w)` pools
  the seasons. An atypical season is then within-week spread, not a separate landscape. This
  is acceptable for a diagnostic. It limits what the picture can say about one season.

## 3. How this differs from the rejected 2026-10-03 energy study

That study rejected `U = −log p_∞` as a **constraint or nudge** on forecasts (Langevin step
`−ϵ∇U`, reweighting): it double-counts the past, it lowers conditional coverage in unusual
seasons, and the nudge targets no defined law. It kept the landscape only as a diagnostic.

This plan is different in one way: the landscape is part of a **single SDE model** that is
fit to the increments. The model has a defined law. But two objections still apply, and the
tests must check them:

- **Overconfidence out of support.** The term `𝐃∇log ρ̂` pulls hard toward the cloud where
  `ρ̂` is small. An unusually large season (like 2024–25) can then get too-narrow intervals.
- **Chart dependence.** `ρ` in `z` depends on the reducer: `ρ_z = ρ_x / |det Jac|`. PCA is
  linear, so it is safe. UMAP equalizes local density by design, so its `ρ` has little
  meaning. Diffusion maps fold and stretch. Start with PCA only.
- **Seasonal forcing.** A forced system has no autonomous stationary law in `z`. Section 2b
  conditions on the week covariate `w` to fix this.

## 4. Stages (each stage has a go/no-go gate)

Keep compute small: one Julia process, BLAS threads = 1, small `n`. State the plan before
each run.

### Stage 0 — the goal (decided 2026-10-07)

- (a) **First:** an interpretable picture of the system (landscape + seasonal transport +
  circulation).
- (b) Later: stable long rollouts that stay on the cloud.
- (c) Later: better short-horizon forecasts (WIS, coverage).

The user wants all three in the end. (a) comes first because it is cheap and low risk, and
because it gives understanding of the system. (c) is the least likely to work, given the
2026-10-03 findings.

### Stage 1 — validate on a known system

Use a 2-D linear SDE with rotation: `dz = −(I − ωR)z dt + √(2D) dW`, with `R` the 90°
rotation. Its `ρ` is Gaussian and its flux is known in closed form. Then use a nonlinear
case: a noisy limit cycle (Stuart–Landau with noise), with a ring-shaped `ρ`.

For the seasonal case (Section 2b), use a forced 2-D linear SDE:
`dz = −B(z − c(w)) dt + √(2D) dW`, with `c(w)` periodic over 52 weeks and
`B = I − ωR`. Its exact answer is `ρ(z|w) = N(m(w), Σ)`. Here `m(w)` is the periodic
solution of `m' = −B(m − c(w))`, and `Σ` solves `BΣ + ΣBᵀ = 2D·I`. The three drift parts
are then known in closed form, so the seasonal-transport/circulation split can be checked.

Steps:

1. Simulate with StochasticDiffEq.jl (`SDEProblem`, `EM()` at fine `dt`), sample at a
   coarse `Δt`.
2. Estimate `ρ̂` and `∇log ρ̂` (Section 5).
3. Estimate `μ̂` and `𝐃̂` from increments: `μ̂ ≈ E[Δz]/Δt`, `𝐃̂ ≈ Cov(Δz)/(2Δt)`. Use the phase
   delta propagator with one lag (Section 1b).
4. Route A: compute the flux `Ĵ/ρ̂ = μ̂ − 𝐃̂∇log ρ̂ − ∇·𝐃̂`. Compare with the truth.
   Route B: compute `U₀` by minimum action on `μ̂`. Compare with the exact `U₀` (for the linear SDE,
   `U₀ = ϵ·½zᵀΣ⁻¹z`).
5. Vary `Δt`. The Euler estimate of `μ` has `O(Δt)` bias. Find the largest `Δt` where the
   flux is still correct, and compare it with weekly sampling relative to the flu time
   scale.

Gate: the flux error is small at the `Δt` that matches our data. If not, stop here.

### Stage 2 — diagnostic on real embeddings (aim a)

Take `emb.z` from `Embedding(...)` (PCA reducer, `m = 2` first) on:

- Lorenz `x` with observation noise (no covariate);
- synthetic seasonally forced SIRS (log y), with season week `w`;
- the flu data, with its epidemic week `w`.

Without a covariate: plot `U = −log ρ̂` as contours and `Ĵ/ρ̂` as arrows. Report the fraction
of `|μ̂|²` that the flux carries, and check `∇·Ĵ ≈ 0` as a consistency test.

With `w`: plot `U(z|w)` for one panel per week, or as an animation across the season, with
the seasonal-transport and circulation arrows. Report, for each week, the share of `|μ̂|²`
in each of the three parts. This gives the seasonal story. For example: is the onset
mostly seasonal transport, and is the peak mostly circulation?

Route B on the same data: plot `U₀` around the attractor. For the flu data, look at the
barrier between a typical season and an unusual one.

The drift comes from the phase delta propagator on `emb.z` (Section 1b). The package does
not change.

Gate: the pictures are stable across bandwidths (`h_z`, `h_w`) and refits. If the parts
change a lot with the bandwidth, the picture is not useful.

### Stage 3 — structural model (aims b and c)

Model: `μ(z) = 𝐃̂∇log ρ̂ + ∇·𝐃̂ + (∇·A)/ρ̂`, with a GP prior on each free entry of `A`.
With `w`, condition `ρ̂` on `w` and add the seasonal-transport term `∇φ/ρ̂`. The constraint
`Δφ = −∂_w ρ̂` is linear, so it enters as a linear observation of the GP (Jidling et al.
2017).

1. Fit `A` by exact GP regression on `ρ̂·(Δz/Δt − 𝐃̂∇log ρ̂ − ∇·𝐃̂)`. Use the induced derivative
   kernel. Noise from the existing heteroscedastic fit.
2. Simulate with StochasticDiffEq.jl: drift `μ`, diffusion `σ(z)` from `𝐃̂`.
3. Compare in `z` with a plain GP drift model (no structure) on held-out `z_t`:
   - log score and 50/80/95% coverage at horizons 1–4;
   - long-run stationary law (energy distance to the training cloud) and the ACF;
   - **the key test**: one atypical season (attack rate ~1.5–1.8×). Does coverage drop
     compared to the current model?

Gate (aim c): no loss in coverage on the atypical season, and scores no worse elsewhere.
Gate (aim b): long rollouts stay on the cloud where the plain model drifts off.

Integration with the package is out of scope. Decide it only if a gate passes.

## 4b. Beyond `m̃ = 2` (after the first experiments)

`m̃ = 2` is a start only. Lorenz `x(t)` with PCA at 90% variance already gives `m̃ > 2`.
Only the density estimate fails to scale.

- **Route B scales.** Minimum action needs only `μ̂`, not a density. The cost is one path
  optimization per target point, in any `m̃`. Use Route B as the main tool for `m̃ ≈ 3–5`.
- **Route A needs only the score `∇log ρ`.** Estimate it directly by kernel score matching:
  the kernel exponential family `log ρ(z) = f(z) − log Z`, with `f` in an RKHS
  (Sriperumbudur et al., JMLR 2017; compared with other kernel score estimators by Zhou, Shi
  & Zhu, ICML 2020). The fit is one linear solve, which is GP-like, and `U = −f` up to a
  constant. No Julia package known: the reason to write it is that none exists. Build it
  from KernelFunctions.jl kernels and their derivatives (AD), with Nyström if `n·m̃` is large.
- **Intrinsic dimension.** The Lorenz attractor has dimension ≈ 2.06. KDE error depends on
  the intrinsic dimension of the support, not on `m̃` (Ozakin & Gray, NeurIPS 2009). So a
  KDE in `m̃ = 3–4` may still work. Caution: near a thin attractor, `U` mostly measures the
  distance from the attractor and is very steep in the normal directions.
- **Pictures stay 2-D.** A Gaussian mixture has Gaussian-mixture marginals, so the marginal
  landscape `U(z₁, z₂) = −log ∫ρ̂ dz₃…` is closed form. Show the flux as its conditional
  mean on that plane.

## 5. Dependencies (CONTRIBUTING.md: use standard packages)

| Need | Candidate | Note |
| --- | --- | --- |
| SDE simulation | StochasticDiffEq.jl (SciML) | `OrdinaryDiffEq.jl` covers only the drift-only (ODE) case. |
| Density `ρ̂` (any `m`) | Distributions.jl (already a dependency) | A Gaussian KDE is an equal-weight Gaussian mixture: `MixtureModel([MvNormal(zᵢ, H) for zᵢ in eachcol(Z)])`. No KDE code of our own. Bandwidth: Scott's rule `H = n^{−2/(m+4)}·Σ̂`, checked by leave-one-out likelihood. Block-diagonal `H` over `(z̃, w)` for the seasonal case. KernelDensity.jl is only 1-D/2-D. Reliable only to about `m̃ = 2–3` with `n ≈ 600`. |
| `∇U = −∇log ρ̂` | closed form | `∇U(z) = H⁻¹(z − m(z))`, `m(z) = Σᵢ πᵢ(z) zᵢ`, `πᵢ(z) ∝ N(z; zᵢ, H)` (the mean-shift vector). AD on `logpdf` as a cross-check. `∂_w ρ̂` is the same formula along `w`. |
| Derivative (div-free) GP kernels | to research | Check JuliaGPs for derivative kernels first. Reference: Berlinghieri et al., "Gaussian processes at the Helm(holtz)", ICML 2023 (curl-free + div-free GP kernels); Jidling et al. 2017, linearly constrained GPs. |
| `∇·𝐃̂` | existing AD (Zygote) on the noise GP | Not ForwardDiff through `cholesky`. |
| Training through a solver | not needed | Increment regression avoids it. SciMLSensitivity.jl only if Stage 3 needs trajectory matching. |
| Route B `U₀` | CriticalTransitions.jl (JuliaDynamics) | Minimum action methods on the GP drift `μ̂`. Check that it is maintained before use. No neural network. |

## 6. Known risks

- `ρ̂` near the edge of the cloud: `∇log ρ̂` grows large and `1/ρ̂` blows up. The model needs a
  floor or a tempered density. Any floor needs an empirical stress test before we keep it.
- Weekly `Δt` may be too coarse for a continuous-time drift (Stage 1 measures this).
- `z_t` comes from overlapping delay windows, so its increments are not exactly Markov. The
  noise is correlated from step to step, which biases `𝐃̂`. Check the autocorrelation of the
  residuals. If it is large, fit on every k-th step.
- No missing data may cross into the submodules (filter upstream).

## 7. Open questions for the user

1. ~~Which aim comes first?~~ Decided: (a) interpretability first, then (b) and (c).
2. ~~`m = 2` with PCA?~~ Decided: yes for the first experiments, but it is limiting. Lorenz
   `x(t)` alone gives `m̃ > 2` at 90% PCA variance. See Section 4b.
3. ~~Seasonal data?~~ Decided: condition on the week covariate `w` (Section 2b). The flu
   `w` is an epidemic week that resets to 1 every summer, in the trough. So the reset puts
   no false jump inside a season.

## References

- Freidlin & Wentzell, *Random Perturbations of Dynamical Systems* (1984; 3rd ed. 2012).
- Graham, "Macroscopic potentials, bifurcations and noise in dissipative systems" (1989).
- Wang, Xu & Wang, "Potential landscape and flux framework of nonequilibrium networks",
  PNAS 105 (2008).
- Zhou, Aliyu, Aurell & Huang, "Quasi-potential landscape in complex multi-stable systems",
  J. R. Soc. Interface (2012).
- Berlinghieri et al., "Gaussian processes at the Helm(holtz)", ICML (2023).
- Lin, Li & Ren, "A data driven method for computing quasipotentials", MSML (2021). A
  neural-network route to `U₀`. Not used here. (Check the exact citation before use.)
- Heymann & Vanden-Eijnden, "The geometric minimum action method", CPAM (2008). This is the
  classical solver for `U₀` when `μ` is known.
- Haussmann & Pardoux, "Time reversal of diffusions", Ann. Probab. 14 (1986).
- Battle et al., "Broken detailed balance at mesoscopic scales in active biological
  systems", Science 352 (2016).
- Frishman & Ronceray, "Learning force fields from stochastic trajectories", PRX 10 (2020).
- Jidling, Wahlström, Wills & Schön, "Linearly constrained Gaussian processes", NeurIPS (2017).
