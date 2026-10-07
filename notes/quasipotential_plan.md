# Quasipotential (landscape + flux) dynamics in phase space — plan

Forward plan only. The idea, theory, and current estimators are in
[quasipotential_summary.md](quasipotential_summary.md). Dated results, decisions, and dropped
ideas are in [quasipotential_log.md](quasipotential_log.md). Scripts and tables are in
`experiments/quasipotential/`. This branch may not merge.

Status (2026-10-07): Stages 1–1d and Stage 2 done. Assessment in the log (2026-10-07):
next is the forecast-coverage test (Section 0); the potential `U` and Stage 3 are deprioritised.

## 0. Priorities after the assessment (2026-10-07)

1. **Forecast coverage with memory-aware noise** (highest value). Residuals are correlated
   (variance ratio up to 2.6–5), so independent step noise gives too-narrow intervals.
   Test on the user's simulation (truth known): coverage at horizons 1–8 with (a) the
   current independent sampling, (b) AR(1) residual sampling, (c) horizon-wise variance-ratio
   calibration. Then on Lorenz (known 0.86–0.88 gap).
2. **Interpretation tool** (low cost): flux / seasonal transport / circulation by week. If
   wanted for the user's actual model, build the data-propagator version (implied phase
   drift, or delay space).
3. **Deprioritised:** the potential `U` as a headline, Stage 3 (structural model), Stage 2b
   (Freidlin–Wentzell).

## 1. Goal and scope

- **Aim.** First, an interpretable picture of the system: landscape pull, seasonal
  transport, and circulation. Later: stable long rollouts (Stage 3, aim b) and better
  forecasts (Stage 3, aim c).
- **Input.** Only `z_t = emb.z` from `Embedding(...)`. For seasonal data, the clock
  `cos(2πw/T)` is one more embedded variable (Section 2).
- **Out of scope.** `Decoder`, `Dynamics`, and integration with the package. Decide on
  integration only if a Stage 3 gate passes.
- **Compute.** One Julia process, BLAS threads = 1, small `n`. State the plan before each
  run.

## 2. Current method (validated in Stage 1)

1. Fit `Propagator(emb.z; prop_mode = DeltaMode(), Δt = 1, noise)` on `z_t` and on the
   reversed series. GP means ÷ `Δt` give the drifts `μ̂`, `μ̄`. The noise variance ÷ `2Δt`
   gives `𝐃̂`. Choose `noise` per data set: heteroscedastic when the noise varies (it gets
   the level of `𝐃` right), `Homoscedastic()` otherwise. The `∇·𝐃̂` term from an overfit
   heteroscedastic noise GP can be large and spurious, so report the landscape with and
   without it (log, noise entry).
2. **Chord correction**, each direction with its own Jacobian:
   `μ ← μ̂ − (Δt/2)J(μ̂)μ̂`, `μ̄ ← μ̄̂ − (Δt/2)J(μ̄̂)μ̄̂` (`drift_corrected`). Then flux
   `v = (μ − μ̄)/2` and even drift `g = (μ + μ̄)/2`. Without it, a curved path sampled coarsely
   shows a false pull of `δ/2` of the speed (`δ` = turn per step) (log, Lorenz).
3. Use lag 1 for flu-like data. Use lag extrapolation (`2μ̂₁ − μ̂₂`) only for a coarse step
   and a long series.

**Seasonal data: the clock is just another variable.**

- Add `cos(2πθ)` as a variable, with `θ` the fraction of the season (so week 53 fits and
  the reset falls in the summer trough). Delay-embed it and reduce it with its own
  `reduce_delay` PCA to two rows (one cos-like, one sin-like). Keep it out of any
  `reduce_phase` group, so it does not mix with the epidemic coordinates.
- Run the generic split on all rows. No row is dropped. The clock plane comes out as pure,
  noise-free flux; this is a built-in check (clock flux = its velocity, pull ≈ 6% chord
  bias at 52 steps per season, noise ≈ 0).
- `U` exists only along the noisy rows at each clock phase (`U(z̃ | θ)`), because the
  cloud has no thickness in the clock directions. Use `𝐃̂⁻¹` on the noisy rows only.
- Each season is assumed to have the same law at the same phase. Year-to-year change
  (strains, immunity) shows up as spread within a phase.

## 3. Stages

### Stage 1d — `U` and `ψ` (done; log 2026-10-07)

Tool: `experiments/quasipotential/gradgp.jl` (gradient-observation GP, `DiffPt` interface).
Settled:

- `U` by route (b): `−∇U_eff = (μ̂ + μ̄)/(2d̂)`, `Û = U_eff + log d̂` (scalar `d̂` = mean of the
  diagonal of `𝐃̂`). No slope of the noise GP.
- `ψ` with lengthscales fixed to `U`'s (free lengthscales fake a gradient out of rotation).
- With the clock, `U(z̃ | θ)` is fixed only up to a constant per phase: show each phase with
  its own zero.

### Stage 2 — real embeddings (aim a)

Take `emb.z` (PCA to 90% variance) from:

- ~~Lorenz `x(t)`~~ done (log): `m̃ = 3`; 96–99.8% flux; no real landscape at this noise
  level; the apparent landscape was a chord artifact, fixed by the chord correction;
  delay-coordinate memory remains (variance ratios 2–5);
- ~~synthetic SIRS~~ done (log): pull 4–10%, transport 34–38%, circulation 54–60%; seasonal
  story through the weeks; larger seasons sit higher; little memory;
- ~~the user's SIRS simulation~~ done (log): deterministic ODE with a smooth driver and
  observation noise; real split ≈ 89% transport, 10% circulation, no landscape; with
  `d = 2` observation noise fakes an 88% landscape; `U` not interpretable (slow driver);
- the flu data, when available, with the same pipeline (`d ≈ 6`).

Outputs:

- Without `w`: contours of `Û` with flux arrows; the share of `|μ̂|²` in each part.
- With the clock: `Û(z̃ | θ)` per week, with transport and circulation arrows; for each
  week, the shares of landscape pull, seasonal transport (robust: the mean flux of the week,
  `𝔼[v | θ]` = velocity of the cloud's centre), and circulation. This is the seasonal story (for example: is the onset mostly
  transport and the peak mostly circulation?).
- Each season's path drawn on the landscape, with its height in `Û` (how atypical it is).

Checks: the clock plane (pure flux, pull ≈ chord bias, noise ≈ 0); the residual autocorrelation of the drift fits (delay windows overlap, so the noise
may not be Markov); the leftover curl; stability across refits and kernel choices.

Gate: the pictures are stable across refits and kernels. If they are not, the picture is
not useful.

### Stage 2b — Freidlin–Wentzell `U₀` (optional)

Convention `dz = μ dt + √(2ϵ) dW`, so `ρ ≈ e^{−U₀/ϵ}` as `ϵ → 0`, with `μ = −∇U₀ + ℓ`,
`∇U₀·ℓ = 0` (the Hamilton–Jacobi equation `|∇U₀|² + μ·∇U₀ = 0`). That split alone is not
unique (`U₀ = const`, `ℓ = μ`), so `U₀` is defined by minimum action: the least
`S = ¼∫|ż − μ|²_{𝐃⁻¹} dt` over noise paths from the attractor.
Minimum action on the GP drift `μ̂` with CriticalTransitions.jl (minimum action, geometric
minimum action, or string method). One path optimization per target point, so use chosen
paths: for example, a typical season to an unusual one. On `(z̃, w)` the action penalizes
only the noisy `z̃` directions. On an attractor `U₀ ≈ 0`; it measures the cost of leaving it.
Check on the test systems: as the noise gets small, `U ≈ U₀/ϵ`.

### Stage 3 — structural model (aims b and c)

Model: `μ = 𝐃̂∇log ρ̂ + ∇·𝐃̂ + (∇·A)/ρ̂`, with `ρ̂ = e^{−Û}` from Stage 1d (only up to a
constant, which `A` absorbs) and a GP on each free entry of the antisymmetric field `A`
(`∇·(∇·A) = 0` by construction; in 2-D, `A` is one stream function). With `w`, add the
transport term `∇ψ̂`. The model then has `ρ̂` as its stationary law.

1. Fit `A` by exact GP regression on `ρ̂·(Δz/Δt − 𝐃̂∇log ρ̂ − ∇·𝐃̂ − ∇ψ̂)`, with the induced
   derivative kernel (the same `DiffPt` tool).
2. Simulate with StochasticDiffEq.jl: drift `μ`, diffusion from `𝐃̂`.
3. Compare in `z` with the plain GP drift on held-out `z_t`:
   - log score and 50/80/95% coverage at horizons 1–4;
   - long-run stationary law (energy distance to the training cloud) and the ACF;
   - **the key test**: one atypical season (attack rate ~1.5–1.8×). Does coverage drop?

Gate (aim c): no loss in coverage on the atypical season, and scores no worse elsewhere.
Gate (aim b): long rollouts stay on the cloud where the plain model drifts off.

### Beyond `m̃ = 2`

Time reversal works in any `m̃`; the cost is the GP fits. The gradient-observation GP has
`n·m̃` observations, so for `m̃ > 2` use a subset of the data points or inducing points.
Pictures stay 2-D: show `Û` on 2-D slices or along the attractor, and the flux projected onto
the plane. Near a thin attractor (Lorenz, dimension ≈ 2.06), `U` is steep in the normal
directions and mostly measures the distance to the attractor.

## 4. How this differs from the rejected 2026-10-03 energy study

That study rejected `U = −log p_∞` as a **constraint or nudge** on forecasts (Langevin step
`−ϵ∇U`, reweighting): it double-counts the past, it lowers conditional coverage in unusual
seasons, and the nudge targets no defined law. It kept the landscape only as a diagnostic.

Stages 1–2 are that diagnostic. Stage 3 differs: the landscape is part of a **single SDE
model** fit to the increments, so the model has a defined law. Two objections still apply:

- **Overconfidence out of support.** A model with stationary law `ρ̂` pulls hard toward the
  cloud where `ρ̂` is small. An unusually large season (like 2024–25) can then get too-narrow
  intervals. The GP shrinkage at the edges (Stage 1 figures) acts the other way, so test it.
- **Chart dependence.** `ρ` in `z` depends on the reducer: `ρ_z = ρ_x / |det Jac|`. PCA is
  linear, so it is safe. UMAP equalizes local density by design, so its `ρ` has little
  meaning. Diffusion maps fold and stretch. Start with PCA only.

## 5. Dependencies

| Need | Package | Note |
| --- | --- | --- |
| Drift, diffusion | DelayDynamics `Propagator` (HeteroscedasticGPs) | Phase delta propagator, lag 1, forward and reversed. |
| `∇·𝐃̂` | Zygote via DifferentiationInterface | AD on the noise GP. Not ForwardDiff through `cholesky`. |
| GP with gradient observations | script-local, `DiffPt` interface | No maintained package (log, 2026-10-07). Replace with KernelFunctions.jl if PR #508 merges. |
| Hyperparameters | Optim.jl | Marginal likelihood. |
| SDE simulation | StochasticDiffEq.jl | Test systems now; Stage 3 rollouts later. |
| Route B `U₀` | CriticalTransitions.jl | Active (JuliaCon 2026). |
| Figures | CairoMakie | `experiments/quasipotential/figures.jl`. |

## 6. Known risks

- **GP shrinkage at the edges.** Where data are sparse, the drift GP reverts to its prior
  mean, so the landscape pull is too weak: the landscape looks flatter at the edges of the
  cloud than it is. That is where unusual seasons sit.
- **Short series.** ~13 flu seasons gives roughly 30–35% flux error in 2-D (Stages 1b, 1c).
- **Non-Markov noise.** `z_t` comes from overlapping delay windows, so its increments are not
  Markov (Lorenz: lag-1 autocorrelation up to ±0.6, variance ratios 2–5). This may bias `𝐃̂`
  and so the scale of `U`. A shorter window does not fix it when it fails to unfold the
  state. Measure it with the variance ratio in every run.
- **Chord bias.** Coarse sampling of a curved path puts a false pull of `δ/2` of the speed
  into the even part. Always apply the chord correction; flu has `δ/2 ≈ 6%`.
- **Observation noise looks like landscape** (time-symmetric bounce-back). Flu has reporting
  noise.
- **Ill-conditioned gradient GP.** Keep a noise floor in Stage 1d.
- **Spurious `∇·𝐃̂`.** An overfit heteroscedastic noise GP gives a large, false `∇·𝐃̂`, which
  corrupts the landscape pull (not the flux). Worse with more input dimensions.
- No missing data may cross into the submodules (filter upstream).

## 7. Open questions

1. **Memory-robust variant.** When the randomness is a slow driver (the user's simulation),
   the even drift is about 0 although the cycle is stable: the restoring effect acts through
   velocity. Options: a Markov state that includes velocity (second-order dynamics) or the
   driver; a time step longer than the driver's memory. Test on the user's simulation, where
   the driver is known.
2. **Measurement noise.** It fakes a landscape in quiet periods. Options: a longer window
   (works), smoothing `log y` before embedding, or a noise term in the model.
3. **Covariates.** A deterministic covariate first (expected to behave like the clock), then
   a random external one (temperature-like), then counterfactual paths. Mobility-like
   feedback covariates need causal assumptions: out of scope for the split itself.
4. Choosing the noise model on real data (marginal likelihood, held-out log score, or the
   change with and without the `∇·𝐃̂` term).
5. Edge shrinkage makes walls too low: a less-shrinking drift prior, or flag low-data regions.

## References

- Freidlin & Wentzell, *Random Perturbations of Dynamical Systems* (1984; 3rd ed. 2012).
- Graham, "Macroscopic potentials, bifurcations and noise in dissipative systems" (1989).
- Wang, Xu & Wang, "Potential landscape and flux framework of nonequilibrium networks",
  PNAS 105 (2008).
- Zhou, Aliyu, Aurell & Huang, "Quasi-potential landscape in complex multi-stable systems",
  J. R. Soc. Interface (2012).
- Haussmann & Pardoux, "Time reversal of diffusions", Ann. Probab. 14 (1986).
- Battle et al., "Broken detailed balance at mesoscopic scales in active biological
  systems", Science 352 (2016).
- Frishman & Ronceray, "Learning force fields from stochastic trajectories", PRX 10 (2020).
- Berlinghieri et al., "Gaussian processes at the Helm(holtz)", ICML (2023).
- Jidling, Wahlström, Wills & Schön, "Linearly constrained Gaussian processes", NeurIPS (2017).
- Heymann & Vanden-Eijnden, "The geometric minimum action method", CPAM (2008).
- Lin, Li & Ren, "A data driven method for computing quasipotentials", MSML (2021). A
  neural-network route to `U₀`. Not used here. (Check the exact citation before use.)
