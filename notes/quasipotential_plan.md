# Quasipotential (landscape + flux) dynamics in phase space — plan

Forward plan only. The idea, theory, and current estimators are in
[quasipotential_summary.md](quasipotential_summary.md). Dated results, decisions, and dropped
ideas are in [quasipotential_log.md](quasipotential_log.md). Scripts and tables are in
`experiments/quasipotential/`. This branch may not merge.

Status (2026-10-07): Stage 1 done (method validated on three 2-D test systems). Next is
Stage 1d.

## 1. Goal and scope

- **Aim.** First, an interpretable picture of the system: landscape pull, seasonal
  transport, and circulation. Later: stable long rollouts (Stage 3, aim b) and better
  forecasts (Stage 3, aim c).
- **Input.** Only `z_t = emb.z` from `Embedding(...)`. For seasonal data, the week `w` is a
  raw passthrough row of `emb.z`.
- **Out of scope.** `Decoder`, `Dynamics`, and integration with the package. Decide on
  integration only if a Stage 3 gate passes.
- **Compute.** One Julia process, BLAS threads = 1, small `n`. State the plan before each
  run.

## 2. Current method (validated in Stage 1)

1. Fit `Propagator(emb.z; prop_mode = DeltaMode(), Δt = 1)` on `z_t` and on the reversed
   series. GP means ÷ `Δt` give the drifts `μ̂`, `μ̄`. The noise variance ÷ `2Δt` gives `𝐃̂`.
2. Flux `J/ρ = (μ̂ − μ̄)/2`. Landscape pull `𝐃∇log ρ = (μ̂ + μ̄)/2 − ∇·𝐃̂`.
3. Use lag 1 for flu-like data. Use lag extrapolation (`2μ̂₁ − μ̂₂`) only for a coarse step
   and a long series.

**Seasonal data (`w` row).**

- Discard the GP for the `w` row: `w` has zero noise and a known drift (`+1` per week, a reset
  in the summer trough). The drift GPs for `z̃` take all of `emb.z`, including `w`, as input.
- Use `d = 1` for `w`. Extra delays of `w` are exact copies and add nothing.
- If a `transform` scales `w`, its drift is `1/s` per week, not 1.
- Each season is assumed to have the same law at the same week, so the landscape is
  `U(z̃ | w)`. Year-to-year change (strains, immunity) shows up as within-week spread.
- The weeks next to the reset add little error (Stage 1c). Still report the edge weeks
  with care.

## 3. Stages

### Stage 1d — `U` and `ψ` by a gradient-observation GP (next)

Both are scalars observed only through their gradient:

- `−∇U = 𝐃̂⁻¹[(μ̂ + μ̄)/2 − ∇·𝐃̂]` at each data point;
- `∇ψ` = the ρ-weighted gradient part of the flux at each data point (seasonal transport).
  The data points sample `ρ`, so least squares at the data points is the ρ-weighted fit.

Tool: a GP on the scalar with derivative observations, written in the scripts to the
`DiffPt` interface of KernelFunctions.jl PR #508 (AD on the base kernel; no maintained
package exists). Then exact GP regression with AbstractGPs. Keep a noise floor: the
gradient Gram matrix is ill-conditioned. Fit kernel hyperparameters by marginal likelihood
(Optim.jl).

Tests on the three Stage 1 systems:

1. `U` against the exact `U` (up to a constant): `|z|²/(2D)` for the rotating OU,
   `(−|z|²/2 + |z|⁴/4)/D` for Stuart–Landau (`a = 1`), `|z̃ − m(w)|²/(2D)` for the forced
   system.
2. Does the gradient fit reduce the error of the landscape pull (`−𝐃̂∇Û` against the raw
   estimate)? It removes the curl part of the noise.
3. Leftover curl: `𝐃̂⁻¹ × (landscape pull) − (−∇Û)`. It must be small on the test systems;
   on real data, a large value warns of model error (for example non-Markov delay noise).
4. `ψ`: `∇ψ̂ ≈ m′(w)` for the forced system, and `∇ψ̂ ≈ 0` for the autonomous ones.

Gate: `U` recovers the valley structure (ring, moving well), and `∇ψ̂` recovers `m′`.

### Stage 2 — real embeddings (aim a)

Take `emb.z` (PCA, `m̃ = 2` first) from:

- Lorenz `x` with observation noise (no covariate);
- synthetic seasonally forced SIRS (log y), with a season week `w`;
- the flu data, with its epidemic week `w`.

Outputs:

- Without `w`: contours of `Û` with flux arrows; the share of `|μ̂|²` in each part.
- With `w`: `Û(z̃|w)` per week (panels or an animation), with seasonal-transport and
  circulation arrows; for each week, the share of `|μ̂|²` in landscape pull, seasonal
  transport, and circulation. This is the seasonal story (for example: is the onset mostly
  transport and the peak mostly circulation?).
- Each season's path drawn on the landscape, with its height in `Û` (how atypical it is).

Checks: the residual autocorrelation of the drift fits (delay windows overlap, so the noise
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
  exactly Markov, which biases `𝐃̂`. Check the residual autocorrelation; if it is large, fit
  on every k-th step.
- **Ill-conditioned gradient GP.** Keep a noise floor in Stage 1d.
- No missing data may cross into the submodules (filter upstream).

## 7. Open questions

None at present.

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
