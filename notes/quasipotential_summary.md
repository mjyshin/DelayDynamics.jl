# Quasipotential dynamics from `z_t` — summary

Living overview of the idea, the theory, and how each function is estimated. Update it as
the work moves on. The other two write-ups:

- [quasipotential_plan.md](quasipotential_plan.md): the forward plan (next stages, gates, risks);
- [quasipotential_log.md](quasipotential_log.md): dated results, decisions, and dropped
  ideas.

Scripts, result tables, and figures are in `experiments/quasipotential/`.

Last updated: 2026-10-07 (write-ups split into summary, plan, and log).

## 1. The picture

The embedding turns the time series into a path `z_t` in phase space. A long path fills a
cloud: some regions are dense (the system spends much time there), others are sparse. But the
path does not sit in the dense regions. It moves through the cloud in a regular way, for
example around the seasonal loop each year.

The aim is to split the motion into two parts that we can interpret:

- **Landscape:** a potential `U(z)`. Valleys are the dense regions, and the system is pulled
  into them.
- **Flux:** a circulation that carries the system around the cloud without changing how
  dense any region is.

A pure potential cannot make the second part: alone, the system only sinks into a valley.
The flux is what keeps the loop going.

## 2. Theory

**The model.** Treat `z` as a stochastic differential equation

    dz = μ(z) dt + σ(z) dW,      𝐃 = σσᵀ/2

with drift `μ` (the deterministic push) and diffusion `𝐃` (how strong the random kicks are,
and in which directions).

**The cloud is the stationary density.** The density `ρ(z, t)` of many copies of the system
follows the Fokker–Planck equation

    ∂ρ/∂t = −∇·J,      J = μρ − ∇·(𝐃ρ)

`J` is the probability current: how much probability flows through each point. The cloud is
the stationary density, `∂ρ/∂t = 0`, so `∇·J = 0`. That does not mean `J = 0`. Probability
can circulate forever without piling up anywhere, like water in a whirlpool.

**The decomposition.** Solve the definition of `J` for the drift:

    μ = 𝐃∇log ρ  +  ∇·𝐃  +  J/ρ
        ─────────           ───
        landscape pull       flux

With `U = −log ρ`, the first term is `−𝐃∇U`: a pull downhill into the valleys of `U`. The last
term, `J/ρ`, is the circulation. This is exact at any noise level (the potential–flux
picture of Wang, Xu & Wang 2008). The Freidlin–Wentzell quasipotential is the small-noise
limit of the same `U`.

- `J = 0` is detailed balance: a ball rolling in a noisy bowl. The movie looks the same played
  backward.
- `J ≠ 0` means the system is out of equilibrium. It has a preferred direction of travel, so
  the movie played backward looks wrong.

**Seasonal data.** The epidemic week `w` (it resets to 1 every summer) is a raw row of
`emb.z`. It moves at a fixed speed and has no noise. This gives one landscape per week,
`U(z | w) = −log ρ(z | w)`, which moves through the season. The current is then no longer
divergence-free (`∇·J = −∂_w ρ`), and the flux gets a third part, **seasonal transport**:
the velocity `∇ψ` that carries the cloud as the landscape moves. We take the ρ-weighted
gradient field, `∇·(ρ∇ψ) = −∂_w ρ`: the least-kinetic-energy (optimal transport) velocity.
For a cloud that moves without changing shape, `∇ψ` is exactly the velocity of its centre.
The rest of the flux is circulation about the moving cloud.

**The key step: time reversal.** Film a stationary diffusion and play it backward: you see
another diffusion (Haussmann & Pardoux 1986), with drift

    μ̄ = −μ + 2𝐃∇log ρ + 2∇·𝐃

Add and subtract, and the two parts separate:

    flux            J/ρ     = (μ − μ̄)/2       ← flips sign when time reverses
    landscape pull  𝐃∇log ρ = (μ + μ̄)/2 − ∇·𝐃  ← the same in both directions

The flux is the arrow of time in the data. The landscape is the part that does not care
about the direction of time.

## 3. How each function is estimated

The only input is the series `z_t = emb.z`.

| Quantity | Meaning | Estimate |
| --- | --- | --- |
| `μ(z)`, forward drift | mean push per unit time | `Propagator(z; prop_mode = DeltaMode(), Δt = 1)`: one GP per coordinate, regressing `z_{t+1} − z_t` on `z_t`. GP mean ÷ `Δt` = `μ̂`. |
| `𝐃(z)`, diffusion | size of the random kicks | Same fit. Heteroscedastic noise variance ÷ `2Δt` = diagonal of `𝐃̂`. A copula (`correlate = ResidualCopula()`) would give the off-diagonal entries. |
| `∇·𝐃` | how the noise level changes in space | Gradient of the fitted noise GP by AD (Zygote). Near 0 when the noise is uniform. |
| `μ̄(z)`, backward drift | drift of the reversed movie | Same propagator, fit on the reversed series `z_n, …, z_1`. |
| `J/ρ`, flux | circulation | `(μ̂ − μ̄)/2`. Arithmetic, no fit. |
| `𝐃∇log ρ`, landscape pull | pull into the valleys | `(μ̂ + μ̄)/2 − ∇·𝐃̂`. Arithmetic, no fit. |
| `U(z)`, the potential | the landscape itself | Not done yet (Stage 1d). `−∇U = 𝐃̂⁻¹[(μ̂ + μ̄)/2 − ∇·𝐃̂]` at each data point, then a GP on the scalar `U` observed through its gradient. The observations are linear in `U`, so this is still exact GP regression. |
| `∇ψ`, seasonal transport | the velocity of the moving cloud | Not done yet (Stage 1d). The same gradient-observation GP, fitted to the flux at the data points. The points sample `ρ`, so this is the ρ-weighted fit. |

So the method is two GP fits that already exist in the package, one sum, and one difference.
Later, one more GP fit with gradient observations. No neural network, no density estimate.

**Why compute `U` at all?** The dynamics do not need it: the landscape pull and the flux
fields already give the full drift. `U` is for reading and checking:

1. **One scalar map.** Contours of `U` show valleys and ridges at a glance.
2. **Numbers.** `ρ(z_a)/ρ(z_b) = e^{−(U(z_a) − U(z_b))}`, so "how atypical is this season?"
   becomes its height above the valley floor.
3. **A check that also removes noise.** `𝐃⁻¹ × (landscape pull)` must be a pure gradient.
   Fitting a scalar `U` keeps only the gradient part of the noisy estimate; a large
   leftover curl warns of model error.
4. **Stage 3 needs it.** The structural model uses `ρ = e^{−U}` (up to a constant).

`U` is defined only up to an additive constant; only differences in `U` mean anything.

**Dropped: the density estimate.** The first try took `∇log ρ` from a kernel density of the
cloud and set the flux to `μ̂ − 𝐃̂∇log ρ̂`. The density gradient was off by 30–70%, even with
independent samples and the best bandwidth: a density gradient from 500 points is too noisy.
Time reversal avoids it.

## 4. Status

Details and tables: [quasipotential_log.md](quasipotential_log.md).

- **Stage 1 (done).** Time reversal recovers the flux and the landscape pull on three 2-D
  test systems: a rotating linear SDE, a Stuart–Landau limit cycle, and a forced seasonal
  SDE with the week as a raw row of `z`. The density route was dropped (its gradient was off
  by 30–70%).
- **Error budget.** At the flu-like step (about 52 samples per loop), noise from the short
  series dominates, not the step. Lag extrapolation does not help there. Errors halve from
  ~10 to ~20 loops. For ~13 flu seasons, expect roughly 30–35% flux error in 2-D: good for
  qualitative pictures, rough as numbers.
- **Edges.** Where data are sparse, the drift GP reverts to its prior mean, so the landscape
  looks flatter at the edges of the cloud than it is. Unusual seasons sit there.
- **Figures.** `experiments/quasipotential/results/fig_fields.png`, `fig_error.png`.

**Next** (plan, Stage 1d): `U` and `ψ` by a gradient-observation GP, written to the `DiffPt`
interface of KernelFunctions.jl PR #508 (no maintained package). Then real embeddings:
Lorenz `x(t)`, synthetic SIRS, the flu data.

## Notation

`μ` drift, `μ̄` backward drift, `𝐃` diffusion matrix, `ρ` stationary density,
`U = −log ρ` potential, `J` probability current, `J/ρ` flux, `ψ` seasonal-transport
potential, `w` week covariate, `z̃` the
reduced rows of `emb.z`. Hats mark estimates.
