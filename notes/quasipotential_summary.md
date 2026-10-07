# Quasipotential dynamics from `z_t` — summary

Living overview of the idea, the theory, and how each function is estimated. Update it as
the work moves on. The detailed plan, stages, and results are in
[quasipotential.md](quasipotential.md); scripts and result tables are in
`experiments/quasipotential/`.

Last updated: 2026-10-07 (after Stage 1c and the Stage 1 figures).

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
`U(z | w) = −log ρ(z | w)`, which moves through the season. The current then gets a third
part, **seasonal transport**, which carries the cloud as the landscape moves
(`∇·J = −∂_w ρ`).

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
| `U(z)`, the potential | the landscape itself | Not done yet. Plan: `−∇U = 𝐃̂⁻¹[(μ̂ + μ̄)/2 − ∇·𝐃̂]` at each data point, then a GP on the scalar `U` observed through its gradient. The observations are linear in `U`, so this is still exact GP regression. |

So the method is two GP fits that already exist in the package, one sum, and one difference.
Later, one more GP fit with gradient observations. No neural network, no density estimate.

**Dropped: the density estimate.** The first try took `∇log ρ` from a kernel density of the
cloud and set the flux to `μ̂ − 𝐃̂∇log ρ̂`. The density gradient was off by 30–70%, even with
independent samples and the best bandwidth: a density gradient from 500 points is too noisy.
Time reversal avoids it.

## 4. Status

**Stage 1, autonomous systems (done).** Two 2-D test systems with a known answer (rotating
linear SDE; Stuart–Landau limit cycle), `n = 500`. At the flu-like step (`Δt = 0.12`, about
52 samples per loop), the flux error is 23–33% (time reversal), against 33–70% with the
density estimate. Two error sources:

- **Coarse step.** A one-step difference underestimates fast motion; on a rotation it is a
  chord across an arc (about 12% at the flu-like step, more for stiff directions).
- **Short series.** The test series are about as long as 13 flu seasons. The noise from this
  is most of the remaining error.

**Stage 1b (done): bias or noise?** Fitting lags 1 and 2 and extrapolating
(`μ ≈ 2μ̂₁ − μ̂₂`) removes the step bias but adds noise. At the flu-like step, noise wins:
extrapolation never helps. What helps is a longer series: doubling it (about 10 → 20 loops)
cuts the errors to 15–17% for the flux and 15–38% for the landscape. The flu data (about 13
seasons) sits in between, so expect roughly 20–35% error in 2-D. Decision: one-step fits for
flu-like data.

**Seasonal split.** For the moving landscape, the natural "transport" part of the flux is
the ρ-weighted gradient field `∇ψ` (the optimal-transport velocity of the moving cloud), not
a plain Helmholtz split. It comes from a GP on the scalar `ψ` observed through its gradient,
the same tool as for `U`.

**Stage 1c (done): seasonal forcing.** A forced linear SDE, with the week as a raw row of
`z` (as `emb.z` carries it). The method works as is: drop the GP for the week row. Errors
halve from ~10 to ~19 seasons (flux 0.40 → 0.24, landscape 0.64 → 0.29). For ~13 flu seasons,
expect about 30–35% for the flux. The weeks next to the reset add little error.

**Figures.** `experiments/quasipotential/results/fig_fields.png` and `fig_error.png`. Where
the data are dense, the estimated flux and landscape pull sit on the truth. Where data are
sparse (far from a ring, at the edge of a cloud), the drift GP reverts to its prior mean, so
the landscape pull is underestimated: the landscape looks flatter at the edges than it is.

**Next.**

1. `U` and `ψ` by the gradient-observation GP. No maintained Julia package supports gradient
   observations (KernelFunctions.jl PR #508 is a draft), so it is written in the scripts to
   that PR's `DiffPt` interface.
2. Then real embeddings: Lorenz `x(t)`, synthetic SIRS, the flu data.

## Notation

`μ` drift, `μ̄` backward drift, `𝐃` diffusion matrix, `ρ` stationary density,
`U = −log ρ` potential, `J` probability current, `J/ρ` flux, `w` week covariate, `z̃` the
reduced rows of `emb.z`. Hats mark estimates.
