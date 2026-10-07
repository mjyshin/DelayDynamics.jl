# Quasipotential (landscape + flux) dynamics in phase space — plan

Status: PLAN ONLY (2026-10-07). Nothing is implemented. This branch may not merge.

## 1. Idea

Learn the phase-space dynamics of `z(t)` as a drift with two parts:

- a **landscape** part, set by the stationary density `ρ(z)` of the phase-space cloud;
- a **flux** (circulation) part, which moves trajectories around the cloud without changing
  `ρ`.

A model built this way has `ρ` as its stationary law by construction. Long rollouts then stay
on the cloud, and the potential `U(z) = −log ρ(z)` and the flux field give a picture of the
attractor that we can interpret. This plan calls the potential `U(z)` everywhere.

## 2. Correct mathematics (corrections to the source note)

The source note mixes two different decompositions. This plan uses the exact one.

**Exact potential–flux decomposition** (Wang, Xu & Wang, PNAS 2008; Graham 1989). Take the
Itô SDE `dz = b(z) dt + σ(z) dW`, with diffusion matrix `𝐃 = σσᵀ/2`. The Fokker–Planck
equation is `∂ρ/∂t = −∇·J`, with probability current `J = bρ − ∇·(𝐃ρ)`. At stationarity,
`∇·J = 0`. Solve for the drift:

    b = 𝐃∇log ρ + ∇·𝐃 + J/ρ,      ∇·J = 0.

With constant isotropic `𝐃 = D·I` and `U = −log ρ`, this is `b = −D∇U + J/ρ`. This holds for
any noise level, not only small noise.

**Freidlin–Wentzell quasipotential** is the small-noise limit `U(z) ≈ ϵ⁻¹U₀(z)`, so
`ρ ≈ exp(−U₀/ϵ)`. Only in that limit does `b = −∇U₀ + ℓ` with `∇U₀·ℓ = 0` hold. Our noise is not small (flu data), so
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

The drift is **linear in `A`**. A GP prior on `A` therefore gives a GP prior on `b` (a
derivative kernel). Given `ρ̂` and `𝐃̂`, the fit is exact GP regression on increments. No
ODE/SDE solver is needed in the training loop.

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
- **Seasonal forcing.** A forced system has no autonomous stationary law in `z`. A landscape
  exists only on `(z, phase of year)`, unless the delay window already covers the season.

## 4. Stages (each stage has a go/no-go gate)

Keep compute small: one Julia process, BLAS threads = 1, small `n`. State the plan before
each run.

### Stage 0 — decide the goal (user)

Pick the main aim. It sets the success test.

- (a) A diagnostic picture of the attractor (landscape + flux) for the paper.
- (b) Stable long rollouts that stay on the cloud.
- (c) Better short-horizon forecasts (WIS, coverage).

(a) is cheap and low risk. (c) is the least likely to work, given the 2026-10-03 findings.

### Stage 1 — validate on a known system

Use a 2-D linear SDE with rotation: `dz = −(I − ωR)z dt + √(2D) dW`, with `R` the 90°
rotation. Its `ρ` is Gaussian and its flux is known in closed form. Then use a nonlinear
case: a noisy limit cycle (Stuart–Landau with noise), with a ring-shaped `ρ`.

Steps:

1. Simulate with StochasticDiffEq.jl (`SDEProblem`, `EM()` at fine `dt`), sample at a
   coarse `Δt`.
2. Estimate `ρ̂` and `∇log ρ̂` (Section 5).
3. Estimate `b̂` and `𝐃̂` from increments: `b̂ ≈ E[Δz]/Δt`, `𝐃̂ ≈ Cov(Δz)/(2Δt)`. Use the
   existing phase delta propagator GPs (`z' = z + f(z)`) for this.
4. Compute the flux `Ĵ/ρ̂ = b̂ − 𝐃̂∇log ρ̂ − ∇·𝐃̂`. Compare with the truth.
5. Vary `Δt`. The Euler estimate of `b` has `O(Δt)` bias. Find the largest `Δt` where the
   flux is still correct, and compare it with weekly sampling relative to the flu time
   scale.

Gate: the flux error is small at the `Δt` that matches our data. If not, stop here.

### Stage 2 — diagnostic on real embeddings (aim a)

Take a fitted `DataSpace`/`PhaseSpace` (PCA reducer, `m = 2` first) on:

- Lorenz `x` with observation noise;
- synthetic seasonally forced SIRS (log y);
- the flu data.

Plot `U = −log ρ̂` as contours and `Ĵ/ρ̂` as arrows. Report the fraction of `|b̂|²` that
the flux carries, and check `∇·Ĵ ≈ 0` as a consistency test. This needs no new model. It
only re-uses fitted GPs and adds a density estimate.

Gate: the pictures are stable across bandwidths and refits. If the flux changes a lot with
the bandwidth, the picture is not useful.

### Stage 3 — structural model (aims b and c)

Model: `b(z) = 𝐃̂∇log ρ̂ + ∇·𝐃̂ + (∇·A)/ρ̂`, with a GP prior on each free entry of `A`.

1. Fit `A` by exact GP regression on `ρ̂·(Δz/Δt − 𝐃̂∇log ρ̂ − ∇·𝐃̂)`. Use the induced derivative
   kernel. Noise from the existing heteroscedastic fit.
2. Simulate with StochasticDiffEq.jl: drift `b`, diffusion from the existing noise model
   (copula-correlated noise gives a full `σ(z)`). Decode with the existing `Decoder`.
3. Compare with the current phase delta propagator on held-out data:
   - WIS and 50/80/95% coverage at horizons 1–4;
   - long-run stationary law (energy distance to the training cloud) and the ACF;
   - **the key test**: one atypical season (attack rate ~1.5–1.8×). Does coverage drop
     compared to the current model?

Gate (aim c): no loss in coverage on the atypical season, and WIS no worse elsewhere.
Gate (aim b): long rollouts stay on the cloud where the current model drifts off.

### Stage 4 — integration (only if a gate passes)

A new phase propagator spec beside `DeltaMode`/`ValueMode`. Name and keywords follow the
keyword naming rule. Its own review and sign-off, as for other new options.

## 5. Dependencies (CONTRIBUTING.md: use standard packages)

| Need | Candidate | Note |
| --- | --- | --- |
| SDE simulation | StochasticDiffEq.jl (SciML) | `OrdinaryDiffEq.jl` covers only the drift-only (ODE) case. |
| Density in `m ≤ 2` | KernelDensity.jl | Only 1-D and 2-D. |
| Density / score in `m > 2` | to research | Options: the kernel density that `DiffusionMaps` already computes; a maintained KDE package; score matching. Write our own only for a named reason. |
| Derivative (div-free) GP kernels | to research | Check JuliaGPs for derivative kernels first. Reference: Berlinghieri et al., "Gaussian processes at the Helm(holtz)", ICML 2023 (curl-free + div-free GP kernels); Jidling et al. 2017, linearly constrained GPs. |
| Gradients of `ρ̂`, `𝐃̂` | existing AD (Zygote) | Not ForwardDiff through `cholesky`. |
| Training through a solver | not needed | Increment regression avoids it. SciMLSensitivity.jl only if Stage 3 needs trajectory matching. |

## 6. Known risks

- `ρ̂` near the edge of the cloud: `∇log ρ̂` grows large and `1/ρ̂` blows up. The model needs a
  floor or a tempered density. Any floor needs an empirical stress test before we keep it.
- Weekly `Δt` may be too coarse for a continuous-time drift (Stage 1 measures this).
- The phase SDE ignores that the current pipeline re-encodes `z` from forecast `y`. A phase
  model must decode `y` at the end only, as the phase propagators already do.
- No missing data may cross into the submodules (filter upstream).

## 7. Open questions for the user

1. Which aim (a, b, c) comes first?
2. Is `m = 2` with PCA acceptable for Stages 1–2?
3. For seasonal data: use `(z, phase of year)`, or rely on the delay window?

## References

- Freidlin & Wentzell, *Random Perturbations of Dynamical Systems* (1984; 3rd ed. 2012).
- Graham, "Macroscopic potentials, bifurcations and noise in dissipative systems" (1989).
- Wang, Xu & Wang, "Potential landscape and flux framework of nonequilibrium networks",
  PNAS 105 (2008).
- Zhou, Aliyu, Aurell & Huang, "Quasi-potential landscape in complex multi-stable systems",
  J. R. Soc. Interface (2012).
- Berlinghieri et al., "Gaussian processes at the Helm(holtz)", ICML (2023).
- Jidling, Wahlström, Wills & Schön, "Linearly constrained Gaussian processes", NeurIPS (2017).
