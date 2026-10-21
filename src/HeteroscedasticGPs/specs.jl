## Algorithm specs ##
#
# Strategy objects that select how a GP is fit, dispatched on by `_fit` and `_fit_gp`.

## Noise model — the per-output / per-PC scalar noise strategy ##

"""
    AbstractNoiseModel

Supertype for the noise-model spec passed as `noise=…` to `fit` and the
`Propagator`/`Decoder` constructors. Concrete specs:

- [`Homoscedastic`](@ref) — constant observation noise.
- [`MLHGP`](@ref) — Kersting (2007) most-likely heteroscedastic GP (EM loop).
- [`ImprovedMLHGP`](@ref) — Zhang & Ni (2020) improved MLHGP (moment GP with power `v`).
"""
abstract type AbstractNoiseModel end

"Constant (homoscedastic) observation noise."
struct Homoscedastic <: AbstractNoiseModel end

"""
    MLHGP(; maxiter=20, tol=1e-4, refit=2)

Kersting et al. (2007) most-likely heteroscedastic GP, fit by the EM loop of its
Algorithm 1. Each iteration:

1. Get posterior mean `μ_y`, latent variance `σ²_f` and hat diagonal `H` from the current
   signal GP with per-point noise `D`.
2. Form `g²ᵢ = ½[rᵢ² + σ²_fi + Dᵢ]` from the raw residual `r = y − μ_y`, then
   `zᵢ = log(g²ᵢ) − κ(Hᵢ)` with the Jensen offset [`_log_target_offset`](@ref).
3. Fit a noise GP on `(X, z)`. Iterations after the first `refit` keep its hyperparameters
   and only update its posterior.
4. Predict `g̃²ᵢ = exp(μ_z(xᵢ))` at training points.
5. Refit the signal GP with diagonal noise `Diagonal(g̃²)`.
6. Convergence: `‖log.(g̃²_new) − log.(g̃²_prev)‖ / (‖log.(g̃²_prev)‖ + ϵ) < tol`.

The loop stops after `maxiter` iterations, with a warning (once per session) if step 6 has
not converged. At a training point `σ²_fi = Hᵢ·Dᵢ`, so `E[g²ᵢ] = Dᵢ` with the raw residual;
step 2 removes the offset `κ(Hᵢ)` of `log g²`. See `docs/src/coupled_noise.md` §4.
"""
struct MLHGP <: AbstractNoiseModel
    maxiter::Int
    tol::Float64
    refit::Int
end
function MLHGP(; maxiter::Int = 20, tol::Real = 1.0e-4, refit::Int = 2)
    MLHGP(maxiter, Float64(tol), refit)
end

"""
    ImprovedMLHGP(; v=1, loo_correct=true, l_min=0.5)

Zhang & Ni (2020) improved most-likely heteroscedastic GP:

1. Fit a homoscedastic signal GP `gp_1` on `(X, y)`.
2. Form pseudo-targets `zᵢ = |rᵢ|ᵛ` from the residual `rᵢ = yᵢ − μ_1(xᵢ)`. If
   `loo_correct=true` (default), `r` is first studentized, `rᵢ/√(1−Hᵢᵢ)` (see
   [`_hat_diag`](@ref)/[`_studentize_residual`](@ref)).
3. Fit a homoscedastic noise GP `gp_2` on `(X, z)`, the absolute `v`-th moment. Each of its
   lengthscales is at least `l_min` times the median pairwise spacing of the training inputs
   along that input.
4. Recover per-point noise stds `ϵᵢ = (μ_2(xᵢ) · s_v)^(1/v)`
   ([`moment_to_noise_var`](@ref)), at least [`default_noise_sd_min`](@ref) times the noise
   GP's global level.
5. Refit the signal GP with the recovered diagonal noise.

`v=1` (default) uses absolute deviations, `v=2` variance moments.

`loo_correct`: `μ_1(xᵢ)` is `gp_1`'s own posterior mean at its own training points, so
the raw `rᵢ` has variance `ϵ²(1−Hᵢᵢ)`, not `ϵ²`. The studentized residual has variance
`ϵ²` exactly under `gp_1`'s model and stays Gaussian, so `s_v` applies to it unchanged.
Zhang & Ni (2020) do not correct for this. On synthetic data with `N=100` it moves 90%
held-out coverage from 0.888 to 0.900. Pass `loo_correct=false` for the paper's raw
residual. See `docs/src/coupled_noise.md` §4 for the derivation and its limits.

`l_min` (≥ 0; `0` turns it off): the targets `|rᵢ|ᵛ` are very noisy (coefficient of
variation ≈ 0.76 for `v = 1`), and without a bound the noise GP can reach optima with very
short lengthscales that follow single residuals. Which optimum it reaches then depends on the
start. The bound removes them. In tests on multi-input data (n = 100–1000), `0.5` gave a
held-out log score on average not worse than no bound in every test case, and it removed
most of the start dependence; `0.25` was worse; `1.0` was better when the noise varies
smoothly but worse for a localized noise feature. Lower it if the noise can change within
half a typical input spacing. If at least half the pairs of inputs share a value along an
input, the median spacing is 0 and that input has no bound. The same bound applies to the
noise GPs of [`ResidualPCA`](@ref).
"""
struct ImprovedMLHGP <: AbstractNoiseModel
    v::Int
    loo_correct::Bool
    l_min::Float64
end
function ImprovedMLHGP(; v::Int = 1, loo_correct::Bool = true, l_min::Real = 0.5)
    v > 0 || throw(ArgumentError("absolute-moment order v must be positive, got $v"))
    (isfinite(l_min) && l_min >= 0) ||
        throw(ArgumentError("l_min must be finite and ≥ 0, got $l_min"))
    ImprovedMLHGP(v, loo_correct, Float64(l_min))
end

## Multi-output coupling — how multiple outputs share structure ##

"""
    AbstractMultiOutput

Supertype for the output-coupling spec passed as `multi=…`. Concrete specs:

- [`Independent`](@ref) — no coupling; one GP per output (default).
- [`ResidualPCA`](@ref) — couples the noise through an input-dependent Gaussian copula.
- [`ResidualCopula`](@ref) — couples the noise through a constant copula of any family.

"""
abstract type AbstractMultiOutput end

"No output coupling — fit one GP per output."
struct Independent <: AbstractMultiOutput end

"""
    ResidualPCA(; pratio=1.0)

Couple the outputs' noise through the principal components of their leave-one-out
residuals, each divided by its output's own noise scale (the residuals
[`ResidualCopula`](@ref) uses). `pratio` is the explained-variance ratio setting how many
principal components may vary with the input. See [`ResidualPCAGP`](@ref).
"""
struct ResidualPCA <: AbstractMultiOutput
    pratio::Float64
end
ResidualPCA(; pratio::Real = 1.0) = ResidualPCA(Float64(pratio))

"""
    ResidualCopula(; family=GaussianCopula)

Couple the outputs' noise through a copula of type `family` (a Copulas.jl copula type,
e.g. `GaussianCopula` or `TCopula`), fit to the leave-one-out residuals of independent
per-output GPs. See [`ResidualCopulaGP`](@ref).

!!! note
    Under Copulas 0.1.33 (the newest release compatible with this package's Optim 1
    dependency, which UMAP.jl pins), fitting a `TCopula` takes tens of seconds for three
    or more outputs, and each fitted `ν` is a new type that recompiles prediction once.
    The default `GaussianCopula` has neither cost.
"""
struct ResidualCopula{F <: Copulas.Copula} <: AbstractMultiOutput
    family::Type{F}
end
ResidualCopula(; family = GaussianCopula) = ResidualCopula(family)

# Return `multi` if it is a `AbstractMultiOutput` spec; throw a targeted error for a `Bool`
_check_multi(multi::AbstractMultiOutput) = multi
function _check_multi(multi::Bool)
    throw(ArgumentError("`multi` takes a `AbstractMultiOutput` spec, not a `Bool`: use " *
                        "`Independent()` or a coupled spec such as `ResidualCopula()`"))
end
