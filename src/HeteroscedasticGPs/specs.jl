## Algorithm specs ##
#
# SciML/MLJ-style strategy objects controlling *how* a GP is fit. These are
# immutable spec (algorithm) objects — the counterpart of the fitted-result
# types (`SOMLHGP`, `ResidualPCAGP`, …). Each spec bundles the
# hyperparameters that belong to that strategy, so they no longer clutter the
# `fit`/constructor keyword surface. Consumed by `fit(GaussianProcess, …)` and
# dispatched via multiple dispatch instead of `Symbol` `if/elseif` chains
# (mirrors the `aggregator=Wasserstein()` pattern in propagation/specs.jl).

## Noise model — the per-output / per-PC scalar noise strategy ##

"""
    NoiseModel

Supertype for the noise-model spec passed as `noise=…` to [`fit`](@ref) and the
`Propagator`/`Decoder` constructors. Concrete specs:

- [`Homoscedastic`](@ref) — constant observation noise.
- [`MLHGP`](@ref) — Kersting (2007) most-likely heteroscedastic GP (EM loop).
- [`ImprovedMLHGP`](@ref) — Zhang & Ni (2020) improved MLHGP (moment GP with power `v`).
- [`Heteroscedastic`](@ref) — alias constructor for the recommended heteroscedastic
  model (currently `ImprovedMLHGP`); the default everywhere.
"""
abstract type NoiseModel end

"Constant (homoscedastic) observation noise."
struct Homoscedastic <: NoiseModel end

"""
    MLHGP(; max_iter=20, tol=1e-4, refit=2)

Kersting (2007) most-likely heteroscedastic GP, fit by an EM loop of `max_iter`
iterations with convergence tolerance `tol`. The first `refit` iterations optimize the
noise GP's hyperparameters; later iterations keep them and only update its posterior.
"""
struct MLHGP <: NoiseModel
    max_iter::Int
    tol::Float64
    refit::Int
end
function MLHGP(; max_iter::Int = 20, tol::Real = 1.0e-4, refit::Int = 2)
    MLHGP(max_iter, Float64(tol), refit)
end

"""
    ImprovedMLHGP(; v=1, loo_correct=true)

Zhang & Ni (2020) improved MLHGP. `v` is the moment power used to build the noise
pseudo-targets: `v=1` (default) uses absolute deviations — the most robust choice;
`v=2` uses variance moments. `loo_correct` (default on) studentizes the residuals
before the noise fit; it is passed through to [`fit(::Type{AbstractImprovedMLHGP})`](@ref).
"""
struct ImprovedMLHGP <: NoiseModel
    v::Int
    loo_correct::Bool
end
ImprovedMLHGP(; v::Int = 1, loo_correct::Bool = true) = ImprovedMLHGP(v, loo_correct)

"""
    Heteroscedastic(; v=1, loo_correct=true)

The recommended heteroscedastic noise model. A convenience alias constructor that
returns an [`ImprovedMLHGP`](@ref). It is *not* a distinct type — you cannot dispatch
on `::Heteroscedastic`. This is the default `noise` everywhere.
"""
Heteroscedastic(; v::Int = 1, loo_correct::Bool = true) = ImprovedMLHGP(v, loo_correct)

## Multi-output coupling — how multiple outputs share structure ##

"""
    MultiOutput

Supertype for the output-coupling spec passed as `multi=…`. Concrete specs:

- [`Independent`](@ref) — no coupling; one GP per output (default).
- [`ResidualPCA`](@ref) — couples the noise through an input-dependent Gaussian copula.
- [`ResidualCopula`](@ref) — couples the noise through a constant copula of any family.

"""
abstract type MultiOutput end

"No output coupling — fit one GP per output."
struct Independent <: MultiOutput end

"""
    ResidualPCA(; pratio=1.0)

Couple the outputs' noise through the principal components of their leave-one-out
residuals, each divided by its output's own noise scale (the residuals
[`ResidualCopula`](@ref) uses). `pratio` is the explained-variance ratio setting how many
principal components may vary with the input. See [`ResidualPCAGP`](@ref).
"""
struct ResidualPCA <: MultiOutput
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
struct ResidualCopula{F <: Copulas.Copula} <: MultiOutput
    family::Type{F}
end
ResidualCopula(; family = GaussianCopula) = ResidualCopula(family)

# Return `multi` if it is a `MultiOutput` spec; throw a targeted error for a `Bool`
_check_multi(multi::MultiOutput) = multi
function _check_multi(multi::Bool)
    throw(ArgumentError("`multi` takes a `MultiOutput` spec, not a `Bool`: use " *
                        "`Independent()` or a coupled spec such as `ResidualCopula()`"))
end
