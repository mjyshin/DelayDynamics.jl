## Algorithm specs ##
#
# SciML/MLJ-style strategy objects controlling *how* a GP is fit. These are
# immutable spec (algorithm) objects — the counterpart of the fitted-result
# types (`SOMLHGP`, `DualPCAImprovedMLHGP`, …). Each spec bundles the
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
    MLHGP(; max_iter=20, tol=1e-4)

Kersting (2007) most-likely heteroscedastic GP, fit by an EM loop of `max_iter`
iterations with convergence tolerance `tol`.
"""
struct MLHGP <: NoiseModel
    max_iter::Int
    tol::Float64
end
MLHGP(; max_iter::Int = 20, tol::Real = 1.0e-4) = MLHGP(max_iter, Float64(tol))

"""
    ImprovedMLHGP(; v=1, loo_correct=false)

Zhang & Ni (2020) improved MLHGP. `v` is the moment power used to build the noise
pseudo-targets: `v=1` (default) uses absolute deviations — the most robust choice;
`v=2` uses variance moments. `loo_correct` is passed through to
[`fit(::Type{AbstractImprovedMLHGP})`](@ref) — off by default; see that docstring
before turning it on.
"""
struct ImprovedMLHGP <: NoiseModel
    v::Int
    loo_correct::Bool
end
ImprovedMLHGP(; v::Int = 1, loo_correct::Bool = false) = ImprovedMLHGP(v, loo_correct)

"""
    Heteroscedastic(; v=1, loo_correct=false)

The recommended heteroscedastic noise model. A convenience alias constructor that
returns an [`ImprovedMLHGP`](@ref). It is *not* a distinct type — you cannot dispatch
on `::Heteroscedastic`. This is the default `noise` everywhere.
"""
Heteroscedastic(; v::Int = 1, loo_correct::Bool = false) = ImprovedMLHGP(v, loo_correct)

## Multi-output coupling — how multiple outputs share structure ##

"""
    MultiOutput

Supertype for the output-coupling spec passed as `corr=…`. Concrete specs:

- [`Independent`](@ref) — no coupling; one GP per output (default).
- [`DualPCA`](@ref) — couples both the signal and noise subspaces via PCA.
- [`ResidualPCA`](@ref) — couples only the noise/residual subspace via PCA.
- [`ResidualCopula`](@ref) — couples only the noise through a copula.

The `corr` keyword also accepts `Bool` as a shorthand: `false`→`Independent()`,
`true`→`DualPCA()` (the default correlated model). See [`_as_multioutput`](@ref).
"""
abstract type MultiOutput end

"No output coupling — fit one GP per output."
struct Independent <: MultiOutput end

"""
    DualPCA(; pratio_signal=1.0, pratio_noise=1.0)

Couple outputs through a signal PCA basis and a noise PCA basis. `pratio_signal`/
`pratio_noise` are the explained-variance ratios that set how many signal/noise
principal components are retained.
"""
struct DualPCA <: MultiOutput
    pratio_signal::Float64
    pratio_noise::Float64
end
function DualPCA(; pratio_signal::Real = 1.0, pratio_noise::Real = 1.0)
    DualPCA(Float64(pratio_signal), Float64(pratio_noise))
end

"""
    ResidualPCA(; pratio=1.0, scale=true)

Couple outputs' noise through a principal-component basis of their residuals. `pratio` is
the explained-variance ratio setting how many principal components are retained.
`scale=true` uses the same leave-one-out residuals as [`ResidualCopula`](@ref), each
divided by its output's own noise scale ([`ResidualPCAGP`](@ref)); `scale=false` uses
unscaled residuals ([`ResidualPCAImprovedMLHGP`](@ref) and its noise-model variants).
"""
struct ResidualPCA <: MultiOutput
    pratio::Float64
    scale::Bool
end
function ResidualPCA(; pratio::Real = 1.0, scale::Bool = true)
    ResidualPCA(Float64(pratio), scale)
end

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

"""
    _as_multioutput(corr) -> MultiOutput

Normalize a `corr` argument to a [`MultiOutput`](@ref) spec. Passes specs through
unchanged; maps `false`→`Independent()` and `true`→`DualPCA()`.
"""
_as_multioutput(m::MultiOutput) = m
_as_multioutput(b::Bool) = b ? DualPCA() : Independent()
