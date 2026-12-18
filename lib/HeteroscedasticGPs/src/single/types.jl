## Homoscedastic GP ##

"""
    HomoscedasticGP{T, P, Po, Θ, K}

Single-output GP with constant additive Gaussian noise of standard deviation `θ.ϵ` on `P`
inputs. Holds the `AbstractGPs.PosteriorGP` `ρ`, the fitted hyperparameters `θ`, the
log-marginal-likelihood `lml` at the optimum, the `kernel`, and the training data `X`, `y`.
Fit one with `fit(Homoscedastic(; …), X, y)`.
"""
struct HomoscedasticGP{T <: AbstractFloat, P, Po <: AbstractGPs.PosteriorGP,
    Θ <: NamedTuple, K <: Kernel} <: AbstractPredictiveGP{T}
    ρ::Po
    θ::Θ
    lml::T
    kernel::K
    X::Matrix{T}              # training inputs  (P × n) — retained for serialization
    y::Vector{T}              # training targets (n)     — retained for serialization

    function HomoscedasticGP{T, P}(
            ρ::Po, θ::Θ,
            lml::T,
            kernel::K,
            X::AbstractMatrix{T},
            y::AbstractVector{T}
    ) where {T <: AbstractFloat, P, Po <: AbstractGPs.PosteriorGP, Θ <: NamedTuple,
            K <: Kernel}
        length(ρ.data.x[1]) == P || throw(
            DimensionMismatch(
            "PosteriorGP has input dimension $(length(ρ.data.x[1])) but P=$P"
        )
        )
        size(X, 1) == P || throw(
            DimensionMismatch(
            "X has $(size(X, 1)) rows, expected P=$P"
        )
        )
        size(X, 2) == length(y) || throw(
            DimensionMismatch(
            "X has $(size(X, 2)) columns but y has $(length(y)) entries"
        )
        )
        return new{T, P, Po, Θ, K}(ρ, θ, lml, kernel, Matrix{T}(X), Vector{T}(y))
    end
end
function HomoscedasticGP(
        ρ::AbstractGPs.PosteriorGP, θ::NamedTuple, lml::Real, kernel::Kernel,
        X::AbstractMatrix, y::AbstractVector
)
    T = typeof(float(lml))
    P = length(ρ.data.x[1])
    HomoscedasticGP{T, P}(ρ, θ, T(lml), kernel, Matrix{T}(X), Vector{T}(y))
end

"""
    (gp::HomoscedasticGP)(X::AbstractVector, jitter::Real = false) -> FiniteGP

Evaluate the predictive distribution at the query points `X`, as an `AbstractGPs.FiniteGP`
with noise `θ.ϵ² + jitter`. `X` is a vector of points, as in AbstractGPs (`ColVecs(M)`,
`RowVecs(M)`, a vector of vectors, or a vector of reals for `P = 1`); one point `z` is
`gp([z])`.

`jitter` defaults to `false`, not `0.0`, so it does not promote a `Float32` GP to `Float64`.
`_indep_rand` raises it to retry sampling on `PosDefException`.
"""
function (gp::HomoscedasticGP)(X::AbstractVector, jitter::Real = false)
    gp.ρ(X, gp.θ.ϵ^2 + eltype(gp)(jitter))
end

# Observation-noise variance ϵ² at training points / at `X`
_train_noise_var(gp::HomoscedasticGP) = gp.θ.ϵ^2
_noise_var(gp::HomoscedasticGP, X::AbstractVector) = fill(gp.θ.ϵ^2, length(X))

## Heteroscedastic GP ##

# The signal of a `HeteroscedasticGP`: the posterior under per-point training noise (`θ.ϵ`
# is a vector), with the fields `save_gp` stores. It is not a GP on its own: the noise at
# new inputs comes from the noise GP.
struct _SignalPosterior{T <: AbstractFloat, Po <: AbstractGPs.PosteriorGP,
    Θ <: NamedTuple, K <: Kernel}
    ρ::Po
    θ::Θ
    lml::T
    kernel::K
    X::Matrix{T}
    y::Vector{T}
end

"""
    HeteroscedasticGP{T, P, N, S, G}

Single-output GP whose noise variance depends on the input. `signal` is the signal
posterior under per-point training noise (`signal.ρ`, `signal.θ` with a vector `θ.ϵ`,
`signal.lml`), `noise` a homoscedastic GP that predicts the noise at new inputs, and `spec` the
[`MLHGP`](@ref) or [`ImprovedMLHGP`](@ref) that fit it:

- `MLHGP`: `noise` models `log ϵ²`, so `ϵ²(x) = exp(μ_noise(x))`.
- `ImprovedMLHGP`: `noise` models the absolute `spec.v`-th residual moment, converted by
  [`moment_to_noise_var`](@ref).

Fit one with `fit(ImprovedMLHGP(; …), X, y)` or `fit(MLHGP(; …), X, y)`.
"""
struct HeteroscedasticGP{T <: AbstractFloat, P, N <: Union{MLHGP, ImprovedMLHGP},
    S <: _SignalPosterior{T}, G <: HomoscedasticGP{T, P}} <: AbstractPredictiveGP{T}
    signal::S
    noise::G
    spec::N

    function HeteroscedasticGP(signal::S,
            noise::G,
            spec::N) where {T, P,
            N <: Union{MLHGP, ImprovedMLHGP}, S <: _SignalPosterior{T},
            G <: HomoscedasticGP{T, P}}
        return new{T, P, N, S, G}(signal, noise, spec)
    end
end

"""
    (gp::HeteroscedasticGP)(X::AbstractVector, jitter::Real = false) -> FiniteGP

Evaluate the predictive distribution at `X`, as an `AbstractGPs.FiniteGP` of the signal
posterior with diagonal noise `ϵ²(x) + jitter` predicted by the noise GP. `jitter` is as
for [`HomoscedasticGP`](@ref).
"""
function (gp::HeteroscedasticGP)(X::AbstractVector, jitter::Real = false)
    gp.signal.ρ(X, Diagonal(_noise_var(gp, X) .+ eltype(gp)(jitter)))
end

function _noise_var(gp::HeteroscedasticGP{T, P, <:MLHGP}, X::AbstractVector) where {T, P}
    exp.(mean(gp.noise.ρ(X)))
end
function _noise_var(
        gp::HeteroscedasticGP{T, P, <:ImprovedMLHGP}, X::AbstractVector) where {T, P}
    v = gp.spec.v
    s_v = eltype(gp)(correction_factor(v))
    max.(moment_to_noise_var(mean(gp.noise.ρ(X)), v, s_v), _noise_var_min(gp.noise, v, s_v))
end

_train_noise_var(gp::HeteroscedasticGP) = gp.signal.θ.ϵ .^ 2

## Shared single-output interface ##

const _SingleOutputGP = Union{HomoscedasticGP, HeteroscedasticGP}

"""
    latent(gp::HomoscedasticGP) -> AbstractGPs.PosteriorGP
    latent(gp::HeteroscedasticGP) -> AbstractGPs.PosteriorGP

Return the AbstractGPs `PosteriorGP` of the latent function `f`, without observation noise.
"""
latent(gp::HomoscedasticGP) = gp.ρ
latent(gp::HeteroscedasticGP) = gp.signal.ρ

Base.size(::Union{HomoscedasticGP{T, P}, HeteroscedasticGP{T, P}}) where {T, P} = (P, 1)
