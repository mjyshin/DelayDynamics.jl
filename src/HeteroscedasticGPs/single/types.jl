## Homoscedastic GP ##

"""
    SOHomoscedasticGP{T, P}

A single-output, homoscedastic Gaussian process predictor. It has a GP signal with
constant additive Gaussian noise of standard deviation `θ.ϵ`. It wraps an
`AbstractGPs.PosteriorGP`, plus the fitted hyperparameter `NamedTuple` and the
log-marginal-likelihood at the optimum.
"""
struct SOHomoscedasticGP{T <: AbstractFloat, P} <: AbstractHomoscedasticGP{T}
    ρ::AbstractGPs.PosteriorGP
    θ::NamedTuple
    lml::T
    kernel::Kernel
    X::Matrix{T}              # training inputs  (P × n) — retained for serialization
    y::Vector{T}              # training targets (n)     — retained for serialization

    function SOHomoscedasticGP{T, P}(
            ρ::AbstractGPs.PosteriorGP,
            θ::NamedTuple,
            lml::T,
            kernel::Kernel,
            X::AbstractMatrix{T},
            y::AbstractVector{T}
    ) where {T <: AbstractFloat, P}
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
        return new{T, P}(ρ, θ, lml, kernel, Matrix{T}(X), Vector{T}(y))
    end
end
function SOHomoscedasticGP(
        ρ::AbstractGPs.PosteriorGP, θ::NamedTuple, lml::Real, kernel::Kernel,
        X::AbstractMatrix, y::AbstractVector
)
    T = typeof(float(lml))
    P = length(ρ.data.x[1])
    SOHomoscedasticGP{T, P}(ρ, θ, T(lml), kernel, Matrix{T}(X), Vector{T}(y))
end

indim(::SOHomoscedasticGP{T, P}) where {T, P} = P
outdim(::SOHomoscedasticGP) = 1

## Callable (JuliaGPs style) ##

"""
    (gp::SOHomoscedasticGP)(vecs::AbstractVector{<:AbstractVector}, δ::Real = false) -> FiniteGP

Evaluate the predictive distribution at the query inputs `vecs` (e.g. `ColVecs(X)` or
`RowVecs(X)`). Returns an `AbstractGPs.FiniteGP` with homoscedastic noise `θ.ϵ²`. This
lets `mean`, `var`, `rand`, `marginals`, `logpdf`, etc. all work via AbstractGPs.

An optional trailing `δ` (default `false`, i.e. no jitter) adds uniform jitter to the
noise variance before building the `FiniteGP`. `_indep_rand`/`_dec_gp_rand` use this to
retry sampling with escalating jitter on `PosDefException`. The default is `false`, not
`0`/`0.0`, so it never silently promotes a `Float32`-precision GP's arithmetic to `Float64`.
"""
function (gp::SOHomoscedasticGP)(X::AbstractVector{<:AbstractVector}, δ::Real = false)
    gp.ρ(X, gp.θ.ϵ^2 + eltype(gp)(δ))
end

# Signal posterior, and observation-noise variance ϵ² at training points / at `X`
_signal_post(gp::SOHomoscedasticGP) = gp.ρ
_train_noise_var(gp::SOHomoscedasticGP) = gp.θ.ϵ^2
_noise_var(gp::SOHomoscedasticGP, X::AbstractVector) = fill(gp.θ.ϵ^2, length(X))

## AbstractMLHGP ##

"""
    AbstractMLHGP{T<:AbstractFloat}

Abstract family type for most-likely-heteroscedastic-GP predictors (Kersting et al.
2007). Concrete subtypes: [`SOMLHGP`](@ref) (single-output) and [`AbstractMOMLHGP`](@ref)
(multi-output, abstract parent of `IndependentMLHGP` and `ResidualPCAMLHGP`).

Use `fit(AbstractMLHGP, X, y)` for SO or `fit(AbstractMLHGP, X, Y)` for MO.
"""
abstract type AbstractMLHGP{T <: AbstractFloat} <: AbstractHeteroscedasticGP{T} end

"""
    SOMLHGP{T, P}

Heteroscedastic GP fit via the most-likely-heteroscedastic-GP algorithm
(Kersting et al. 2007, Algorithm 1). Uses an EM-like loop that iteratively
estimates per-point noise variances from Bayesian residuals.

Two homoscedastic GPs are trained:
- `signal`: final heteroscedastic signal GP (G3 in the paper), with per-point
  diagonal noise `Diagonal(g̃²)`
- `noise`: GP on `(X, log(g²))` from the last EM iteration, for predicting
  log noise variances at new inputs

# Fields
- `signal::SOHomoscedasticGP{T, P}`
- `noise::SOHomoscedasticGP{T, P}`

See also [`SOImprovedMLHGP`](@ref) for a non-iterative, approximately unbiased
alternative (Zhang & Ni 2020).
"""
struct SOMLHGP{T <: AbstractFloat, P} <: AbstractMLHGP{T}
    signal::SOHomoscedasticGP{T, P}
    noise::SOHomoscedasticGP{T, P}
end

indim(::SOMLHGP{T, P}) where {T, P} = P
outdim(::SOMLHGP) = 1

## Callable (JuliaGPs style) ##

"""
    (gp::SOMLHGP)(X::AbstractVector{<:AbstractVector}, δ::Real = false) -> FiniteGP

Evaluate the predictive distribution at `X` (e.g. `ColVecs(X_mat)` or `RowVecs(X_mat)`).
The noise GP predicts the het noise `ϵ²` at each query point as `exp(μ_log_noise(x))`.
This value is used as diagonal noise for the signal posterior.

An optional trailing `δ` (default `false`, i.e. no jitter) adds uniform jitter to the
noise diagonal before building the `FiniteGP`. `_indep_rand`/`_dec_gp_rand` use this to
retry sampling with escalating jitter on `PosDefException`. The default is `false`, not
`0`/`0.0`, so it never silently promotes a `Float32`-precision GP's arithmetic to `Float64`.
"""
function (gp::SOMLHGP)(X::AbstractVector{<:AbstractVector}, δ::Real = false)
    gp.signal.ρ(X, Diagonal(_noise_var(gp, X) .+ eltype(gp)(δ)))
end

# Re-evaluating a kernel at new query points re-runs `kappa`, which for some kernels
# (e.g. Matern32Kernel's bare `sqrt(3)`) doesn't preserve the input eltype — cast back
# to the GP's own precision rather than trust whatever the kernel happened to return.
function _noise_var(gp::SOMLHGP, X::AbstractVector)
    eltype(gp).(max.(0, exp.(mean(gp.noise.ρ(X)))))
end

## Improved AbstractMLHGP ##

"""
    AbstractImprovedMLHGP{T<:AbstractFloat}

Abstract family type for improved most-likely-heteroscedastic-GP predictors
(Zhang & Ni 2020). Concrete subtypes: [`SOImprovedMLHGP`](@ref) (single-output)
and [`AbstractMOImprovedMLHGP`](@ref) (multi-output, abstract parent of
`IndependentImprovedMLHGP`, [`ResidualPCAImprovedMLHGP`](@ref), and
[`DualPCAImprovedMLHGP`](@ref)).

Use `fit(AbstractImprovedMLHGP, X, y)` for SO or `fit(AbstractImprovedMLHGP, X, Y)` for MO.
"""
abstract type AbstractImprovedMLHGP{T <: AbstractFloat} <: AbstractHeteroscedasticGP{T} end

"""
    SOImprovedMLHGP{T, P}

Heteroscedastic GP fit via the improved most-likely-heteroscedastic-GP method
(Zhang & Ni 2020), a refinement of the original AbstractMLHGP (Kersting et al. 2007).

Two homoscedastic GPs are trained:
- `signal`: GP on `(X, y)` for the conditional mean
- `noise`: GP on `(X, |y - μ(X)|ᵛ)` for the conditional `v`-th absolute moment of
  the residuals. The noise std at any new query is recovered via the
  [`correction_factor`](@ref) of the absolute moment of a Gaussian.

# Fields
- `signal::SOHomoscedasticGP{T, P}`
- `noise::SOHomoscedasticGP{T, P}`
- `v::Int`: absolute-moment order (`v=1` absolute residual, default, most robust;
  `v=2` squared residual)

See also [`SOMLHGP`](@ref) for the original iterative algorithm.
"""
struct SOImprovedMLHGP{T <: AbstractFloat, P} <: AbstractImprovedMLHGP{T}
    signal::SOHomoscedasticGP{T, P}
    noise::SOHomoscedasticGP{T, P}
    v::Int

    function SOImprovedMLHGP(
            signal::SOHomoscedasticGP{T, P},
            noise::SOHomoscedasticGP{T, P},
            v::Int
    ) where {T, P}
        v > 0 || throw(ArgumentError("absolute-moment order v must be positive, got $v"))
        return new{T, P}(signal, noise, v)
    end
end

indim(::SOImprovedMLHGP{T, P}) where {T, P} = P
outdim(::SOImprovedMLHGP) = 1

## Callable (JuliaGPs style) ##

"""
    (gp::SOImprovedMLHGP)(X::AbstractVector{<:AbstractVector}, δ::Real = false) -> FiniteGP

Evaluate the predictive distribution at `X` (e.g. `ColVecs(X_mat)` or `RowVecs(X_mat)`).
The noise GP predicts the het noise `ϵ²` at each query point, using the
[`correction_factor`](@ref). This value is used as diagonal noise for the signal
posterior.

An optional trailing `δ` (default `false`, i.e. no jitter) adds uniform jitter to the
noise diagonal before building the `FiniteGP`. `_indep_rand`/`_dec_gp_rand` use this to
retry sampling with escalating jitter on `PosDefException`. The default is `false`, not
`0`/`0.0`, so it never silently promotes a `Float32`-precision GP's arithmetic to `Float64`.
"""
function (gp::SOImprovedMLHGP)(X::AbstractVector{<:AbstractVector}, δ::Real = false)
    gp.signal.ρ(X, Diagonal(_noise_var(gp, X) .+ eltype(gp)(δ)))
end

# Eltype cast back to the GP's precision for the same reason as `_noise_var(::SOMLHGP, X)`.
function _noise_var(gp::SOImprovedMLHGP, X::AbstractVector)
    s_v = eltype(gp)(correction_factor(gp.v))
    eltype(gp).(moment_to_noise_var(mean(gp.noise.ρ(X)), gp.v, s_v))
end

_signal_post(gp::Union{SOMLHGP, SOImprovedMLHGP}) = gp.signal.ρ
_train_noise_var(gp::Union{SOMLHGP, SOImprovedMLHGP}) = gp.signal.θ.ϵ .^ 2

## SO union alias ##

"""
    SOGaussianProcess

Union of all single-output (SO) GP concrete types: [`SOHomoscedasticGP`](@ref),
[`SOMLHGP`](@ref), and [`SOImprovedMLHGP`](@ref).

Useful for dispatch and `isa` checks across all SO GPs:

```julia
gp isa SOGaussianProcess   # true for any SO GP
```
"""
const SOGaussianProcess = Union{SOHomoscedasticGP, SOMLHGP, SOImprovedMLHGP}
