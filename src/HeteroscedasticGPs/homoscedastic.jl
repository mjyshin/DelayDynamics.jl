## GP type hierarchy ##

"""
    GaussianProcess{T<:AbstractFloat}

Unified abstract root for all GP predictors — both single-output (SO) and
multi-output (MO). `T` is the floating-point precision.
"""
abstract type GaussianProcess{T <: AbstractFloat} end

Base.eltype(::GaussianProcess{T}) where {T} = T

"""
    AbstractHomoscedasticGP{T<:AbstractFloat}

Abstract family type for all homoscedastic GPs — those with constant (non-input-
dependent) noise. Concrete subtypes are [`SOHomoscedasticGP`](@ref) (single-output)
and [`AbstractMOHomoscedasticGP`](@ref) (multi-output, abstract parent of
`IndependentHomoscedasticGP`).

Use `fit(AbstractHomoscedasticGP, X, y)` for SO or `fit(AbstractHomoscedasticGP, X, Y)` for MO.
"""
abstract type AbstractHomoscedasticGP{T <: AbstractFloat} <: GaussianProcess{T} end

"""
    AbstractMOHomoscedasticGP{T, P, D}

Abstract supertype for multi-output homoscedastic GP predictors. `T` = float type,
`P` = input dimension, `D` = number of outputs.

Concrete subtype: [`IndependentHomoscedasticGP`](@ref).
"""
abstract type AbstractMOHomoscedasticGP{T <: AbstractFloat, P, D} <: AbstractHomoscedasticGP{T} end

indim(::AbstractMOHomoscedasticGP{T, P}) where {T, P} = P
outdim(::AbstractMOHomoscedasticGP{T, P, D}) where {T, P, D} = D


## Input type alias ##

"""
    _GPInput

Accepted input forms for X and Y in GP fit functions. Covers raw matrices (with
ambiguity warning), ColVecs/RowVecs wrappers, plain vectors (treated as P=1 or D=1),
and Vector{Vector}.
"""
const _GPInput = Union{AbstractMatrix{<:Real}, AbstractVector}

## Homoscedastic GP ##

"""
    SOHomoscedasticGP{T, P}

A single-output, homoscedastic Gaussian process predictor: GP signal with constant
additive Gaussian noise of standard deviation `θ.ϵ`. Wraps an `AbstractGPs.PosteriorGP`
plus the fitted hyperparameter `NamedTuple` and the log-marginal-likelihood at the
optimum.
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
            y::AbstractVector{T},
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
SOHomoscedasticGP(
    ρ::AbstractGPs.PosteriorGP, θ::NamedTuple, lml::Real, kernel::Kernel,
    X::AbstractMatrix, y::AbstractVector
) = begin
    T = typeof(float(lml))
    P = length(ρ.data.x[1])
    SOHomoscedasticGP{T, P}(ρ, θ, T(lml), kernel, Matrix{T}(X), Vector{T}(y))
end

indim(::SOHomoscedasticGP{T, P}) where {T, P} = P
outdim(::SOHomoscedasticGP) = 1


## Callable (JuliaGPs style) ##

"""
    (gp::SOHomoscedasticGP)(vecs::AbstractVector{<:AbstractVector}) -> FiniteGP

Evaluate the predictive distribution at the query inputs `vecs` (e.g. `ColVecs(X)` or
`RowVecs(X)`). Returns an `AbstractGPs.FiniteGP` with homoscedastic noise `θ.ϵ²` so that
`mean`, `var`, `rand`, `marginals`, `logpdf`, etc. all work via AbstractGPs.
"""
(gp::SOHomoscedasticGP)(X::AbstractVector{<:AbstractVector}) = gp.ρ(X, gp.θ.ϵ^2)


## Input normalization helper ##
#
# All `fit` methods call `_to_colmajor` at entry so that:
#   - raw AbstractMatrix  → @warn + use as-is (column-major assumed)
#   - ColVecs(X)          → extract underlying P×n matrix, no warning
#   - RowVecs(X)          → transpose to P×n, no warning
#   - generic Vector{Vector} → hcat to P×n, no warning

function _to_colmajor(X::AbstractMatrix{<:Real})
    @warn "Passing a raw `AbstractMatrix` for X is ambiguous. " *
        "Use `ColVecs(X)` for column-major or `RowVecs(X)` for row-major inputs " *
        "to suppress this warning."
    return X
end
_to_colmajor(v::ColVecs) = v.X                      # P×n — already column-major
_to_colmajor(v::RowVecs) = permutedims(v.X)         # n×P → P×n
_to_colmajor(v::AbstractVector{<:AbstractVector}) = reduce(hcat, v)
_to_colmajor(v::AbstractVector{<:Real}) = reshape(v, 1, length(v))   # P=1 scalar input


## Y-target normalisation (same convention as _to_colmajor but with Y label in warning) ##

function _to_colmajor_y(Y::AbstractMatrix{<:Real})
    @warn "Passing a raw `AbstractMatrix` for Y is ambiguous. " *
        "Use `ColVecs(Y)` for column-major or `RowVecs(Y)` for row-major targets " *
        "to suppress this warning."
    return Y
end
_to_colmajor_y(v::ColVecs) = v.X
_to_colmajor_y(v::RowVecs) = permutedims(v.X)
_to_colmajor_y(v::AbstractVector{<:AbstractVector}) = reduce(hcat, v)
_to_colmajor_y(v::AbstractVector{<:Real}) = reshape(v, 1, length(v))


## GP-building primitives ##

build_prior(k::Kernel, θ::NamedTuple) =
    GP(θ.m, θ.σ^2 * with_lengthscale(k, θ.l))

build_post(k::Kernel, θ::NamedTuple, X::ColVecs, y::AbstractVector{<:Real}, δ::Real) = begin
    ρ_prior = build_prior(k, θ)
    posterior(ρ_prior(X, θ.ϵ^2 + δ), y)
end

loss(k::Kernel, θ::NamedTuple, X::ColVecs, y::AbstractVector{<:Real}, δ::Real) = begin
    ρ_prior = build_prior(k, θ)
    -logpdf(ρ_prior(X, θ.ϵ^2 + δ), y)    # negative log marginal likelihood
end


## Hyperparameter optimization ##

const default_optimizer = LBFGS(;
    alphaguess = Optim.LineSearches.InitialStatic(; scaled = true),
    linesearch = Optim.LineSearches.BackTracking(),
)
const default_options = (iterations = 1_000, g_tol = 1.0e-6, show_trace = false)

# Must stay reverse-mode (Zygote), NOT forward-mode (ForwardDiff): `loss` goes
# through `logpdf` → `cholesky` on the n×n covariance matrix, and LAPACK/BLAS only
# supports Float64/Float32/Complex, not `ForwardDiff.Dual`. Under `AutoForwardDiff()`,
# `cholesky` silently falls back to a generic, unvectorized, non-BLAS Julia
# implementation for *every* gradient evaluation, which is catastrophically slower
# (measured: single Propagator() calls going from seconds to 100+s and 90+ GiB
# allocated, sometimes not converging at all within 1000 LBFGS iterations).
# Zygote instead differentiates `cholesky` via a ChainRules adjoint that factorizes
# the plain Float64 matrix (LAPACK) and computes the gradient analytically, so it
# never hits the Dual-typed fallback. Confirmed by catching a hung fit mid-run with
# a live backtrace sitting inside `_chol!` reached via ForwardDiff's
# `vector_mode_gradient!` — see git history around 2026-07-03 for the incident.
const default_backend = AutoZygote()

function optimize_loss(
        loss,
        θ_init;
        optimizer = default_optimizer,
        backend = default_backend,
        iterations = default_options.iterations,
        g_tol = default_options.g_tol,
        show_trace = default_options.show_trace,
    )
    options = Optim.Options(; iterations = iterations, g_tol = g_tol, show_trace = show_trace)

    θ_flat_init, unflatten = ParameterHandling.value_flatten(θ_init)
    loss_packed = loss ∘ unflatten

    extras = DifferentiationInterface.prepare_gradient(loss_packed, backend, θ_flat_init)

    function fg!(F, G, x)
        if G !== nothing
            val, grad = DifferentiationInterface.value_and_gradient(loss_packed, extras, backend, x)
            G .= grad
            return F !== nothing ? val : nothing
        elseif F !== nothing
            return loss_packed(x)
        end
    end

    result = optimize(Optim.only_fg!(fg!), θ_flat_init, optimizer, options; inplace = false)
    return unflatten(result.minimizer), result
end


## Jitter retry helper ##

"""
    _fit_with_jitter(builder, δ_start, δ_max) -> (result, δ_used)

Call `builder(δ)` with increasing jitter until it succeeds (Cholesky doesn't
throw `PosDefException`) or the jitter exceeds `δ_max`. Non-Cholesky exceptions
are re-thrown immediately.
"""
function _fit_with_jitter(builder, δ_start::Real, δ_max::Real)
    # `oftype(δ_max, ...)` (not `float(...)`/a bare `1.0e-12` literal) so that when the
    # caller has already narrowed δ_max to the working precision (e.g. Float32), δ stays
    # in that precision throughout instead of silently promoting to Float64.
    δ = oftype(δ_max, δ_start)
    while δ ≤ δ_max
        try
            return builder(δ), δ
        catch e
            e isa LinearAlgebra.PosDefException || rethrow(e)
            # Multiply by 10 each retry; treat exact zero as unset → 1e-12.
            δ = δ > 0 ? δ * 10 : oftype(δ_max, 1.0e-12)
        end
    end
    error("Cholesky decomposition failed at all jitter levels up to δ_max=$δ_max")
end


## Training ##

const θ_default = (σ = 1, l = 1, ϵ = 1.0e-1)

"""
    fit(::Type{AbstractHomoscedasticGP}, X, y; θ_init=NamedTuple(), kernel=SEKernel(), δ=1e-12, δ_max=1e-3, kwargs...)

Train a single-output homoscedastic GP on inputs `X` and targets `y` (`n`).
Returns a [`SOHomoscedasticGP`](@ref).

`X` can be `ColVecs(M)` (column-major, P×n), `RowVecs(M)` (row-major, n×P), or a plain
`AbstractMatrix` (column-major assumed, with an ambiguity warning).

`δ` is the initial jitter added to the diagonal of the kernel matrix; if Cholesky
factorization fails, the jitter is bumped up by 10× until success or `δ > δ_max`.
"""
function fit(
        ::Type{AbstractHomoscedasticGP},
        X_raw::_GPInput,
        y::AbstractVector{<:Real};
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = SEKernel(),
        δ::Real = 1.0e-12,
        δ_max::Real = 1.0e-3,
        kwargs...,
    )
    X_mat = _to_colmajor(X_raw)
    X = ColVecs(X_mat)   # wrap once; passed to all internal GP calls — never re-wrapped
    P = size(X_mat, 1)
    # Working precision is driven by the DATA, not by the (possibly Float64) literal
    # defaults on θ_init/δ/δ_max below — every one of those gets narrowed to T here so a
    # Float32 X/y fits and predicts entirely in Float32 (no silent Float64 promotion).
    T = promote_type(eltype(X_mat), eltype(y))
    δ = T(δ)
    δ_max = T(δ_max)
    θ_init = (; θ_default..., θ_init...)
    θ_init = (
        σ = positive(T(θ_init.σ)),
        l = positive(T.(fill(θ_init.l, P))),
        ϵ = positive(T(θ_init.ϵ)),
        m = fixed(zero(T)),
    )

    # Standardize targets for stable optimization.
    # s_eff = 1 when std(y) = 0 exactly (constant targets) to avoid 0/0;
    # for any std(y) > 0, σ/ϵ ratio is preserved after de-standardization so
    # covariance condition number is unaffected by how small s_y is.
    m_y = mean(y)
    s_y = std(y)
    s_eff = iszero(s_y) ? one(T) : s_y
    ỹ = (y .- m_y) ./ s_eff

    θ_opt = first(
        _fit_with_jitter(δ, δ_max) do δ_curr
            J = θ -> loss(kernel, θ, X, ỹ, δ_curr)
            θ = first(optimize_loss(J, θ_init; kwargs...))
            (θ..., ϵ = sqrt(θ.ϵ^2 + δ_curr))    # absorb jitter into noise
        end
    )

    θ_opt = (θ_opt..., σ = θ_opt.σ * s_eff, ϵ = θ_opt.ϵ * s_eff, m = m_y)

    ρ_post = build_post(kernel, θ_opt, X, y, 0)
    lml = -loss(kernel, θ_opt, X, y, 0)

    Xt = Matrix{T}(X_mat)
    yt = Vector{T}(y)
    return SOHomoscedasticGP{T, P}(ρ_post, θ_opt, T(lml), kernel, Xt, yt)
end
