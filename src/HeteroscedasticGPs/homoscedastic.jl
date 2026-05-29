#==============================#
#= Homoscedastic GP           =#
#==============================#

"""
    GaussianProcess{T<:AbstractFloat, P}

Common abstract supertype for all GP-style predictors in this submodule. `T` is the
floating-point precision; `P` is the dimensionality of the input space.

Concrete subtypes are callable:

```julia
gp(ColVecs(X))   # batch → AbstractGPs.FiniteGP (mean, var, rand, marginals, …)
gp(RowVecs(X))   # batch, row-major inputs
gp(x)            # single point (AbstractVector{<:Real}) → Distributions.Normal
```
"""
abstract type GaussianProcess{T<:AbstractFloat, P} end

Base.eltype(::GaussianProcess{T}) where {T} = T
indim(::GaussianProcess{T, P}) where {T, P} = P
outdim(::GaussianProcess) = 1

"""
    HomoscedasticGP{T, P}

A single-output, homoscedastic Gaussian process predictor: GP trend with constant
additive Gaussian noise of standard deviation `θ.ϵ`. Wraps an `AbstractGPs.PosteriorGP`
plus the fitted hyperparameter `NamedTuple` and the log-marginal-likelihood at the
optimum.
"""
struct HomoscedasticGP{T<:AbstractFloat, P} <: GaussianProcess{T, P}
    ρ::AbstractGPs.PosteriorGP
    θ::NamedTuple
    lml::T
    kernel::Kernel
    X::Matrix{T}              # training inputs  (P × n) — retained for serialization
    y::Vector{T}              # training targets (n)     — retained for serialization

    function HomoscedasticGP{T, P}(
        ρ::AbstractGPs.PosteriorGP,
        θ::NamedTuple,
        lml::T,
        kernel::Kernel,
        X::AbstractMatrix{T},
        y::AbstractVector{T},
    ) where {T<:AbstractFloat, P}
        length(ρ.data.x[1]) == P || throw(DimensionMismatch(
            "PosteriorGP has input dimension $(length(ρ.data.x[1])) but P=$P"
        ))
        size(X, 1) == P || throw(DimensionMismatch(
            "X has $(size(X, 1)) rows, expected P=$P"
        ))
        size(X, 2) == length(y) || throw(DimensionMismatch(
            "X has $(size(X, 2)) columns but y has $(length(y)) entries"
        ))
        new{T, P}(ρ, θ, lml, kernel, Matrix{T}(X), Vector{T}(y))
    end
end
HomoscedasticGP(ρ::AbstractGPs.PosteriorGP, θ::NamedTuple, lml::Real, kernel::Kernel,
                X::AbstractMatrix, y::AbstractVector) = begin
    T = typeof(float(lml))
    P = length(ρ.data.x[1])
    HomoscedasticGP{T, P}(ρ, θ, T(lml), kernel, Matrix{T}(X), Vector{T}(y))
end


#===============================#
#= Callable (JuliaGPs style)  =#
#===============================#

"""
    (gp::HomoscedasticGP)(vecs::AbstractVector{<:AbstractVector}) -> FiniteGP

Evaluate the predictive distribution at the query inputs `vecs` (e.g. `ColVecs(X)` or
`RowVecs(X)`). Returns an `AbstractGPs.FiniteGP` with homoscedastic noise `θ.ϵ²` so that
`mean`, `var`, `rand`, `marginals`, `logpdf`, etc. all work via AbstractGPs.
"""
(gp::HomoscedasticGP)(X::AbstractVector{<:AbstractVector}) = gp.ρ(X, gp.θ.ϵ^2)


#================================#
#= Input normalization helper   =#
#================================#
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


#==========================#
#= GP-building primitives =#
#==========================#

build_prior(k::Kernel, θ::NamedTuple) =
    GP(θ.m, θ.σ^2 * with_lengthscale(k, θ.l))

build_post(k::Kernel, θ::NamedTuple, X::AbstractVector, y::AbstractVector{<:Real}, δ::Real) = begin
    ρ_prior = build_prior(k, θ)
    posterior(ρ_prior(X, θ.ϵ^2 + δ), y)
end

loss(k::Kernel, θ::NamedTuple, X::AbstractVector, y::AbstractVector{<:Real}, δ::Real) = begin
    # Use ZeroMean GP to avoid a FillArrays/Zygote shape mismatch that arises
    # from GP(ConstMean(θ.m), k) when θ.m is a fixed zero during training.
    # Training always runs on standardized targets (θ.m ≈ 0), so ZeroMean is exact.
    # X must already be a ColVecs/RowVecs — do NOT re-wrap in ColVecs here.
    ρ_prior = GP(θ.σ^2 * with_lengthscale(k, θ.l))
    -logpdf(ρ_prior(X, θ.ϵ^2 + δ), y)    # negative log marginal likelihood
end


#============================#
#= Hyperparameter optimization =#
#============================#

const default_optimizer = LBFGS(;
    alphaguess=Optim.LineSearches.InitialStatic(; scaled=true),
    linesearch=Optim.LineSearches.BackTracking(),
)
const default_options = (iterations=1_000, g_tol=1e-6, show_trace=false)

const default_backend = AutoZygote()

function optimize_loss(
    loss,
    θ_init;
    optimizer=default_optimizer,
    backend=default_backend,
    iterations=default_options.iterations,
    g_tol=default_options.g_tol,
    show_trace=default_options.show_trace,
)
    options = Optim.Options(; iterations=iterations, g_tol=g_tol, show_trace=show_trace)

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

    result = optimize(Optim.only_fg!(fg!), θ_flat_init, optimizer, options; inplace=false)
    return unflatten(result.minimizer), result
end


#==============================#
#= Jitter retry helper        =#
#==============================#

"""
    _fit_with_jitter(builder, δ_start, δ_max) -> (result, δ_used)

Call `builder(δ)` with increasing jitter until it succeeds (Cholesky doesn't
throw `PosDefException`) or the jitter exceeds `δ_max`. Non-Cholesky exceptions
are re-thrown immediately.
"""
function _fit_with_jitter(builder, δ_start::Real, δ_max::Real)
    δ = float(δ_start)
    while δ ≤ δ_max
        try
            return builder(δ), δ
        catch e
            e isa LinearAlgebra.PosDefException || rethrow(e)
            # Advance from zero to the first nonzero jitter, then multiply by 10.
            δ = δ > 0 ? δ * 10 : 1e-12
        end
    end
    error("Cholesky decomposition failed at all jitter levels up to δ_max=$δ_max")
end


#====================#
#= Training         =#
#====================#

const θ_default = (σ=1, l=1, ϵ=1e-1)

function train_post(
    k::Kernel,
    θ_init::NamedTuple,
    X::AbstractVector,
    ỹ::AbstractVector{<:Real},
    δ::Real;
    kwargs...,
)
    J = θ -> loss(k, θ, X, ỹ, δ)
    θ_opt = first(optimize_loss(J, θ_init; kwargs...))
    θ_opt = (θ_opt..., ϵ=sqrt(θ_opt.ϵ^2 + δ))    # absorb jitter into reported noise

    return θ_opt
end

"""
    fit(::Type{HomoscedasticGP}, X, y; θ_init=NamedTuple(), kernel=SEKernel(), δ=1e-12, δ_max=1e-3, kwargs...)

Train a single-output homoscedastic GP on inputs `X` and targets `y` (`n`).
Returns a [`HomoscedasticGP`](@ref).

`X` can be `ColVecs(M)` (column-major, P×n), `RowVecs(M)` (row-major, n×P), or a plain
`AbstractMatrix` (column-major assumed, with a deprecation warning).

`δ` is the initial jitter added to the diagonal of the kernel matrix; if Cholesky
factorization fails, the jitter is bumped up by 10× until success or `δ > δ_max`.
"""
function fit(
    ::Type{HomoscedasticGP},
    X_raw::Union{AbstractMatrix{<:Real}, AbstractVector{<:AbstractVector}},
    y::AbstractVector{<:Real};
    θ_init::NamedTuple=NamedTuple(),
    kernel::Kernel=SEKernel(),
    δ::Real=1e-12,
    δ_max::Real=1e-3,
    kwargs...,
)
    Xmat = _to_colmajor(X_raw)
    X    = ColVecs(Xmat)   # wrap once; passed to all internal GP calls — never re-wrapped
    P    = size(Xmat, 1)
    θ_init = (; θ_default..., θ_init...)
    θ_init = (
        σ=positive(float(θ_init.σ)),
        l=positive(float.(fill(θ_init.l, P))),
        ϵ=positive(float(θ_init.ϵ)),
        m=fixed(0.0),
    )

    # Standardize targets for stable optimization
    m_y = mean(y)
    s_y = std(y)
    scale = s_y > 1e-5
    ỹ = scale ? (y .- m_y) ./ s_y : y

    θ_opt = first(_fit_with_jitter(δ, δ_max) do δ_curr
        train_post(kernel, θ_init, X, ỹ, δ_curr; kwargs...)
    end)

    # De-standardize: signal amplitude and noise std scale linearly with s_y
    if scale
        θ_opt = (θ_opt..., σ=θ_opt.σ * s_y, ϵ=θ_opt.ϵ * s_y)
    end
    θ_opt = (θ_opt..., m=m_y)

    ρ_post = build_post(kernel, θ_opt, X, y, 0)
    lml    = -loss(kernel, θ_opt, X, y, 0)

    T = typeof(float(lml))
    Xt = Matrix{T}(Xmat)
    yt = Vector{T}(y)
    return HomoscedasticGP{T, P}(ρ_post, θ_opt, T(lml), kernel, Xt, yt)
end
