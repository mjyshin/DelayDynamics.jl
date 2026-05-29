#==============================#
#= Homoscedastic GP           =#
#==============================#

"""
    GaussianProcess{T<:AbstractFloat, P}

Common abstract supertype for all GP-style predictors in this submodule. `T` is the
floating-point precision; `P` is the dimensionality of the input space.

Concrete subtypes implement the JuliaGPs-style query surface:

```julia
mean(gp, x)            # scalar (x::Vector) or vector (X::Matrix)
var(gp, x)
std(gp, x)
mean_and_var(gp, x)
mean_and_std(gp, x)
Distributions.Normal(gp, x)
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


#==========================#
#= GP-building primitives =#
#==========================#

build_prior(k::Kernel, θ::NamedTuple) =
    GP(θ.m, θ.σ^2 * with_lengthscale(k, θ.l))

build_post(k::Kernel, θ::NamedTuple, X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real}, δ::Real) = begin
    ρ_prior = build_prior(k, θ)
    posterior(ρ_prior(ColVecs(X), θ.ϵ^2 + δ), y)
end

loss(k::Kernel, θ::NamedTuple, X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real}, δ::Real) = begin
    ρ_prior = build_prior(k, θ)
    -logpdf(ρ_prior(ColVecs(X), θ.ϵ^2 + δ), y)    # negative log marginal likelihood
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
    X::AbstractMatrix{<:Real},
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

Train a single-output homoscedastic GP on inputs `X` (`P × n`) and targets `y` (`n`).
Returns a [`HomoscedasticGP`](@ref).

`δ` is the initial jitter added to the diagonal of the kernel matrix; if Cholesky
factorization fails, the jitter is bumped up by 10× until success or `δ > δ_max`.
"""
function fit(
    ::Type{HomoscedasticGP},
    X::AbstractMatrix{<:Real},
    y::AbstractVector{<:Real};
    θ_init::NamedTuple=NamedTuple(),
    kernel::Kernel=SEKernel(),
    δ::Real=1e-12,
    δ_max::Real=1e-3,
    progress::Bool=false,   # accepted for uniformity with fit(Predictor, ...); not used here
    kwargs...,
)
    P = size(X, 1)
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
    Xt = Matrix{T}(X)
    yt = Vector{T}(y)
    return HomoscedasticGP{T, P}(ρ_post, θ_opt, T(lml), kernel, Xt, yt)
end
