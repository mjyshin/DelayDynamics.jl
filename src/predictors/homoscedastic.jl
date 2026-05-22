#================#
#= Construct GP =#
#================#

build_prior(θ::NamedTuple, k::Kernel) = GP(θ.m, θ.σ^2 * with_lengthscale(k, θ.l))

build_post(θ::NamedTuple, X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real}, k::Kernel, δ::Real) = begin
    ρ_prior = build_prior(θ, k)
    posterior(ρ_prior(ColVecs(X), θ.ϵ^2 + δ), y)
end

loss(θ::NamedTuple, X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real}, k::Kernel, δ::Real) = begin
    ρ_prior = build_prior(θ, k)
    -logpdf(ρ_prior(ColVecs(X), θ.ϵ^2 + δ), y)    # negative log marginal likelihood
end


#============================#
#= Optimize hyperparameters =#
#============================#

# Optim.jl
default_optimizer = LBFGS(;
    alphaguess=Optim.LineSearches.InitialStatic(; scaled=true),
    linesearch=Optim.LineSearches.BackTracking(),
)
default_options = (iterations=1_000, g_tol=1e-6, show_trace=false)

# DifferentiationInterface.jl
default_backend = AutoZygote()
# default_backend = AutoEnzyme(; function_annotation=Enzyme.Duplicated)
# default_backend = AutoMooncake(; config=nothing)

function optimize_loss(
    loss,
    θ_init;
    optimizer=default_optimizer,
    backend=default_backend,
    iterations=default_options.iterations,
    g_tol=default_options.g_tol,
    show_trace=default_options.show_trace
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


#============#
#= Train GP =#
#============#

θ_default = (σ=1, l=1, ϵ=1e-1)

function train_post(
    θ_init::NamedTuple,
    X::AbstractMatrix{<:Real},
    ỹ::AbstractVector{<:Real},
    k::Kernel,
    δ::Real;
    kwargs...
)
    J = θ -> loss(θ, X, ỹ, k, δ)    # objective function J
    θ_opt, _ = optimize_loss(J, θ_init; kwargs...)    # minimize J
    θ_opt = (θ_opt..., ϵ=sqrt(θ_opt.ϵ^2 + δ))    # include jitter as noise

    return θ_opt
end

function train_hom_gp(
    X::AbstractMatrix{<:Real},
    y::AbstractVector{<:Real};
    θ_init::NamedTuple=NamedTuple(),
    kernel::Kernel=SEKernel(),
    δ::Real=1e-12,
    δ_max::Real=1e-3,
    kwargs...
)
    # Initial GP hyperparameters
    dims_phase = size(X, 1)
    θ_init = (; θ_default..., θ_init...)
    θ_init = (
        σ=positive(float(θ_init.σ)),
        l=positive(float.(fill(θ_init.l, dims_phase))),
        ϵ=positive(float(θ_init.ϵ)),
        m=fixed(0.0)
    )

    # Standardize data
    m = mean(y)
    s = std(y)
    scale = s > 1e-5
    ỹ = scale ? (y .- m) / s : y

    # Run training
    θ_opt = nothing
    while δ ≤ δ_max
        try
            θ_opt = train_post(θ_init, X, ỹ, kernel, δ; kwargs...)
            break
        catch
            δ = 10δ
        end
    end
    if scale    # de-standardize
        θ_opt = (θ_opt..., σ=θ_opt.σ * s, ϵ=θ_opt.ϵ * s)
    end

    θ_opt = (θ_opt..., m=m)
    ρ_post = build_post(θ_opt, X, y, kernel, 0)
    lml = -loss(θ_opt, X, y, kernel, 0)

    return HomoscedasticGP(ρ_post, θ_opt, lml, kernel)
end


#==============#
#= Statistics =#
#==============#

"""
    mean(model::HomoscedasticGP{0}, X::AbstractVecOrMat{<:Real})

Mean of scalar homoscedastic GP predictor.
"""
Statistics.mean(
    model::HomoscedasticGP{0, P, 1, 1},
    X::AbstractMatrix{<:Real},
    i::Union{Int, AbstractVector{Int}}=1
) where P = mean(model.ρ(ColVecs(X)))
"""
    mean(model::HomoscedasticGP{1}, X::AbstractVecOrMat{<:Real}, i=1:size(model, 1))

Mean of vector homoscedastic GP predictor.
"""
Statistics.mean(
    model::HomoscedasticGP{1, P, D, 1},
    X::AbstractMatrix{<:Real},
    i::Union{Int, AbstractVector{Int}}=1:D
) where {P, D} = begin
    i = iszero(ndims(i)) ? [i] : i
    μ = ρ -> mean(ρ(ColVecs(X)))
    hcat(μ.(model.ρ[i])...)'[:, :]
end
"""
    mean(model::HomoscedasticGP{2}, X::AbstractMatrix{<:Real}, i=1:size(model, 1))

Special case: Evaluate mean of each column of homoscedastic `model` at each column of `X`.
"""
Statistics.mean(
    model::HomoscedasticGP{2, P, D, T},
    X::AbstractMatrix{<:Real},
    i::Union{Int, AbstractVector{Int}}=1:D
) where {P, D, T} = begin
    i = iszero(ndims(i)) ? [i] : i
    μ = (ρ, x) -> mean(ρ(x[:, 1:1]))[1]
    hcat([
        μ.(model.ρ[i, j], Ref(X[:, j]))
    for j ∈ 1:max(T, size(X, 2))]...)
end
Statistics.mean(
    model::HomoscedasticGP{0, P, 1, 1},
    x::AbstractVector{<:Real},
    i::Union{Int, AbstractVector{Int}}=1
) where P = mean(model, x[:, 1:1], i)[1]
Statistics.mean(
    model::HomoscedasticGP{1, P, D, 1},
    x::AbstractVector{<:Real},
    i::Union{Int, AbstractVector{Int}}=1:D
) where {P, D} = mean(model, x[:, 1:1], i)[:]
Statistics.mean(
    model::HomoscedasticGP{2, P, D, T},
    x::AbstractVector{<:Real},
    i::Union{Int, AbstractVector{Int}}=1:D
) where {P, D, T} = mean(model, repeat(x, 1, T), i)

"""
    var(model::HomoscedasticGP{0}, X::AbstractVecOrMat{<:Real})

Variance of scalar homoscedastic GP predictor.
"""
Statistics.var(
    model::HomoscedasticGP{0, P, 1, 1},
    X::AbstractMatrix{<:Real},
    i::Union{Int, AbstractVector{Int}}=1
) where P = var(model.ρ(ColVecs(X))) .+ model.θ.ϵ^2
"""
    var(model::HomoscedasticGP{1}, X::AbstractVecOrMat{<:Real}, i=1:size(model, 1))

Variance of vector homoscedastic GP predictor.
"""
Statistics.var(
    model::HomoscedasticGP{1, P, D, 1},
    X::AbstractMatrix{<:Real},
    i::Union{Int, AbstractVector{Int}}=1:D
) where {P, D} = begin
    i = iszero(ndims(i)) ? [i] : i
    σ² = ρ -> var(ρ(ColVecs(X)))
    hcat(σ².(model.ρ[i])...)'[:, :] .+ getindex.(model.θ[i], :ϵ).^2
end
"""
    var(model::HomoscedasticGP{2}, X::AbstractMatrix{<:Real}, i=1:size(model, 1))

Special case: Evaluate variance of each column of homoscedastic `model` at each column of `X`.
"""
Statistics.var(
    model::HomoscedasticGP{2, P, D, T},
    X::AbstractMatrix{<:Real},
    i::Union{Int, AbstractVector{Int}}=1:D
) where {P, D, T} = begin
    i = iszero(ndims(i)) ? [i] : i
    σ² = (ρ, x) -> var(ρ(x[:, 1:1]))[1]
    hcat([
        σ².(model.ρ[i, j], Ref(X[:, j]))
    for j ∈ 1:max(T, size(X, 2))]...) .+ getindex.(model.θ[i, :], :ϵ).^2
end
Statistics.var(
    model::HomoscedasticGP{0, P, 1, 1},
    x::AbstractVector{<:Real},
    i::Union{Int, AbstractVector{Int}}=1
) where P = var(model, x[:, 1:1], i)[1]
Statistics.var(
    model::HomoscedasticGP{1, P, D, 1},
    x::AbstractVector{<:Real},
    i::Union{Int, AbstractVector{Int}}=1:D
) where {P, D} = var(model, x[:, 1:1], i)[:]
Statistics.var(
    model::HomoscedasticGP{2, P, D, T},
    x::AbstractVector{<:Real},
    i::Union{Int, AbstractVector{Int}}=1:D
) where {P, D, T} = var(model, repeat(x, 1, T), i)

"""
    std(model::HomoscedasticGP, X::AbstractVecOrMat{<:Real}, i=1:size(model, 1))

Standard deviation of homoscedastic GP predictor.
"""
Statistics.std(
    model::HomoscedasticGP{N, P, D, T},
    X::AbstractVecOrMat{<:Real},
    i::Union{Int, AbstractVector{Int}}=1:D
) where {N, P, D, T} = sqrt.(var(model, X, i))

"""
    mean_and_var(model::HomoscedasticGP{0}, X::AbstractVecOrMat{<:Real})

Simultaneous mean and variance of scalar homoscedastic GP predictor.
"""
StatsBase.mean_and_var(
    model::HomoscedasticGP{0, P, 1, 1},
    X::AbstractMatrix{<:Real},
    i::Union{Int, AbstractVector{Int}}=1
) where P = begin
    μ, σ² = mean_and_var(model.ρ(ColVecs(X)))
    σ² .+= model.θ.ϵ^2

    μ, σ²
end
"""
    mean_and_var(model::HomoscedasticGP{1}, X::AbstractVecOrMat{<:Real}, i=1:size(model, 1))

Simultaneous mean and variance of vector homoscedastic GP predictor.
"""
StatsBase.mean_and_var(
    model::HomoscedasticGP{1, P, D, 1},
    X::AbstractMatrix{<:Real},
    i::Union{Int, AbstractVector{Int}}=1:D
) where {P, D} = begin
    i = iszero(ndims(i)) ? [i] : i
    μ_σ² = ρ -> mean_and_var(ρ(ColVecs(X)))
    μ_σ² = μ_σ².(model.ρ[i])
    μ, σ² = hcat(first.(μ_σ²)...)'[:, :], hcat(last.(μ_σ²)...)'[:, :]
    σ² .+= getindex.(model.θ[i], :ϵ).^2

    μ, σ²
end
StatsBase.mean_and_var(
    model::HomoscedasticGP{2, P, D, T},
    X::AbstractMatrix{<:Real},
    i::Union{Int, AbstractVector{Int}}=1:D
) where {P, D, T} = begin
    i = iszero(ndims(i)) ? [i] : i
    μ_σ² = (ρ, x) -> first.(mean_and_var(ρ(x[:, 1:1])))
    μ_σ² = [μ_σ².(model.ρ[i, j], Ref(X[:, j])) for j ∈ 1:max(T, size(X, 2))]
    μ, σ² = hcat([first.(μ) for μ ∈ μ_σ²]...), hcat([last.(σ²) for σ² ∈ μ_σ²]...)
    σ² .+= getindex.(model.θ[i, :], :ϵ).^2

    μ, σ²
end
StatsBase.mean_and_var(
    model::HomoscedasticGP{0, P, 1, 1},
    x::AbstractVector{<:Real},
    i::Union{Int, AbstractVector{Int}}=1
) where P = first.(mean_and_var(model, x[:, 1:1]))
StatsBase.mean_and_var(
    model::HomoscedasticGP{1, P, D, 1},
    x::AbstractVector{<:Real},
    i::Union{Int, AbstractVector{Int}}=1:D
) where {P, D} = vec.(mean_and_var(model, x[:, 1:1], i))
StatsBase.mean_and_var(
    model::HomoscedasticGP{2, P, D, T},
    x::AbstractVector{<:Real},
    i::Union{Int, AbstractVector{Int}}=1:D
) where {P, D, T} = mean_and_var(model, repeat(x, 1, T), i)

"""
    mean_and_std(model::HomoscedasticGP, X::AbstractVecOrMat{<:Real})

Simultaneous mean and standard deviation of homoscedastic GP predictor.
"""
StatsBase.mean_and_std(
    model::HomoscedasticGP{N, P, D, T},
    X::AbstractVecOrMat{<:Real},
    i::Union{Int, AbstractVector{Int}}=1:D
) where {N, P, D, T} = begin
    μ_σ² = mean_and_var(model, X, i)
    μ_σ²[1], sqrt.(μ_σ²[end])
end


#================#
#= Distribution =#
#================#
"""
    normalize(model::HomoscedasticGP{0}, x::AbstractVector{<:Real})

Evaluate scalar homoscedastic GP predictor at vector `x`.
"""
normalize(
    model::HomoscedasticGP{N, P, D, T},
    x::AbstractVecOrMat{<:Real},
    i::Union{Int, AbstractVector{Int}}=1:D
) where {N, P, D, T} = Normal.(mean_and_std(model, x)...)
