#======================#
#= Heteroscedastic GP =#
#======================#

build_het_post(θ::NamedTuple, X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real}, k::Kernel, δ::Real) = begin
    ρ_prior = build_prior(θ, k)
    posterior(ρ_prior(ColVecs(X), Diagonal(θ.ϵ.^2 .+ δ)), y)
end

het_loss(θ::NamedTuple, X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real}, k::Kernel, δ::Real) = begin
    ρ_prior = build_prior(θ, k)
    -logpdf(ρ_prior(ColVecs(X), Diagonal(θ.ϵ.^2 .+ δ)), y)    # negative log marginal likelihood
end

correction_factor(v::Int) = sqrt(π) / (2^(v/2) * gamma((v + 1) / 2))

function train_het_gp(
    X::AbstractMatrix{<:Real},
    y::AbstractVector{<:Real};
    v::Int=2,
    θ_init::NamedTuple=NamedTuple(),
    kernel::Kernel=SEKernel(),
    δ::Real=1e-12,
    δ_max::Real=1e-3,
    kwargs...
)
    s_v = correction_factor(v)

    # ── Step 1: GP1 — standard homoscedastic fit on signal ────────────────────
    gp_1 = train_hom_gp(X, y, θ_init=θ_init, kernel=kernel, δ=δ, δ_max=δ_max; kwargs...)

    # ── Step 2: pseudo-targets  zᵢ ≔ |rᵢ|ᵛ ────────────────────────────────────
    μ_y = mean(gp_1, X)
    r = y - μ_y
    z = abs.(r) .^ v

    # ── Step 3: GP2 — standard homoscedastic fit on pseudo-targets ────────────
    gp_2 = train_hom_gp(X, z, θ_init=θ_init, kernel=kernel, δ=δ, δ_max=δ_max; kwargs...)

    # ── Step 4: heteroscedastic noise at training points ──────────────────────
    μ_z = mean(gp_2, X)
    ϵ = max.(0, μ_z * s_v) .^ (1/v)

    # Fit trend GP
    θ_f = (gp_1.θ..., ϵ=ϵ)
    ρ_f = try
        ρ_f = build_het_post(θ_f, X, y, kernel, 0)
    catch
        nothing
    end
    if isnothing(ρ_f)
        while δ ≤ δ_max
            try
                ρ_f = build_het_post(θ_f, X, y, kernel, δ)
                θ_f = (θ_f..., ϵ=sqrt.(θ_f.ϵ.^2 .+ δ))
                break
            catch
                δ = 10δ
            end
        end
    end
    lml_f = -het_loss(θ_f, X, y, kernel, 0)

    # Fit noise GP
    θ_g = gp_2.θ
    ρ_g = build_post(θ_g, X, z, kernel, 0)
    lml_g = -loss(θ_g, X, y, kernel, 0)

    return HeteroscedasticGP(
        HomoscedasticGP(ρ_f, θ_f, lml_f, kernel),
        HomoscedasticGP(ρ_g, θ_g, lml_g, kernel),
        v
    )
end


#==============#
#= Statistics =#
#==============#

"""
    mean(model::HeteroscedasticGP, X::AbstractVecOrMat{<:Real}, i=1:size(model, 1))

Mean of heteroscedastic GP predictor.
"""
Statistics.mean(
    model::HeteroscedasticGP{N, P, D, T},
    X::AbstractVecOrMat{<:Real},
    i::Union{Int, AbstractVector{Int}}=1:D
) where {N, P, D, T} = mean(model.trend, X, i)

"""
    var(model::HeteroscedasticGP, X::AbstractVecOrMat{<:Real})

Variance of heteroscedastic GP predictor.
"""
Statistics.var(
    model::HeteroscedasticGP{0, P, 1, 1},
    X::AbstractMatrix{<:Real},
    i::Union{Int, AbstractVector{Int}}=1
) where P = begin
    v = model.v
    s_v = correction_factor(v)
    σ² = var(model.trend.ρ(ColVecs(X)))
    ϵ² = max.(0, mean(model.noise, X) * s_v) .^ (2/v)

    abs.(σ² .+ ϵ²)
end
Statistics.var(
    model::HeteroscedasticGP{1, P, D, 1},
    X::AbstractMatrix{<:Real},
    i::Union{Int, AbstractVector{Int}}=1:D
) where {P, D} = begin
    i = iszero(ndims(i)) ? [i] : i
    v = model.v
    s_v = correction_factor(v)
    σ² = ρ -> var(ρ(ColVecs(X)))
    σ² = hcat(σ².(model.trend.ρ[i])...)'[:, :]
    ϵ² = max.(0, mean(model.noise, X, i) * s_v) .^ (2/v)

    abs.(σ² .+ ϵ²)
end
Statistics.var(
    model::HeteroscedasticGP{2, P, D, T},
    X::AbstractMatrix{<:Real},
    i::Union{Int, AbstractVector{Int}}=1:D
) where {P, D, T} = begin
    i = iszero(ndims(i)) ? [i] : i
    v = model.v
    s_v = correction_factor(v)
    σ² = (ρ, x) -> var(ρ(x[:, 1:1]))[1]
    σ² = hcat([
        σ².(model.trend.ρ[i, j], Ref(X[:, j]))
    for j ∈ 1:max(T, size(X, 2))]...)
    ϵ² = (ρ, x) -> max(0, mean(ρ(x[:, 1:1]))[1] * s_v) ^ (2/v)
    ϵ² = hcat([
        ϵ².(model.noise.ρ[i, j], Ref(X[:, j]))
    for j ∈ 1:max(T, size(X, 2))]...)

    abs.(σ² .+ ϵ²)
end
Statistics.var(
    model::HeteroscedasticGP{0, P, 1, 1},
    x::AbstractVector{<:Real},
    i::Union{Int, AbstractVector{Int}}=1
) where P = var(model, x[:, 1:1], i)[1]
Statistics.var(
    model::HeteroscedasticGP{1, P, D, 1},
    x::AbstractVector{<:Real},
    i::Union{Int, AbstractVector{Int}}=1:D
) where {P, D} = var(model, x[:, 1:1], i)[:]
Statistics.var(
    model::HeteroscedasticGP{2, P, D, T},
    x::AbstractVector{<:Real},
    i::Union{Int, AbstractVector{Int}}=1:D
) where {P, D, T} = var(model, repeat(x, 1, T), i)

"""
    std(model::HeteroscedasticGP, X::AbstractVecOrMat{<:Real})

Standard deviation of heteroscedastic GP predictor.
"""
Statistics.std(
    model::HeteroscedasticGP{N, P, D, T},
    X::AbstractVecOrMat{<:Real},
    i::Union{Int, AbstractVector{Int}}=1:D
) where {N, P, D, T} = sqrt.(var(model, X, i))

"""
    mean_and_var(model::HeteroscedasticGP, X::AbstractVecOrMat{<:Real})

Simultaneous mean and variance of heteroscedastic GP predictor.
"""
StatsBase.mean_and_var(
    model::HeteroscedasticGP{0, P, 1, 1},
    X::AbstractMatrix{<:Real},
    i::Union{Int, AbstractVector{Int}}=1
) where P = begin
    v = model.v
    s_v = correction_factor(v)
    μ_σ² = mean_and_var(model.trend.ρ(ColVecs(X)))
    ϵ² = max.(0, mean(model.noise, X, i) * s_v) .^ (2/v)

    μ_σ²[1], abs.(μ_σ²[end] .+ ϵ²)
end
StatsBase.mean_and_var(
    model::HeteroscedasticGP{1, P, D, 1},
    X::AbstractMatrix{<:Real},
    i::Union{Int, AbstractVector{Int}}=1:D
) where {P, D} = begin
    i = iszero(ndims(i)) ? [i] : i
    v = model.v
    s_v = correction_factor(v)
    μ_σ² = ρ -> mean_and_var(ρ(ColVecs(X)))
    μ_σ² = μ_σ².(model.trend.ρ[i])
    μ, σ² = hcat(first.(μ_σ²)...)'[:, :], hcat(last.(μ_σ²)...)'[:, :]
    ϵ² = max.(0, mean(model.noise, X, i) * s_v) .^ (2/v)

    μ, abs.(σ² .+ ϵ²)
end
StatsBase.mean_and_var(
    model::HeteroscedasticGP{2, P, D, T},
    X::AbstractMatrix{<:Real},
    i::Union{Int, AbstractVector{Int}}=1:D
) where {P, D, T} = begin
    i = iszero(ndims(i)) ? [i] : i
    v = model.v
    s_v = correction_factor(v)
    μ_σ² = (ρ, x) -> first.(mean_and_var(ρ(x[:, 1:1])))
    μ_σ² = [μ_σ².(model.trend.ρ[i, j], Ref(X[:, j])) for j ∈ 1:max(T, size(X, 2))]
    μ, σ² = hcat([first.(μ) for μ ∈ μ_σ²]...), hcat([last.(σ²) for σ² ∈ μ_σ²]...)
    ϵ² = (ρ, x) -> max(0, mean(ρ(x[:, 1:1]))[1] * s_v) ^ (2/v)
    ϵ² = hcat([
        ϵ².(model.noise.ρ[i, j], Ref(X[:, j]))
    for j ∈ 1:max(T, size(X, 2))]...)

    μ, abs.(σ² .+ ϵ²)
end
StatsBase.mean_and_var(
    model::HeteroscedasticGP{0, P, 1, 1},
    x::AbstractVector{<:Real},
    i::Union{Int, AbstractVector{Int}}=1
) where P = first.(mean_and_var(model, x[:, 1:1], i))
StatsBase.mean_and_var(
    model::HeteroscedasticGP{1, P, D, 1},
    x::AbstractVector{<:Real},
    i::Union{Int, AbstractVector{Int}}=1:D
) where {P, D} = vec.(mean_and_var(model, x[:, 1:1], i))
StatsBase.mean_and_var(
    model::HeteroscedasticGP{2, P, D, T},
    x::AbstractVector{<:Real},
    i::Union{Int, AbstractVector{Int}}=1:D
) where {P, D, T} = mean_and_var(model, repeat(x, 1, T), i)

"""
    mean_and_std(model::HeteroscedasticGP, X::AbstractVecOrMat{<:Real})

Simultaneous mean and standard deviation of heteroscedastic GP predictor.
"""
StatsBase.mean_and_std(
    model::HeteroscedasticGP{N, P, D, T},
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
    normalize(model::HeteroscedasticGP, x::AbstractVector{<:Real})

Evaluate heteroscedastic GP predictor at vector `x`.
"""
normalize(
    model::HeteroscedasticGP{N, P, D, T},
    x::AbstractVecOrMat{<:Real},
    i::Union{Int, AbstractVector{Int}}=1:D
) where {N, P, D, T} = Normal.(mean_and_std(model, x, i)...)
