#================#
#= Train filter =#
#================#

"""
    train_filter(Z::AbstractMatrix{<:Real}, Y::AbstractVecOrMat{<:Real}, Δt=1, delta=false)

Train `Filter` from `zₜ₋ₗ ∈ Z ≔ [zₜ]ₜ` to `yₜ ∈ Y ≔ [yₜ]ₜ` for lags `l ∈ Δt`, either directly (default: `delta = false`)
or via `Δyₜ₋ₗ` (`delta = true`).
"""
function train_filter(
    Z::AbstractMatrix{<:Real},
    Y::AbstractMatrix{<:Real};
    vars::Union{Int, AbstractVector{Int}}=1:size(Y, 1),
    Δt::Union{Int, AbstractVector{Int}}=1,
    delta::Bool=false,
    θ_init::NamedTuple=NamedTuple(),
    kernel::Kernel=SEKernel(),
    δ::Real=1e-12,
    progress::Bool=true,
    kwargs...
)
    m = size(Z, 1)    # phase dimensions
    M = size(Y, 1)    # data dimensions
    @assert all(1 .≤ vars .≤ M)
    vars = typeof(vars) == Int ? (vars:vars) : sort(unique(vars))
    Δt = typeof(Δt) == Int ? (Δt:Δt) : sort(unique(Δt))

    # Initialize outputs
    L = length(Δt)    # number of lags
    ρ_post = Vector{Any}(undef, L)
    θ_opt = Vector{Any}(undef, L)
    lml = Vector{Any}(undef, L)

    # Train GPs
    pm = progress ? Progress(L) : nothing
    for (i, τ) ∈ enumerate(Δt)
        X = Z[:, 1:end-τ]
        y = delta ? diff(Y[vars, :], τ, dims=2) : Y[vars, 1+τ:end]
        ρ, θ, l = train_prediction(X, y, θ_init=θ_init, kernel=kernel, δ=δ, progress=false; kwargs...)
        ρ_post[i] = ρ
        θ_opt[i] = θ
        lml[i] = l
        if progress next!(pm) end
    end
    if progress finish!(pm) end

    ρ_post = hcat([ρ for ρ ∈ ρ_post]...)
    θ_opt = hcat([θ for θ ∈ θ_opt]...)
    lml = hcat([l for l ∈ lml]...)

    return Filter(ρ_post, θ_opt, lml, kernel, m, M, vars, Δt, delta)
end
train_filter(
    Z::AbstractMatrix{<:Real}, y::AbstractVector{<:Real};
    Δt::Union{Int, AbstractVector{Int}}=1,
    delta::Bool=true,
    θ_init::NamedTuple=NamedTuple(),
    kernel::Kernel=SEKernel(),
    δ::Real=1e-12,
    progress::Bool=false,
    kwargs...
) = train_filter(Z, y', Δt=Δt, delta=delta, θ_init=θ_init, kernel=kernel, δ=δ, progress=progress; kwargs...)


#=========================#
#= Propagation functions =#
#=========================#

normalize(
    ρ_post::AbstractGPs.PosteriorGP,
    ϵ::Real,
    z::AbstractVector{<:Real};
    δ::Real=1e-12
) = Normal(
    mean(ρ_post(z[:, 1:1]))[1],
    sqrt(var(ρ_post(z[:, 1:1]))[1] + ϵ^2 + δ)
)
normalize(
    prop::Propagator,
    z::AbstractVector{<:Real};
    vars::Union{Int, AbstractVector{Int}}=prop.vars,
    δ::Real=1e-12
) = begin
    idx = prop.vars .∈ Ref(vars)
    normalize.(prop.model[idx], getindex.(prop.θ, :ϵ)[idx], Ref(z), δ=δ)
end
normalize(
    filt::Filter,
    Z::AbstractMatrix{<:Real};
    vars::Union{Int, AbstractVector{Int}}=filt.vars,
    δ::Real=1e-12
) = begin
    idx = filt.vars .∈ Ref(vars)
    hcat([
        normalize.(ρ[idx], ϵ[idx], Ref(z), δ=δ)
    for (ρ, ϵ, z) ∈ zip(eachcol(filt.model), eachcol(getindex.(filt.θ, :ϵ)), ColVecs(Z))]...)
end
"""
    mean(𝒩::AbstractVector{<:Normal{<:Real}})

Moment-matched mean Gaussian aggregator.
"""
function Statistics.mean(𝒩::AbstractVector{<:Normal{<:Real}})
    μ = mean(mean.(𝒩))
    σ = sqrt(mean(var.(𝒩)) + mean((mean.(𝒩) .- μ).^2))    # w/i (aleatoric) + b/w (epistemic) variance

    return Normal(μ, σ)
end
"""
    mix(𝒩::AbstractVector{<:Normal{<:Real}}) = MixtureModel(𝒩)

Gaussian mixture aggregator.
"""
mix(𝒩::AbstractVector{<:Normal{<:Real}}) = MixtureModel(𝒩)
"""
    propagate(prop::Propagator, z::AbstractVector{<:Real}, y::AbstractVector{<:Real},
    filt::Filter, Z::AbstractMatrix{<:Real}, Y::AbstractMatrix{<:Real}; agg, vars, δ)

Propagate function for filtered sampler. Propagate from `vars`-th element(s) of present data vector `y` and matrix `Y ≔ [yₗ]ₗ`
    to future data vector `y′` via present phase vector `z` and matrix `Z ≔ [zₗ]ₗ`.
"""
function propagate(
    prop::Propagator,
    z::AbstractVector{<:Real},
    y::AbstractVector{<:Real},
    filt::Filter,
    Z::AbstractMatrix{<:Real},
    Y::AbstractMatrix{<:Real};
    agg::Function=mix,
    vars::Union{Int, AbstractVector{Int}}=prop.vars,
    δ::Real=1e-12
)
    𝒩_prop = normalize(prop, z, vars=vars, δ=δ)
    𝒩_prop = prop.delta ? 𝒩_prop .+ y[vars] : 𝒩_prop

    i_filt = intersect(vars, filt.vars)
    𝒩_filt = normalize(filt, Z, vars=i_filt, δ=δ)
    𝒩_filt = filt.delta ? 𝒩_filt .+ Y[i_filt, :] : 𝒩_filt

    y′ = fill(NaN, length(y))
    for i ∈ vars
        idx = i_filt .∈ i
        ρ = agg([𝒩_prop[i]; 𝒩_filt[idx, :]][:])
        y′[i] = rand(ρ)
    end

    return y′
end
