#=========================#
#= Propagation functions =#
#=========================#

"""
    normalize(ρ_post::AbstractGPs.PosteriorGP, ϵ::Real, z::AbstractVector{<:Real}; vars)

Normalize GP evaluated at phase vector `z`.
"""
normalize(ρ_post::AbstractGPs.PosteriorGP, ϵ::Real, z::AbstractVector{<:Real}) = Normal(
    mean(ρ_post(z[:, 1:1]))[1],
    sqrt(max(var(ρ_post(z[:, 1:1]))[1], 0) + ϵ^2)
)
"""
    normalize(prop::Union{DeltaPropagator, DataPropagator}, Z::AbstractMatrix{<:Real}; vars)

Normalize GPs evaluated at 
"""
normalize(
    prop::Union{DeltaPropagator, DataPropagator},
    Z::AbstractMatrix{<:Real};
    vars::Union{Int, AbstractVector{Int}}=prop.vars
) = begin
    idx = prop.vars .∈ Ref(vars)
    hcat([
        normalize.(ρ[idx], ϵ[idx], Ref(z))
    for (ρ, ϵ, z) ∈ zip(eachcol(prop.model), eachcol(getindex.(prop.θ, :ϵ)), ColVecs(Z))]...)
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
    propagate(prop::Propagator, Z::AbstractMatrix{<:Real}, Y::AbstractMatrix{<:Real}; agg, vars, δ)

Propagate from `vars`-th element(s) of past data vectors `Y ≔ [yₗ]ₗ` to future data vector `y′` via past phase vectors `Z ≔ [zₗ]ₗ`.
"""
function propagate(
    prop::DeltaPropagator,
    Z::AbstractMatrix{<:Real},
    Y::AbstractMatrix{<:Real};
    agg::Function=mix,
    vars::Union{Int, AbstractVector{Int}}=prop.vars
)
    vars = intersect(prop.vars, vars)
    𝒩 = normalize(prop, Z, vars=vars) .+ Y[vars, :]

    y′ = [i ∈ vars ? rand(agg(𝒩[findfirst(vars .== i), :])) : NaN for i ∈ 1:prop.dims_data]
end
function propagate(
    prop::DataPropagator,
    Z::AbstractMatrix{<:Real},
    Y::AbstractMatrix{<:Real};
    agg::Function=mix,
    vars::Union{Int, AbstractVector{Int}}=prop.vars
)
    vars = intersect(prop.vars, vars)
    𝒩 = normalize(prop, Z, vars=vars)

    y′ = [i ∈ vars ? rand(agg(𝒩[findfirst(vars .== i), :])) : NaN for i ∈ 1:prop.dims_data]
end
function propagate(
    prop::JointPropagator,
    Z::AbstractMatrix{<:Real},
    Y::AbstractMatrix{<:Real};
    agg::Function=mix,
    vars::Union{Int, AbstractVector{Int}}=prop.vars
)
    vars_delta = intersect(prop.delta.vars, vars)
    Δt_delta = prop.Δt .∈ Ref(prop.delta.Δt)
    𝒩_delta = normalize(prop.delta, Z[:, Δt_delta], vars=vars_delta) .+ Y[vars_delta, Δt_delta]
    vars_data = intersect(prop.data.vars, vars)
    Δt_data = prop.Δt .∈ Ref(prop.data.Δt)
    𝒩_data = normalize(prop.data, Z[:, Δt_data], vars=vars_data)

    y′ = [i ∈ vars ? begin
        idx_delta = vars_delta .∈ i
        idx_data = vars_data .∈ i
        𝒩 = [𝒩_delta[idx_delta, :][:]; 𝒩_data[idx_data, :][:]]
        rand(agg(𝒩))
    end : NaN for i ∈ 1:prop.dims_data]
end
