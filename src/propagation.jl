#=========================#
#= Propagation functions =#
#=========================#

# """
#     normalize(ρ_post::AbstractGPs.PosteriorGP, ϵ::Real, z::AbstractVector{<:Real}; vars)

# Normalize GP evaluated at phase vector `z`.
# """
# normalize(ρ_post::AbstractGPs.PosteriorGP, ϵ::Real, z::AbstractVector{<:Real}) = Normal(
#     mean(ρ_post(z[:, 1:1]))[1],
#     sqrt(max(var(ρ_post(z[:, 1:1]))[1], 0) + ϵ^2)
# )
# """
#     normalize(prop::Union{DeltaPropagator, DataPropagator}, Z::AbstractMatrix{<:Real}; vars)

# Normalize GPs evaluated at 
# """
# normalize(
#     prop::Union{DataDeltaPropagator, DataValuePropagator},
#     Z::AbstractMatrix{<:Real};
#     vars::Union{Int, AbstractVector{Int}}=prop.vars
# ) = begin
#     idx = prop.vars .∈ Ref(vars)
#     hcat([
#         normalize.(ρ[idx], ϵ[idx], Ref(z))
#     for (ρ, ϵ, z) ∈ zip(eachcol(prop.model), eachcol(getindex.(prop.θ, :ϵ)), ColVecs(Z))]...)
# end
# normalize(
#     prop::Union{PhaseDeltaPropagator, PhaseValuePropagator},
#     Z::AbstractMatrix{<:Real};
# ) = begin
#     hcat([
#         normalize.(ρ, ϵ, Ref(z))
#     for (ρ, ϵ, z) ∈ zip(eachcol(prop.model), eachcol(getindex.(prop.θ, :ϵ)), ColVecs(Z))]...)
# end


#========================#
#= Gaussian aggregators =#
#========================#

"""
    mean(𝒩::AbstractVector{<:Normal{<:Real}})

Moment-matched mean Gaussian aggregator.
"""
function Statistics.mean(𝒩::AbstractVector{<:Normal{<:Real}})
    μ = mean(mean.(𝒩))
    # Total variance = w/i (aleatoric) + b/w (epistemic) variance
    σ = sqrt(mean(var.(𝒩)) + mean((mean.(𝒩) .- μ).^2))

    return Normal(μ, σ)
end
"""
    mix(𝒩::AbstractVector{<:Normal{<:Real}})

Gaussian mixture aggregator.
"""
mix(𝒩::AbstractVector{<:Normal{<:Real}}) = MixtureModel(𝒩[:])


#====================#
#= Data propagation =#
#====================#

"""
    propagate(prop::Propagator, Z::AbstractMatrix{<:Real}, Y::AbstractMatrix{<:Real}; agg, vars, δ)

Propagate from `vars`-th element(s) of past data vectors `Y ≔ [yₗ]ₗ` to future data vector `y′` via past phase vectors `Z ≔ [zₗ]ₗ`.
"""
function propagate(
    prop::DataDeltaPropagator,
    Z::AbstractMatrix{<:Real},
    Y::AbstractMatrix{<:Real},
    vars::Union{Int, AbstractVector{Int}}=prop.vars;
    agg::Function=mix,
)
    vars = intersect(prop.vars, vars)
    𝒩 = normalize(prop.model, Z, vars) .+ Y[vars, :]

    y′ = [i ∈ vars ? rand(agg(𝒩[findfirst(vars .== i), :])) : NaN for i ∈ 1:size(Y, 1)]
end
function propagate(
    prop::DataValuePropagator,
    Z::AbstractMatrix{<:Real},
    Y::AbstractMatrix{<:Real},
    vars::Union{Int, AbstractVector{Int}}=prop.vars;
    agg::Function=mix
)
    vars = intersect(prop.vars, vars)
    𝒩 = normalize(prop.model, Z, vars)

    y′ = [i ∈ vars ? rand(agg(𝒩[findfirst(vars .== i), :])) : NaN for i ∈ 1:size(Y, 1)]
end
function propagate(
    prop::JointDataPropagator,
    Z::AbstractMatrix{<:Real},
    Y::AbstractMatrix{<:Real},
    vars::Union{Int, AbstractVector{Int}}=prop.vars;
    agg::Function=mix
)
    vars_delta = intersect(prop.delta.vars, vars)
    Δt_delta = prop.Δt .∈ Ref(prop.delta.Δt)
    𝒩_delta = normalize(prop.delta.model, Z[:, Δt_delta], vars_delta) .+ Y[vars_delta, Δt_delta]
    vars_value = intersect(prop.value.vars, vars)
    Δt_value = prop.Δt .∈ Ref(prop.value.Δt)
    𝒩_value = normalize(prop.value.model, Z[:, Δt_value], vars_value)

    y′ = [i ∈ vars ? begin
        idx_delta = vars_delta .∈ i
        idx_value = vars_value .∈ i
        𝒩 = [𝒩_delta[idx_delta, :][:]; 𝒩_value[idx_value, :][:]]
        rand(agg(𝒩))
    end : NaN for i ∈ 1:size(Y, 1)]
end


#=====================#
#= Phase propagation =#
#=====================#

function propagate(
    prop::PhaseDeltaPropagator,
    Z::AbstractMatrix{<:Real};
    agg::Function=mix
)
    𝒩 = normalize(prop.model, Z) .+ Z
    z′ = rand.(agg.(eachrow(𝒩)))
end
function propagate(
    prop::PhaseValuePropagator,
    Z::AbstractMatrix{<:Real};
    agg::Function=mix
)
    𝒩 = normalize(prop, Z)
    z′ = rand.(agg.(eachrow(𝒩)))
end
function propagate(
    prop::JointPhasePropagator,
    Z::AbstractMatrix{<:Real};
    agg::Function=mix
)
    Δt_delta = prop.Δt .∈ Ref(prop.delta.Δt)
    𝒩_delta = normalize(prop.delta.model, Z[:, Δt_delta]) .+ Z[:, Δt_delta]
    Δt_value = prop.Δt .∈ Ref(prop.value.Δt)
    𝒩_value = normalize(prop.value.model, Z[:, Δt_value])

    z′ = rand.(agg.([
        [N_delta; N_value]
    for (N_delta, N_value) ∈ zip(eachrow(𝒩_delta), eachrow(𝒩_value))]))
end
