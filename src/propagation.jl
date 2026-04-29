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
    prop::Union{DataDeltaPropagator, DataValuePropagator},
    Z::AbstractMatrix{<:Real};
    vars::Union{Int, AbstractVector{Int}}=prop.vars
) = begin
    idx = prop.vars .∈ Ref(vars)
    hcat([
        normalize.(ρ[idx], ϵ[idx], Ref(z))
    for (ρ, ϵ, z) ∈ zip(eachcol(prop.model), eachcol(getindex.(prop.θ, :ϵ)), ColVecs(Z))]...)
end
normalize(
    prop::Union{PhaseDeltaPropagator, PhaseValuePropagator},
    Z::AbstractMatrix{<:Real};
) = begin
    hcat([
        normalize.(ρ, ϵ, Ref(z))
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
    prop::DataDeltaPropagator,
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
    prop::DataValuePropagator,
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
    prop::JointDataPropagator,
    Z::AbstractMatrix{<:Real},
    Y::AbstractMatrix{<:Real};
    agg::Function=mix,
    vars::Union{Int, AbstractVector{Int}}=prop.vars
)
    vars_delta = intersect(prop.delta.vars, vars)
    Δt_delta = prop.Δt .∈ Ref(prop.delta.Δt)
    𝒩_delta = normalize(prop.delta, Z[:, Δt_delta], vars=vars_delta) .+ Y[vars_delta, Δt_delta]
    vars_value = intersect(prop.value.vars, vars)
    Δt_value = prop.Δt .∈ Ref(prop.value.Δt)
    𝒩_value = normalize(prop.value, Z[:, Δt_value], vars=vars_value)

    y′ = [i ∈ vars ? begin
        idx_delta = vars_delta .∈ i
        idx_value = vars_value .∈ i
        𝒩 = [𝒩_delta[idx_delta, :][:]; 𝒩_value[idx_value, :][:]]
        rand(agg(𝒩))
    end : NaN for i ∈ 1:prop.dims_data]
end

function propagate(
    prop::PhaseDeltaPropagator,
    Z::AbstractMatrix{<:Real};
    agg::Function=mix
)
    𝒩 = normalize(prop, Z) .+ Z
    z′ = rand.(agg.([N[:] for N ∈ eachrow(𝒩)]))
end
function propagate(
    prop::PhaseValuePropagator,
    Z::AbstractMatrix{<:Real};
    agg::Function=mix
)
    𝒩 = normalize(prop, Z)
    z′ = rand.(agg.([N[:] for N ∈ eachrow(𝒩)]))
end
function propagate(
    prop::JointPhasePropagator,
    Z::AbstractMatrix{<:Real};
    agg::Function=mix
)
    Δt_delta = prop.Δt .∈ Ref(prop.delta.Δt)
    𝒩_delta = normalize(prop.delta, Z[:, Δt_delta]) .+ Z[:, Δt_delta]
    Δt_value = prop.Δt .∈ Ref(prop.value.Δt)
    𝒩_value = normalize(prop.value, Z[:, Δt_value])

    z′ = rand.(agg.([
        [N_delta; N_value]
    for (N_delta, N_value) ∈ zip(eachrow(𝒩_delta), eachrow(𝒩_value))]))
end
