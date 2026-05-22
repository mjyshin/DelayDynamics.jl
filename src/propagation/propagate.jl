#========================#
#= Gaussian aggregators =#
#========================#

"""
    mean(𝒩::AbstractVector{<:Normal{<:Real}})

Moment-matched mean Gaussian aggregator.
"""
function Statistics.mean(𝒩::AbstractVector{<:Normal{<:Real}})
    μs = mean.(𝒩)
    μ = mean(μs)
    # Total variance = w/i (aleatoric) + b/w (epistemic) variance
    σ = sqrt(mean(var.(𝒩)) + mean((μs .- μ).^2))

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
    𝒩 = normalize(prop.model, Z)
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
