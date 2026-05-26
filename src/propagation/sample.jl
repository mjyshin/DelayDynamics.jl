#========================#
#= Gaussian aggregators =#
#========================#

"""
    mean(𝒩::AbstractVector{<:Normal{<:Real}})

Moment-matched single-Gaussian aggregator: returns a `Normal` whose mean is the
average of component means and whose variance is the total (within-component
aleatoric + between-component epistemic).
"""
function Statistics.mean(𝒩::AbstractVector{<:Normal{<:Real}})
    μs = mean.(𝒩)
    μ  = mean(μs)
    σ  = sqrt(mean(var.(𝒩)) + mean((μs .- μ).^2))
    return Normal(μ, σ)
end

"""
    mixture(𝒩::AbstractVector{<:Normal{<:Real}}) -> MixtureModel

Equal-weight Gaussian-mixture aggregator. Preserves the multimodal structure
across time-lag components, in contrast to [`mean`](@ref) above.
"""
mixture(𝒩::AbstractVector{<:Normal{<:Real}}) = MixtureModel(𝒩[:])


#====================#
#= PropMode combine =#
#====================#
#
# The rollout rule lives in a single function specialized on `M::PropMode`. For
# `DeltaMode` we add the present observation back onto the predicted increment;
# for `ValueMode` we pass through unchanged. Two-line specialization replaces
# the formerly-duplicated Delta/Value Base.rand methods.

_combine(::Type{DeltaMode}, 𝒩::AbstractMatrix{<:Normal}, Y::AbstractMatrix{<:Real}) = 𝒩 .+ Y
_combine(::Type{ValueMode}, 𝒩::AbstractMatrix{<:Normal}, ::AbstractMatrix{<:Real}) = 𝒩


#====================#
#= Data propagation =#
#====================#

"""
    Base.rand(prop::DataPropagator, Z, Y, vars=prop.vars; aggregator=mixture)

Single-step propagation of data variables. `Z` is the recent phase history
(`P × K`) and `Y` is the recent data history (`I × K`, where `I` covers the
ambient data variables). For each selected output variable, the predictor gives
one `Normal` per time lag; these are aggregated across lags via `aggregator` (default:
[`mixture`](@ref) — Gaussian mixture; alternative: [`mean`](@ref) — moment-matched
single Gaussian) and one scalar sample is drawn.

Non-selected ambient variables are reported as `NaN` in the returned vector.
"""
function Base.rand(
    prop::DataPropagator{T, M, P, D, K},
    Z::AbstractMatrix{<:Real},
    Y::AbstractMatrix{<:Real},
    vars::Union{Int, AbstractVector{Int}} = prop.vars;
    aggregator::Function = mixture,
) where {T, M<:PropMode, P, D, K}
    sel = intersect(prop.vars, vars isa Int ? [vars] : vars)
    sel_idx = [findfirst(==(v), prop.vars) for v ∈ sel]

    𝒩 = Distributions.Normal(prop.model, Z, sel_idx)       # (length(sel) × K)
    𝒩 = _combine(M, 𝒩, Y[sel, :])                            # element-wise

    I = size(Y, 1)
    out = fill(T(NaN), I)
    @inbounds for (k, v) ∈ enumerate(sel)
        out[v] = rand(aggregator(view(𝒩, k, :)))
    end
    return out
end

"""
    Base.rand(prop::ExtendedDataPropagator, Z, Y, vars=prop.vars; aggregator=mixture)

Delegates to the inner `DataPropagator` — the caller passes the already-built
extended phase `Z` (size `Pe × K`) directly.
"""
Base.rand(
    prop::ExtendedDataPropagator,
    Z::AbstractMatrix{<:Real},
    Y::AbstractMatrix{<:Real},
    vars = prop.vars;
    kwargs...,
) = rand(prop.inner, Z, Y, vars; kwargs...)


"""
    Base.rand(prop::JointDataPropagator, Z, Y, vars=prop.vars; aggregator=mixture)

Combines a delta-mode and a value-mode `DataPropagator` (with possibly different
`vars`/`Δt`) into a single per-variable mixture and samples from it.
"""
function Base.rand(
    prop::JointDataPropagator,
    Z::AbstractMatrix{<:Real},
    Y::AbstractMatrix{<:Real},
    vars::Union{Int, AbstractVector{Int}} = prop.vars;
    aggregator::Function = mixture,
)
    vars_vec = vars isa Int ? [vars] : vars
    vars_delta = intersect(prop.delta.vars, vars_vec)
    Δt_delta   = prop.Δt .∈ Ref(prop.delta.Δt)
    sel_d_idx  = [findfirst(==(v), prop.delta.vars) for v ∈ vars_delta]
    𝒩_delta = Distributions.Normal(prop.delta.model, Z[:, Δt_delta], sel_d_idx) .+ Y[vars_delta, Δt_delta]

    vars_value = intersect(prop.value.vars, vars_vec)
    Δt_value   = prop.Δt .∈ Ref(prop.value.Δt)
    sel_v_idx  = [findfirst(==(v), prop.value.vars) for v ∈ vars_value]
    𝒩_value = Distributions.Normal(prop.value.model, Z[:, Δt_value], sel_v_idx)

    I  = size(Y, 1)
    T  = eltype(prop.delta.model)
    out = fill(T(NaN), I)
    @inbounds for i ∈ 1:I
        i ∈ vars_vec || continue
        d_idx = findfirst(==(i), vars_delta)
        v_idx = findfirst(==(i), vars_value)
        𝒩 = vcat(
            isnothing(d_idx) ? Normal{T}[] : vec(𝒩_delta[d_idx, :]),
            isnothing(v_idx) ? Normal{T}[] : vec(𝒩_value[v_idx, :]),
        )
        out[i] = rand(aggregator(𝒩))
    end
    return out
end


"""
    Base.rand(prop::JointExtendedDataPropagator, Z, Y, vars=prop.vars; aggregator=mixture)

Combines a delta-mode and a value-mode [`ExtendedDataPropagator`](@ref) into a
single per-variable mixture and samples from it. `Z` must already be the
extended phase (`Pe × K`), as produced by [`transform_step_extended!`](@ref).
"""
function Base.rand(
    prop::JointExtendedDataPropagator,
    Z::AbstractMatrix{<:Real},
    Y::AbstractMatrix{<:Real},
    vars::Union{Int, AbstractVector{Int}} = prop.vars;
    aggregator::Function = mixture,
)
    vars_vec   = vars isa Int ? [vars] : vars
    vars_delta = intersect(prop.delta.vars, vars_vec)
    Δt_delta   = prop.Δt .∈ Ref(prop.delta.Δt)
    sel_d_idx  = [findfirst(==(v), prop.delta.vars) for v ∈ vars_delta]
    𝒩_delta = Distributions.Normal(prop.delta.model, Z[:, Δt_delta], sel_d_idx) .+ Y[vars_delta, Δt_delta]

    vars_value = intersect(prop.value.vars, vars_vec)
    Δt_value   = prop.Δt .∈ Ref(prop.value.Δt)
    sel_v_idx  = [findfirst(==(v), prop.value.vars) for v ∈ vars_value]
    𝒩_value = Distributions.Normal(prop.value.model, Z[:, Δt_value], sel_v_idx)

    I   = size(Y, 1)
    T   = eltype(prop.delta.model)
    out = fill(T(NaN), I)
    @inbounds for i ∈ 1:I
        i ∈ vars_vec || continue
        d_idx = findfirst(==(i), vars_delta)
        v_idx = findfirst(==(i), vars_value)
        𝒩 = vcat(
            isnothing(d_idx) ? Normal{T}[] : vec(𝒩_delta[d_idx, :]),
            isnothing(v_idx) ? Normal{T}[] : vec(𝒩_value[v_idx, :]),
        )
        out[i] = rand(aggregator(𝒩))
    end
    return out
end


#=====================#
#= Phase propagation =#
#=====================#

"""
    Base.rand(prop::PhasePropagator, Z; aggregator=mixture)

Single-step propagation of the phase-space coordinates. `Z` is the recent phase
history (`P × K`). Returns a length-`P` sampled phase vector.
"""
function Base.rand(
    prop::PhasePropagator{T, M, P, K},
    Z::AbstractMatrix{<:Real};
    aggregator::Function = mixture,
) where {T, M<:PropMode, P, K}
    𝒩 = Distributions.Normal(prop.model, Z)            # (P × K)
    𝒩 = _combine(M, 𝒩, Z)                                # for DeltaMode: 𝒩 .+ Z
    out = Vector{T}(undef, P)
    @inbounds for i ∈ 1:P
        out[i] = rand(aggregator(view(𝒩, i, :)))
    end
    return out
end

"""
    Base.rand(prop::JointPhasePropagator, Z; aggregator=mixture)

Combines a delta-mode and a value-mode `PhasePropagator` per phase dimension.
"""
function Base.rand(
    prop::JointPhasePropagator{T, P, K},
    Z::AbstractMatrix{<:Real};
    aggregator::Function = mixture,
) where {T, P, K}
    Δt_delta = prop.Δt .∈ Ref(prop.delta.Δt)
    Δt_value = prop.Δt .∈ Ref(prop.value.Δt)
    𝒩_delta  = Distributions.Normal(prop.delta.model, Z[:, Δt_delta]) .+ Z[:, Δt_delta]
    𝒩_value  = Distributions.Normal(prop.value.model, Z[:, Δt_value])

    out = Vector{T}(undef, P)
    @inbounds for i ∈ 1:P
        𝒩 = vcat(vec(𝒩_delta[i, :]), vec(𝒩_value[i, :]))
        out[i] = rand(aggregator(𝒩))
    end
    return out
end
