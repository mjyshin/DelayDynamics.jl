## Gaussian aggregators ##

"""
    mean(𝒩::AbstractVector{<:Normal{<:Real}})

Moment-matched single-Gaussian aggregator: returns a `Normal` whose mean is the
average of component means and whose variance is the total (within-component
aleatoric + between-component epistemic).
"""
function Statistics.mean(𝒩::AbstractVector{<:Normal{<:Real}})
    μs = mean.(𝒩)
    μ = mean(μs)
    σ = sqrt(mean(var.(𝒩)) + mean((μs .- μ) .^ 2))
    return Normal(μ, σ)
end

"""
    mixture(𝒩::AbstractVector{<:Normal{<:Real}}) -> MixtureModel

Equal-weight Gaussian-mixture aggregator. Preserves the multimodal structure
across time-lag components, in contrast to [`mean`](@ref) above.
"""
mixture(𝒩::AbstractVector{<:Normal{<:Real}}) = MixtureModel(𝒩[:])


## PropMode helpers ##

_propmode(::DataDeltaPropagator)          = DeltaMode
_propmode(::DataValuePropagator)          = ValueMode
_propmode(::ExtendedDataDeltaPropagator)  = DeltaMode
_propmode(::ExtendedDataValuePropagator)  = ValueMode
_propmode(::PhaseDeltaPropagator)         = DeltaMode
_propmode(::PhaseValuePropagator)         = ValueMode


## Normal matrix builder (for mean/var moment-matching) ##
#
# _gp_marginals: uniform single-point Normal extractor.
#   SO: gp(z) → Normal; wrap in [Normal] for uniform downstream handling.
#   MO: gp(z) → FiniteMOGP (P×1); marginals(…) → Vector{Normal}.
#
# _fill_normals!: places D_gp Normals into the right rows of a D×K out matrix.
# _collect_normals: builds the full D×K Normal matrix from a propagator.

_gp_marginals(gp::SOGaussianProcess, z::AbstractVector) = [gp(z)]
_gp_marginals(gp::MOGaussianProcess, z::AbstractVector) = marginals(gp(z))

function _fill_normals!(
        out::Matrix, k::Int, gp, z::AbstractVector,
        gp_vars::AbstractVector{Int}, all_vars::AbstractVector{Int},
    )
    normals = _gp_marginals(gp, z)
    @inbounds for (j, v) in enumerate(gp_vars)
        ii = searchsortedfirst(all_vars, v)
        out[ii, k] = normals[j]
    end
    return nothing
end

function _collect_normals(
        prop::Union{DataDeltaPropagator, DataValuePropagator},
        zs::AbstractMatrix{T},
    ) where {T}
    K = length(prop.Δt); D = length(prop.vars)
    out = Matrix{Normal{T}}(undef, D, K)
    @inbounds for k in 1:K
        z = view(zs, :, k)
        if !isnothing(prop.gps_indep); _fill_normals!(out, k, prop.gps_indep[k], z, prop.vars_indep, prop.vars); end
        if !isnothing(prop.gps_corr);   _fill_normals!(out, k, prop.gps_corr[k],   z, prop.vars_corr,   prop.vars); end
    end
    return out
end

function _collect_normals(
        prop::Union{PhaseDeltaPropagator, PhaseValuePropagator},
        zs::AbstractMatrix{T},
    ) where {T}
    all_vars = sort(union(prop.vars_indep, prop.vars_corr))
    K = length(prop.Δt); D = length(all_vars)
    out = Matrix{Normal{T}}(undef, D, K)
    @inbounds for k in 1:K
        z = view(zs, :, k)
        if !isnothing(prop.gps_indep); _fill_normals!(out, k, prop.gps_indep[k], z, prop.vars_indep, all_vars); end
        if !isnothing(prop.gps_corr);   _fill_normals!(out, k, prop.gps_corr[k],   z, prop.vars_corr,   all_vars); end
    end
    return out
end

_collect_normals(prop::Union{ExtendedDataDeltaPropagator, ExtendedDataValuePropagator}, zs) =
    _collect_normals(prop.prop, zs)


## Joint GP sampler (for rand with mixture aggregator) ##
#
# Sampling via marginal Normals loses cross-dimension correlation for PCA GPs.
# For rand+mixture, sample jointly from each GP using its native rand.

_gp_sample(rng, gp::SOGaussianProcess, z) = [rand(rng, gp(z))]
_gp_sample(rng, gp::MOGaussianProcess, z)  = vec(rand(rng, gp(z)))

function _sample_at_lag(rng, prop, zs::AbstractMatrix, k::Int)
    D = length(prop.vars)
    z = view(zs, :, k)
    T = eltype(zs)
    y_out = Vector{T}(undef, D)
    if !isnothing(prop.gps_indep)
        samp = _gp_sample(rng, prop.gps_indep[k], z)
        @inbounds for (j, v) in enumerate(prop.vars_indep)
            y_out[searchsortedfirst(prop.vars, v)] = samp[j]
        end
    end
    if !isnothing(prop.gps_corr)
        samp = _gp_sample(rng, prop.gps_corr[k], z)
        @inbounds for (j, v) in enumerate(prop.vars_corr)
            y_out[searchsortedfirst(prop.vars, v)] = samp[j]
        end
    end
    return y_out
end

function _phase_sample_at_lag(rng, prop, zs::AbstractMatrix, k::Int)
    all_vars = sort(union(prop.vars_indep, prop.vars_corr))
    P = length(all_vars)
    z = view(zs, :, k)
    T = eltype(zs)
    z_out = Vector{T}(undef, P)
    if !isnothing(prop.gps_indep)
        samp = _gp_sample(rng, prop.gps_indep[k], z)
        @inbounds for (j, v) in enumerate(prop.vars_indep)
            z_out[searchsortedfirst(all_vars, v)] = samp[j]
        end
    end
    if !isnothing(prop.gps_corr)
        samp = _gp_sample(rng, prop.gps_corr[k], z)
        @inbounds for (j, v) in enumerate(prop.vars_corr)
            z_out[searchsortedfirst(all_vars, v)] = samp[j]
        end
    end
    return z_out
end


## Variable selection helper ##

function _resolve_sel(prop_vars::Vector{Int}, vars::Union{Int, AbstractVector{Int}})
    vars_vec = vars isa Int ? [vars] : vars
    sel = intersect(prop_vars, vars_vec)
    sel_idx = [findfirst(==(v), prop_vars) for v in sel]
    return sel, sel_idx
end


## FiniteDataPropagator — single-mode data variants ##

const _DataProp{T, P, D, K} = Union{
    DataDeltaPropagator{T, P, D, K},
    DataValuePropagator{T, P, D, K},
    ExtendedDataDeltaPropagator{T, P, D, K},
    ExtendedDataValuePropagator{T, P, D, K},
}

function Base.rand(
        rng::Random.AbstractRNG,
        fp::FiniteDataPropagator{T, P, D, K, <:_DataProp{T, P, D, K}},
        y::Union{Nothing, _Input} = nothing;
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
        aggregator::Function = mixture,
    ) where {T, P, D, K}
    M = _propmode(fp.prop)
    M === DeltaMode && isnothing(y) && throw(
        ArgumentError("DeltaMode rand requires y (the current data history, dims × K)")
    )
    prop = fp.prop isa Union{ExtendedDataDeltaPropagator, ExtendedDataValuePropagator} ?
           fp.prop.prop : fp.prop

    y_out = if aggregator === mixture
        # Mixture: pick one lag and sample jointly from each GP to preserve correlations.
        k = rand(rng, 1:K)
        samp = _sample_at_lag(rng, prop, fp.zs, k)
        if M === DeltaMode
            Y = _to_colmajor(y)
            y_k = size(Y, 2) == 1 ? 1 : k
            samp .+= Y[prop.vars, y_k]
        end
        samp
    else
        # Non-mixture: build Normal matrix, apply aggregator per dimension, then sample.
        𝒩 = _collect_normals(fp.prop, fp.zs)
        if M === DeltaMode
            Y = _to_colmajor(y)
            𝒩 = 𝒩 .+ Y[prop.vars, :]
        end
        [rand(rng, aggregator(view(𝒩, i, :))) for i in 1:D]
    end
    sel, sel_idx = _resolve_sel(prop.vars, vars)
    out = y_out[sel_idx]
    return StateSpaceSet(reshape(T.(out), 1, length(sel)); warn = false)
end

Base.rand(
    fp::FiniteDataPropagator{<:Any, <:Any, <:Any, <:Any, <:_DataProp},
    y = nothing; kwargs...
) = rand(Random.default_rng(), fp, y; kwargs...)

function Statistics.mean(
        fp::FiniteDataPropagator{T, P, D, K, <:_DataProp{T, P, D, K}},
        y::Union{Nothing, _Input} = nothing;
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    M = _propmode(fp.prop)
    prop = fp.prop isa Union{ExtendedDataDeltaPropagator, ExtendedDataValuePropagator} ?
           fp.prop.prop : fp.prop
    if M === DeltaMode
        isnothing(y) && throw(
            ArgumentError("DeltaMode mean requires y (the current data history)")
        )
        𝒩 = _collect_normals(fp.prop, fp.zs) .+ _to_colmajor(y)[prop.vars, :]
    else
        𝒩 = _collect_normals(fp.prop, fp.zs)
    end
    sel, sel_idx = _resolve_sel(prop.vars, vars)
    out = [mean(mean(view(𝒩, ii, :))) for ii in sel_idx]
    return StateSpaceSet(reshape(T.(out), 1, length(sel)); warn = false)
end

function Statistics.var(
        fp::FiniteDataPropagator{T, P, D, K, <:_DataProp{T, P, D, K}};
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    prop = fp.prop isa Union{ExtendedDataDeltaPropagator, ExtendedDataValuePropagator} ?
           fp.prop.prop : fp.prop
    𝒩 = _collect_normals(fp.prop, fp.zs)
    sel, sel_idx = _resolve_sel(prop.vars, vars)
    out = Vector{T}(undef, length(sel))
    @inbounds for (i, ii) in enumerate(sel_idx)
        row = view(𝒩, ii, :); μs = mean.(row); μ̄ = mean(μs)
        out[i] = mean(var.(row)) + mean((μs .- μ̄) .^ 2)
    end
    return StateSpaceSet(reshape(out, 1, length(sel)); warn = false)
end

Statistics.std(
    fp::FiniteDataPropagator{T, P, D, K, <:_DataProp{T, P, D, K}};
    vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
) where {T, P, D, K} = StateSpaceSet(sqrt.(Matrix(var(fp; vars))); warn = false)

function StatsBase.mean_and_var(
        fp::FiniteDataPropagator{T, P, D, K, <:_DataProp{T, P, D, K}},
        y::Union{Nothing, _Input} = nothing;
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    M = _propmode(fp.prop)
    prop = fp.prop isa Union{ExtendedDataDeltaPropagator, ExtendedDataValuePropagator} ?
           fp.prop.prop : fp.prop
    if M === DeltaMode
        isnothing(y) && throw(ArgumentError("DeltaMode mean_and_var requires y"))
        𝒩 = _collect_normals(fp.prop, fp.zs) .+ _to_colmajor(y)[prop.vars, :]
    else
        𝒩 = _collect_normals(fp.prop, fp.zs)
    end
    sel, sel_idx = _resolve_sel(prop.vars, vars)
    μv  = Vector{T}(undef, length(sel))
    σ²v = Vector{T}(undef, length(sel))
    @inbounds for (i, ii) in enumerate(sel_idx)
        row = view(𝒩, ii, :); μs = mean.(row); μ̄ = mean(μs)
        μv[i]  = μ̄
        σ²v[i] = mean(var.(row)) + mean((μs .- μ̄) .^ 2)
    end
    return StateSpaceSet(reshape(μv, 1, length(sel)); warn = false),
           StateSpaceSet(reshape(σ²v, 1, length(sel)); warn = false)
end

StatsBase.mean_and_std(
    fp::FiniteDataPropagator{T, P, D, K, <:_DataProp{T, P, D, K}},
    y::Union{Nothing, _Input} = nothing;
    vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
) where {T, P, D, K} = begin
    μ, σ² = mean_and_var(fp, y; vars)
    return μ, StateSpaceSet(sqrt.(Matrix(σ²)); warn = false)
end


## FiniteDataPropagator — JointDataPropagator ##

function Base.rand(
        rng::Random.AbstractRNG,
        fp::FiniteDataPropagator{T, P, D, K, <:JointDataPropagator{T, P, D, K}},
        Y::Union{Nothing, _Input} = nothing;
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
        aggregator::Function = mixture,
    ) where {T, P, D, K}
    isnothing(Y) && throw(ArgumentError("JointDataPropagator rand requires Y"))
    prop = fp.prop
    sel  = intersect(prop.vars, vars isa Int ? [vars] : vars)
    Ym   = _to_colmajor(Y)
    Δt_delta = prop.Δt .∈ Ref(prop.delta.Δt)
    Δt_value = prop.Δt .∈ Ref(prop.value.Δt)
    Kd = sum(Δt_delta); Kv = sum(Δt_value)
    out = Vector{T}(undef, length(sel))

    if aggregator === mixture
        # Mixture: pick random component across delta+value lags, sample jointly.
        idx = rand(rng, 1:(Kd + Kv))
        if idx ≤ Kv
            # Value lag
            samp = _sample_at_lag(rng, prop.value, fp.zs[:, Δt_value], idx)
        else
            # Delta lag
            k = idx - Kv
            samp = _sample_at_lag(rng, prop.delta, fp.zs[:, Δt_delta], k)
            y_k = size(Ym, 2) == 1 ? 1 : k
            samp .+= Ym[prop.delta.vars, y_k]
        end
        @inbounds for (i, v) in enumerate(sel)
            ii = findfirst(==(v), prop.vars)
            out[i] = isnothing(ii) ? zero(T) : samp[ii]
        end
    else
        𝒩_delta = _collect_normals(prop.delta, fp.zs[:, Δt_delta]) .+
                  Ym[prop.delta.vars, Δt_delta]
        𝒩_value = _collect_normals(prop.value, fp.zs[:, Δt_value])
        @inbounds for (k, v) in enumerate(sel)
            d_idx = findfirst(==(v), prop.delta.vars)
            v_idx = findfirst(==(v), prop.value.vars)
            𝒩 = vcat(
                isnothing(d_idx) ? Normal{T}[] : vec(𝒩_delta[d_idx, :]),
                isnothing(v_idx) ? Normal{T}[] : vec(𝒩_value[v_idx, :]),
            )
            out[k] = rand(rng, aggregator(𝒩))
        end
    end
    return StateSpaceSet(reshape(out, 1, length(sel)); warn = false)
end

Base.rand(
    fp::FiniteDataPropagator{<:Any, <:Any, <:Any, <:Any, <:JointDataPropagator},
    Y = nothing; kwargs...
) = rand(Random.default_rng(), fp, Y; kwargs...)

function Statistics.mean(
        fp::FiniteDataPropagator{T, P, D, K, <:JointDataPropagator{T, P, D, K}},
        Y::_Input;
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    prop = fp.prop
    sel  = intersect(prop.vars, vars isa Int ? [vars] : vars)
    Ym   = _to_colmajor(Y)
    Δt_delta = prop.Δt .∈ Ref(prop.delta.Δt)
    Δt_value = prop.Δt .∈ Ref(prop.value.Δt)
    𝒩_delta = _collect_normals(prop.delta, fp.zs[:, Δt_delta]) .+
              Ym[prop.delta.vars, Δt_delta]
    𝒩_value = _collect_normals(prop.value, fp.zs[:, Δt_value])
    out = Vector{T}(undef, length(sel))
    @inbounds for (k, v) in enumerate(sel)
        d_idx = findfirst(==(v), prop.delta.vars)
        v_idx = findfirst(==(v), prop.value.vars)
        𝒩 = vcat(
            isnothing(d_idx) ? Normal{T}[] : vec(𝒩_delta[d_idx, :]),
            isnothing(v_idx) ? Normal{T}[] : vec(𝒩_value[v_idx, :]),
        )
        out[k] = mean(mean(𝒩))
    end
    return StateSpaceSet(reshape(out, 1, length(sel)); warn = false)
end

function Statistics.var(
        fp::FiniteDataPropagator{T, P, D, K, <:JointDataPropagator{T, P, D, K}};
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    prop = fp.prop
    sel  = intersect(prop.vars, vars isa Int ? [vars] : vars)
    Δt_delta = prop.Δt .∈ Ref(prop.delta.Δt)
    Δt_value = prop.Δt .∈ Ref(prop.value.Δt)
    𝒩_delta = _collect_normals(prop.delta, fp.zs[:, Δt_delta])
    𝒩_value = _collect_normals(prop.value, fp.zs[:, Δt_value])
    out = Vector{T}(undef, length(sel))
    @inbounds for (k, v) in enumerate(sel)
        d_idx = findfirst(==(v), prop.delta.vars)
        v_idx = findfirst(==(v), prop.value.vars)
        𝒩 = vcat(
            isnothing(d_idx) ? Normal{T}[] : vec(𝒩_delta[d_idx, :]),
            isnothing(v_idx) ? Normal{T}[] : vec(𝒩_value[v_idx, :]),
        )
        μs = mean.(𝒩); μ̄ = mean(μs)
        out[k] = mean(var.(𝒩)) + mean((μs .- μ̄) .^ 2)
    end
    return StateSpaceSet(reshape(out, 1, length(sel)); warn = false)
end


## FiniteDataPropagator — JointExtendedDataPropagator ##
#
# ExtendedData* wrappers delegate gps_indep/gps_corr/vars_* via getproperty to their
# inner DataDelta/ValuePropagator, so _sample_at_lag and _collect_normals work
# on the ExtendedData sub-propagators without special-casing.

function Base.rand(
        rng::Random.AbstractRNG,
        fp::FiniteDataPropagator{T, P, D, K, <:JointExtendedDataPropagator{T, P, D, K}},
        Y::Union{Nothing, _Input} = nothing;
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
        aggregator::Function = mixture,
    ) where {T, P, D, K}
    isnothing(Y) && throw(ArgumentError("JointExtendedDataPropagator rand requires Y"))
    prop = fp.prop
    sel  = intersect(prop.vars, vars isa Int ? [vars] : vars)
    Ym   = _to_colmajor(Y)
    Δt_delta = prop.Δt .∈ Ref(prop.delta.Δt)
    Δt_value = prop.Δt .∈ Ref(prop.value.Δt)
    Kd = sum(Δt_delta); Kv = sum(Δt_value)
    out = Vector{T}(undef, length(sel))

    if aggregator === mixture
        idx = rand(rng, 1:(Kd + Kv))
        if idx ≤ Kv
            samp = _sample_at_lag(rng, prop.value, fp.zs[:, Δt_value], idx)
        else
            k = idx - Kv
            samp = _sample_at_lag(rng, prop.delta, fp.zs[:, Δt_delta], k)
            y_k = size(Ym, 2) == 1 ? 1 : k
            samp .+= Ym[prop.delta.vars, y_k]
        end
        @inbounds for (i, v) in enumerate(sel)
            ii = findfirst(==(v), prop.vars)
            out[i] = isnothing(ii) ? zero(T) : samp[ii]
        end
    else
        𝒩_delta = _collect_normals(prop.delta, fp.zs[:, Δt_delta]) .+
                  Ym[prop.delta.vars, Δt_delta]
        𝒩_value = _collect_normals(prop.value, fp.zs[:, Δt_value])
        @inbounds for (k, v) in enumerate(sel)
            d_idx = findfirst(==(v), prop.delta.vars)
            v_idx = findfirst(==(v), prop.value.vars)
            𝒩 = vcat(
                isnothing(d_idx) ? Normal{T}[] : vec(𝒩_delta[d_idx, :]),
                isnothing(v_idx) ? Normal{T}[] : vec(𝒩_value[v_idx, :]),
            )
            out[k] = rand(rng, aggregator(𝒩))
        end
    end
    return StateSpaceSet(reshape(out, 1, length(sel)); warn = false)
end

Base.rand(
    fp::FiniteDataPropagator{<:Any, <:Any, <:Any, <:Any, <:JointExtendedDataPropagator},
    Y = nothing; kwargs...
) = rand(Random.default_rng(), fp, Y; kwargs...)

function Statistics.mean(
        fp::FiniteDataPropagator{T, P, D, K, <:JointExtendedDataPropagator{T, P, D, K}},
        Y::_Input;
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    prop = fp.prop
    sel  = intersect(prop.vars, vars isa Int ? [vars] : vars)
    Ym   = _to_colmajor(Y)
    Δt_delta = prop.Δt .∈ Ref(prop.delta.Δt)
    Δt_value = prop.Δt .∈ Ref(prop.value.Δt)
    𝒩_delta = _collect_normals(prop.delta, fp.zs[:, Δt_delta]) .+
              Ym[prop.delta.vars, Δt_delta]
    𝒩_value = _collect_normals(prop.value, fp.zs[:, Δt_value])
    out = Vector{T}(undef, length(sel))
    @inbounds for (k, v) in enumerate(sel)
        d_idx = findfirst(==(v), prop.delta.vars)
        v_idx = findfirst(==(v), prop.value.vars)
        𝒩 = vcat(
            isnothing(d_idx) ? Normal{T}[] : vec(𝒩_delta[d_idx, :]),
            isnothing(v_idx) ? Normal{T}[] : vec(𝒩_value[v_idx, :]),
        )
        out[k] = mean(mean(𝒩))
    end
    return StateSpaceSet(reshape(out, 1, length(sel)); warn = false)
end

function Statistics.var(
        fp::FiniteDataPropagator{T, P, D, K, <:JointExtendedDataPropagator{T, P, D, K}};
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    prop = fp.prop
    sel  = intersect(prop.vars, vars isa Int ? [vars] : vars)
    Δt_delta = prop.Δt .∈ Ref(prop.delta.Δt)
    Δt_value = prop.Δt .∈ Ref(prop.value.Δt)
    𝒩_delta = _collect_normals(prop.delta, fp.zs[:, Δt_delta])
    𝒩_value = _collect_normals(prop.value, fp.zs[:, Δt_value])
    out = Vector{T}(undef, length(sel))
    @inbounds for (k, v) in enumerate(sel)
        d_idx = findfirst(==(v), prop.delta.vars)
        v_idx = findfirst(==(v), prop.value.vars)
        𝒩 = vcat(
            isnothing(d_idx) ? Normal{T}[] : vec(𝒩_delta[d_idx, :]),
            isnothing(v_idx) ? Normal{T}[] : vec(𝒩_value[v_idx, :]),
        )
        μs = mean.(𝒩); μ̄ = mean(μs)
        out[k] = mean(var.(𝒩)) + mean((μs .- μ̄) .^ 2)
    end
    return StateSpaceSet(reshape(out, 1, length(sel)); warn = false)
end


## FinitePhasePropagator — single-mode phase variants ##

const _PhaseProp{T, P, K} = Union{PhaseDeltaPropagator{T, P, K}, PhaseValuePropagator{T, P, K}}

function Base.rand(
        rng::Random.AbstractRNG,
        fp::FinitePhasePropagator{T, P, K, <:_PhaseProp{T, P, K}};
        vars::Union{Int, AbstractVector{Int}} = 1:P,
        aggregator::Function = mixture,
    ) where {T, P, K}
    M = _propmode(fp.prop)
    all_vars = sort(union(fp.prop.vars_indep, fp.prop.vars_corr))

    z_out = if aggregator === mixture
        k = rand(rng, 1:K)
        samp = _phase_sample_at_lag(rng, fp.prop, fp.zs, k)
        if M === DeltaMode
            samp .+= fp.zs[all_vars, k]
        end
        samp
    else
        𝒩 = _collect_normals(fp.prop, fp.zs)
        if M === DeltaMode
            𝒩 = 𝒩 .+ fp.zs[all_vars, :]
        end
        [rand(rng, aggregator(view(𝒩, i, :))) for i in 1:P]
    end
    sel = vars isa Int ? (vars:vars) : vars
    sel_idx = [findfirst(==(v), all_vars) for v in sel]
    out = z_out[sel_idx]
    return StateSpaceSet(reshape(T.(out), 1, length(sel)); warn = false)
end

Base.rand(
    fp::FinitePhasePropagator{<:Any, <:Any, <:Any, <:_PhaseProp};
    kwargs...
) = rand(Random.default_rng(), fp; kwargs...)

function Statistics.mean(
        fp::FinitePhasePropagator{T, P, K, <:_PhaseProp{T, P, K}};
        vars::Union{Int, AbstractVector{Int}} = 1:P,
    ) where {T, P, K}
    M = _propmode(fp.prop)
    all_vars = sort(union(fp.prop.vars_indep, fp.prop.vars_corr))
    𝒩 = _collect_normals(fp.prop, fp.zs)
    if M === DeltaMode
        𝒩 = 𝒩 .+ fp.zs[all_vars, :]
    end
    sel = vars isa Int ? (vars:vars) : vars
    sel_idx = [findfirst(==(v), all_vars) for v in sel]
    out = [mean(mean(view(𝒩, ii, :))) for ii in sel_idx]
    return StateSpaceSet(reshape(T.(out), 1, length(sel)); warn = false)
end

function Statistics.var(
        fp::FinitePhasePropagator{T, P, K, <:_PhaseProp{T, P, K}};
        vars::Union{Int, AbstractVector{Int}} = 1:P,
    ) where {T, P, K}
    all_vars = sort(union(fp.prop.vars_indep, fp.prop.vars_corr))
    𝒩 = _collect_normals(fp.prop, fp.zs)
    sel = vars isa Int ? (vars:vars) : vars
    sel_idx = [findfirst(==(v), all_vars) for v in sel]
    out = Vector{T}(undef, length(sel))
    @inbounds for (i, ii) in enumerate(sel_idx)
        row = view(𝒩, ii, :); μs = mean.(row); μ̄ = mean(μs)
        out[i] = mean(var.(row)) + mean((μs .- μ̄) .^ 2)
    end
    return StateSpaceSet(reshape(out, 1, length(sel)); warn = false)
end

Statistics.std(
    fp::FinitePhasePropagator{T, P, K, <:_PhaseProp{T, P, K}};
    vars::Union{Int, AbstractVector{Int}} = 1:P,
) where {T, P, K} = StateSpaceSet(sqrt.(Matrix(var(fp; vars))); warn = false)

function StatsBase.mean_and_var(
        fp::FinitePhasePropagator{T, P, K, <:_PhaseProp{T, P, K}};
        vars::Union{Int, AbstractVector{Int}} = 1:P,
    ) where {T, P, K}
    M = _propmode(fp.prop)
    all_vars = sort(union(fp.prop.vars_indep, fp.prop.vars_corr))
    𝒩 = _collect_normals(fp.prop, fp.zs)
    if M === DeltaMode
        𝒩 = 𝒩 .+ fp.zs[all_vars, :]
    end
    sel = vars isa Int ? (vars:vars) : vars
    sel_idx = [findfirst(==(v), all_vars) for v in sel]
    μv  = Vector{T}(undef, length(sel))
    σ²v = Vector{T}(undef, length(sel))
    @inbounds for (i, ii) in enumerate(sel_idx)
        row = view(𝒩, ii, :); μs = mean.(row); μ̄ = mean(μs)
        μv[i]  = μ̄
        σ²v[i] = mean(var.(row)) + mean((μs .- μ̄) .^ 2)
    end
    return StateSpaceSet(reshape(μv, 1, length(sel)); warn = false),
           StateSpaceSet(reshape(σ²v, 1, length(sel)); warn = false)
end

StatsBase.mean_and_std(
    fp::FinitePhasePropagator{T, P, K, <:_PhaseProp{T, P, K}};
    vars::Union{Int, AbstractVector{Int}} = 1:P,
) where {T, P, K} = begin
    μ, σ² = mean_and_var(fp; vars)
    return μ, StateSpaceSet(sqrt.(Matrix(σ²)); warn = false)
end


## FinitePhasePropagator — JointPhasePropagator ##

function Base.rand(
        rng::Random.AbstractRNG,
        fp::FinitePhasePropagator{T, P, K, <:JointPhasePropagator{T, P, K}};
        vars::Union{Int, AbstractVector{Int}} = 1:P,
        aggregator::Function = mixture,
    ) where {T, P, K}
    prop = fp.prop
    all_vars_d = sort(union(prop.delta.vars_indep, prop.delta.vars_corr))
    all_vars_v = sort(union(prop.value.vars_indep, prop.value.vars_corr))
    Δt_delta = prop.Δt .∈ Ref(prop.delta.Δt)
    Δt_value = prop.Δt .∈ Ref(prop.value.Δt)
    Kd = sum(Δt_delta); Kv = sum(Δt_value)
    sel = vars isa Int ? (vars:vars) : vars

    z_out = if aggregator === mixture
        idx = rand(rng, 1:(Kd + Kv))
        if idx ≤ Kv
            samp = _phase_sample_at_lag(rng, prop.value, fp.zs[:, Δt_value], idx)
        else
            k = idx - Kv
            samp = _phase_sample_at_lag(rng, prop.delta, fp.zs[:, Δt_delta], k)
            samp .+= fp.zs[all_vars_d, Δt_delta][:, k]
        end
        samp
    else
        𝒩_delta = _collect_normals(prop.delta, fp.zs[:, Δt_delta]) .+
                  fp.zs[all_vars_d, Δt_delta]
        𝒩_value = _collect_normals(prop.value, fp.zs[:, Δt_value])
        out = Vector{T}(undef, P)
        @inbounds for (k, v) in enumerate(1:P)
            d_idx = findfirst(==(v), all_vars_d)
            v_idx = findfirst(==(v), all_vars_v)
            𝒩 = vcat(
                isnothing(d_idx) ? Normal{T}[] : vec(𝒩_delta[d_idx, :]),
                isnothing(v_idx) ? Normal{T}[] : vec(𝒩_value[v_idx, :]),
            )
            out[k] = rand(rng, aggregator(𝒩))
        end
        out
    end
    return StateSpaceSet(reshape(T.(z_out[sel]), 1, length(sel)); warn = false)
end

Base.rand(
    fp::FinitePhasePropagator{<:Any, <:Any, <:Any, <:JointPhasePropagator};
    kwargs...
) = rand(Random.default_rng(), fp; kwargs...)

function Statistics.mean(
        fp::FinitePhasePropagator{T, P, K, <:JointPhasePropagator{T, P, K}};
        vars::Union{Int, AbstractVector{Int}} = 1:P,
    ) where {T, P, K}
    prop = fp.prop
    all_vars_d = sort(union(prop.delta.vars_indep, prop.delta.vars_corr))
    all_vars_v = sort(union(prop.value.vars_indep, prop.value.vars_corr))
    Δt_delta = prop.Δt .∈ Ref(prop.delta.Δt)
    Δt_value = prop.Δt .∈ Ref(prop.value.Δt)
    𝒩_delta = _collect_normals(prop.delta, fp.zs[:, Δt_delta]) .+
              fp.zs[all_vars_d, Δt_delta]
    𝒩_value = _collect_normals(prop.value, fp.zs[:, Δt_value])
    sel = vars isa Int ? (vars:vars) : vars
    out = Vector{T}(undef, length(sel))
    @inbounds for (k, v) in enumerate(sel)
        d_idx = findfirst(==(v), all_vars_d)
        v_idx = findfirst(==(v), all_vars_v)
        𝒩 = vcat(
            isnothing(d_idx) ? Normal{T}[] : vec(𝒩_delta[d_idx, :]),
            isnothing(v_idx) ? Normal{T}[] : vec(𝒩_value[v_idx, :]),
        )
        out[k] = mean(mean(𝒩))
    end
    return StateSpaceSet(reshape(T.(out), 1, length(sel)); warn = false)
end

function Statistics.var(
        fp::FinitePhasePropagator{T, P, K, <:JointPhasePropagator{T, P, K}};
        vars::Union{Int, AbstractVector{Int}} = 1:P,
    ) where {T, P, K}
    prop = fp.prop
    all_vars_d = sort(union(prop.delta.vars_indep, prop.delta.vars_corr))
    all_vars_v = sort(union(prop.value.vars_indep, prop.value.vars_corr))
    Δt_delta = prop.Δt .∈ Ref(prop.delta.Δt)
    Δt_value = prop.Δt .∈ Ref(prop.value.Δt)
    𝒩_delta = _collect_normals(prop.delta, fp.zs[:, Δt_delta])
    𝒩_value = _collect_normals(prop.value, fp.zs[:, Δt_value])
    sel = vars isa Int ? (vars:vars) : vars
    out = Vector{T}(undef, length(sel))
    @inbounds for (k, v) in enumerate(sel)
        d_idx = findfirst(==(v), all_vars_d)
        v_idx = findfirst(==(v), all_vars_v)
        𝒩 = vcat(
            isnothing(d_idx) ? Normal{T}[] : vec(𝒩_delta[d_idx, :]),
            isnothing(v_idx) ? Normal{T}[] : vec(𝒩_value[v_idx, :]),
        )
        μs = mean.(𝒩); μ̄ = mean(μs)
        out[k] = mean(var.(𝒩)) + mean((μs .- μ̄) .^ 2)
    end
    return StateSpaceSet(reshape(out, 1, length(sel)); warn = false)
end


## Missing std / mean_and_var / mean_and_std for Joint variants ##

Statistics.std(
    fp::FiniteDataPropagator{T, P, D, K, <:JointDataPropagator{T, P, D, K}};
    vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
) where {T, P, D, K} = StateSpaceSet(sqrt.(Matrix(var(fp; vars))); warn = false)

function StatsBase.mean_and_var(
        fp::FiniteDataPropagator{T, P, D, K, <:JointDataPropagator{T, P, D, K}},
        Y::_Input;
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    return mean(fp, Y; vars), var(fp; vars)
end

StatsBase.mean_and_std(
    fp::FiniteDataPropagator{T, P, D, K, <:JointDataPropagator{T, P, D, K}},
    Y::_Input;
    vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
) where {T, P, D, K} = begin
    μ, σ² = mean_and_var(fp, Y; vars)
    return μ, StateSpaceSet(sqrt.(Matrix(σ²)); warn = false)
end

Statistics.std(
    fp::FiniteDataPropagator{T, P, D, K, <:JointExtendedDataPropagator{T, P, D, K}};
    vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
) where {T, P, D, K} = StateSpaceSet(sqrt.(Matrix(var(fp; vars))); warn = false)

function StatsBase.mean_and_var(
        fp::FiniteDataPropagator{T, P, D, K, <:JointExtendedDataPropagator{T, P, D, K}},
        Y::_Input;
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    return mean(fp, Y; vars), var(fp; vars)
end

StatsBase.mean_and_std(
    fp::FiniteDataPropagator{T, P, D, K, <:JointExtendedDataPropagator{T, P, D, K}},
    Y::_Input;
    vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
) where {T, P, D, K} = begin
    μ, σ² = mean_and_var(fp, Y; vars)
    return μ, StateSpaceSet(sqrt.(Matrix(σ²)); warn = false)
end

Statistics.std(
    fp::FinitePhasePropagator{T, P, K, <:JointPhasePropagator{T, P, K}};
    vars::Union{Int, AbstractVector{Int}} = 1:P,
) where {T, P, K} = StateSpaceSet(sqrt.(Matrix(var(fp; vars))); warn = false)

function StatsBase.mean_and_var(
        fp::FinitePhasePropagator{T, P, K, <:JointPhasePropagator{T, P, K}};
        vars::Union{Int, AbstractVector{Int}} = 1:P,
    ) where {T, P, K}
    return mean(fp; vars), var(fp; vars)
end

StatsBase.mean_and_std(
    fp::FinitePhasePropagator{T, P, K, <:JointPhasePropagator{T, P, K}};
    vars::Union{Int, AbstractVector{Int}} = 1:P,
) where {T, P, K} = begin
    μ, σ² = mean_and_var(fp; vars)
    return μ, StateSpaceSet(sqrt.(Matrix(σ²)); warn = false)
end
