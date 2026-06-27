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


## PropMode combine ##
#
# DeltaMode: shift the predicted Normals by the current observation Y
# ValueMode: pass the Normals through unchanged

_combine(::Type{DeltaMode}, 𝒩::AbstractMatrix{<:Normal}, Y::AbstractMatrix{<:Real}) = 𝒩 .+ Y
_combine(::Type{ValueMode}, 𝒩::AbstractMatrix{<:Normal}, ::AbstractMatrix{<:Real}) = 𝒩

_propmode(::IndepDataDeltaPropagator) = DeltaMode
_propmode(::IndepDataValuePropagator) = ValueMode
_propmode(::PCADataDeltaPropagator)   = DeltaMode
_propmode(::PCADataValuePropagator)   = ValueMode
_propmode(::IndepPhaseDeltaPropagator) = DeltaMode
_propmode(::IndepPhaseValuePropagator) = ValueMode
_propmode(::PCADeltaPhasePropagator)   = DeltaMode
_propmode(::PCAValuePhasePropagator)   = ValueMode


## Internal helpers: build D×K Normal matrix from gps ##
#
# _data_normals dispatches on eltype(prop.gps) to handle both MIMO and MISO (D=1).

function _data_normals(prop, zs::AbstractMatrix{T}, sel_idx) where {T}
    _data_normals_impl(eltype(prop.gps), prop, zs, sel_idx)
end

# MIMO GP: evaluate batch (D×1 query point per lag)
function _data_normals_impl(
        ::Type{<:MIMOGaussianProcess},
        prop, zs::AbstractMatrix{T}, sel_idx,
    ) where {T}
    K = length(prop.gps)
    out = Matrix{Normal{T}}(undef, length(sel_idx), K)
    @inbounds for k in 1:K
        fgp = prop.gps[k](view(zs, :, k))          # FiniteMIMOGP, 1 query point
        μ   = mean(fgp)                              # D×1 matrix
        σ²  = var(fgp)                               # D×1 matrix
        for (ii, d) in enumerate(sel_idx)
            out[ii, k] = Normal(μ[d, 1], sqrt(max(σ²[d, 1], zero(T))))
        end
    end
    return out
end

# MISO GP (D=1): single-point callable returns Normal directly
function _data_normals_impl(
        ::Type{<:MISOGaussianProcess},
        prop, zs::AbstractMatrix{T}, sel_idx,
    ) where {T}
    K = length(prop.gps)
    out = Matrix{Normal{T}}(undef, length(sel_idx), K)
    isempty(sel_idx) && return out
    @inbounds for k in 1:K
        out[1, k] = prop.gps[k](view(zs, :, k))    # gp(z) → Normal for MISO
    end
    return out
end

_data_normals(prop::Union{IndepExtendedDataDeltaPropagator, IndepExtendedDataValuePropagator}, zs, sel_idx) =
    _data_normals(prop.prop, zs, sel_idx)

function _phase_normals(prop, zs::AbstractMatrix{T}, sel_idx) where {T}
    _phase_normals_impl(eltype(prop.gps), prop, zs, sel_idx)
end

function _phase_normals_impl(
        ::Type{<:MIMOGaussianProcess},
        prop, zs::AbstractMatrix{T}, sel_idx,
    ) where {T}
    K = length(prop.gps)
    out = Matrix{Normal{T}}(undef, length(sel_idx), K)
    @inbounds for k in 1:K
        fgp = prop.gps[k](view(zs, :, k))
        μ   = mean(fgp)
        σ²  = var(fgp)
        for (ii, d) in enumerate(sel_idx)
            out[ii, k] = Normal(μ[d, 1], sqrt(max(σ²[d, 1], zero(T))))
        end
    end
    return out
end

function _phase_normals_impl(
        ::Type{<:MISOGaussianProcess},
        prop, zs::AbstractMatrix{T}, sel_idx,
    ) where {T}
    K = length(prop.gps)
    out = Matrix{Normal{T}}(undef, length(sel_idx), K)
    isempty(sel_idx) && return out
    @inbounds for k in 1:K
        out[1, k] = prop.gps[k](view(zs, :, k))
    end
    return out
end


## Variable selection helper ##

function _resolve_sel(prop_vars::Vector{Int}, vars::Union{Int, AbstractVector{Int}})
    vars_vec = vars isa Int ? [vars] : vars
    sel = intersect(prop_vars, vars_vec)
    sel_idx = [findfirst(==(v), prop_vars) for v in sel]
    return sel, sel_idx
end


## FiniteDataPropagator — single-mode IndepData variants ##

function Base.rand(
        rng::Random.AbstractRNG,
        fp::FiniteDataPropagator{
            T, P, D, K,
            <:Union{IndepDataDeltaPropagator{T, P, D, K}, IndepDataValuePropagator{T, P, D, K}},
        },
        y::Union{Nothing, _Input} = nothing;
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
        aggregator::Function = mixture,
    ) where {T, P, D, K}
    M = _propmode(fp.prop)
    M === DeltaMode && isnothing(y) && throw(
        ArgumentError("DeltaMode rand requires y (the current data history, dims × K)")
    )
    sel, sel_idx = _resolve_sel(fp.prop.vars, vars)
    𝒩 = _data_normals(fp.prop, fp.zs, sel_idx)
    if M === DeltaMode
        Y = _to_colmajor(y)
        𝒩 = 𝒩 .+ Y[sel, :]
    end
    out = Vector{T}(undef, length(sel))
    @inbounds for k in 1:length(sel)
        out[k] = rand(rng, aggregator(view(𝒩, k, :)))
    end
    return StateSpaceSet(reshape(out, 1, length(sel)); warn = false)
end
Base.rand(
    fp::FiniteDataPropagator{<:Any, <:Any, <:Any, <:Any, <:Union{IndepDataDeltaPropagator, IndepDataValuePropagator}},
    y = nothing; kwargs...
) = rand(Random.default_rng(), fp, y; kwargs...)

function Statistics.mean(
        fp::FiniteDataPropagator{
            T, P, D, K,
            <:IndepDataValuePropagator{T, P, D, K},
        };
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    sel, sel_idx = _resolve_sel(fp.prop.vars, vars)
    𝒩 = _data_normals(fp.prop, fp.zs, sel_idx)
    out = [mean(mean(view(𝒩, k, :))) for k in 1:length(sel)]
    return StateSpaceSet(reshape(T.(out), 1, length(sel)); warn = false)
end

function Statistics.mean(
        fp::FiniteDataPropagator{
            T, P, D, K,
            <:IndepDataDeltaPropagator{T, P, D, K},
        },
        y::_Input;
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    sel, sel_idx = _resolve_sel(fp.prop.vars, vars)
    𝒩 = _data_normals(fp.prop, fp.zs, sel_idx)
    Y = _to_colmajor(y)
    𝒩 = 𝒩 .+ Y[sel, :]
    out = [mean(mean(view(𝒩, k, :))) for k in 1:length(sel)]
    return StateSpaceSet(reshape(T.(out), 1, length(sel)); warn = false)
end

function Statistics.var(
        fp::FiniteDataPropagator{
            T, P, D, K,
            <:Union{IndepDataDeltaPropagator{T, P, D, K}, IndepDataValuePropagator{T, P, D, K}},
        };
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    sel, sel_idx = _resolve_sel(fp.prop.vars, vars)
    𝒩 = _data_normals(fp.prop, fp.zs, sel_idx)
    out = Vector{T}(undef, length(sel))
    @inbounds for k in 1:length(sel)
        row = view(𝒩, k, :)
        μs = mean.(row); μ̄ = mean(μs)
        out[k] = mean(var.(row)) + mean((μs .- μ̄) .^ 2)
    end
    return StateSpaceSet(reshape(out, 1, length(sel)); warn = false)
end

function Statistics.std(
        fp::FiniteDataPropagator{
            T, P, D, K,
            <:Union{IndepDataDeltaPropagator{T, P, D, K}, IndepDataValuePropagator{T, P, D, K}},
        };
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    return StateSpaceSet(sqrt.(Matrix(var(fp; vars))); warn = false)
end

function StatsBase.mean_and_var(
        fp::FiniteDataPropagator{
            T, P, D, K,
            <:IndepDataValuePropagator{T, P, D, K},
        };
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    sel, sel_idx = _resolve_sel(fp.prop.vars, vars)
    𝒩 = _data_normals(fp.prop, fp.zs, sel_idx)
    μv = Vector{T}(undef, length(sel))
    σ²v = Vector{T}(undef, length(sel))
    @inbounds for k in 1:length(sel)
        row = view(𝒩, k, :); μs = mean.(row); μ̄ = mean(μs)
        μv[k] = μ̄
        σ²v[k] = mean(var.(row)) + mean((μs .- μ̄) .^ 2)
    end
    return StateSpaceSet(reshape(μv, 1, length(sel)); warn = false),
           StateSpaceSet(reshape(σ²v, 1, length(sel)); warn = false)
end

function StatsBase.mean_and_var(
        fp::FiniteDataPropagator{
            T, P, D, K,
            <:IndepDataDeltaPropagator{T, P, D, K},
        },
        Y::_Input;
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    sel, sel_idx = _resolve_sel(fp.prop.vars, vars)
    𝒩 = _data_normals(fp.prop, fp.zs, sel_idx) .+ _to_colmajor(Y)[sel, :]
    μv = Vector{T}(undef, length(sel))
    σ²v = Vector{T}(undef, length(sel))
    @inbounds for k in 1:length(sel)
        row = view(𝒩, k, :); μs = mean.(row); μ̄ = mean(μs)
        μv[k] = μ̄
        σ²v[k] = mean(var.(row)) + mean((μs .- μ̄) .^ 2)
    end
    return StateSpaceSet(reshape(μv, 1, length(sel)); warn = false),
           StateSpaceSet(reshape(σ²v, 1, length(sel)); warn = false)
end

function StatsBase.mean_and_std(
        fp::FiniteDataPropagator{T, P, D, K, <:IndepDataValuePropagator{T, P, D, K}};
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    μ, σ² = mean_and_var(fp; vars)
    return μ, StateSpaceSet(sqrt.(Matrix(σ²)); warn = false)
end

function StatsBase.mean_and_std(
        fp::FiniteDataPropagator{T, P, D, K, <:IndepDataDeltaPropagator{T, P, D, K}},
        Y::_Input;
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    μ, σ² = mean_and_var(fp, Y; vars)
    return μ, StateSpaceSet(sqrt.(Matrix(σ²)); warn = false)
end


## FiniteDataPropagator — JointIndep variants ##

function Base.rand(
        rng::Random.AbstractRNG,
        fp::FiniteDataPropagator{T, P, D, K, <:JointIndepDataPropagator{T, P, D, K}},
        Y::Union{Nothing, _Input} = nothing;
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
        aggregator::Function = mixture,
    ) where {T, P, D, K}
    isnothing(Y) && throw(ArgumentError("JointIndepDataPropagator rand requires Y"))
    prop = fp.prop
    sel  = intersect(prop.vars, vars isa Int ? [vars] : vars)
    Ym   = _to_colmajor(Y)
    Δt_delta = prop.Δt .∈ Ref(prop.delta.Δt)
    Δt_value = prop.Δt .∈ Ref(prop.value.Δt)
    vars_delta = intersect(prop.delta.vars, sel)
    sel_d_idx  = [findfirst(==(v), prop.delta.vars) for v in vars_delta]
    𝒩_delta = _data_normals(prop.delta, fp.zs[:, Δt_delta], sel_d_idx) .+
              Ym[vars_delta, Δt_delta]
    vars_value = intersect(prop.value.vars, sel)
    sel_v_idx  = [findfirst(==(v), prop.value.vars) for v in vars_value]
    𝒩_value = _data_normals(prop.value, fp.zs[:, Δt_value], sel_v_idx)
    out = Vector{T}(undef, length(sel))
    @inbounds for (k, v) in enumerate(sel)
        d_idx = findfirst(==(v), vars_delta)
        v_idx = findfirst(==(v), vars_value)
        𝒩 = vcat(
            isnothing(d_idx) ? Normal{T}[] : vec(𝒩_delta[d_idx, :]),
            isnothing(v_idx) ? Normal{T}[] : vec(𝒩_value[v_idx, :]),
        )
        out[k] = rand(rng, aggregator(𝒩))
    end
    return StateSpaceSet(reshape(out, 1, length(sel)); warn = false)
end
Base.rand(
    fp::FiniteDataPropagator{<:Any, <:Any, <:Any, <:Any, <:JointIndepDataPropagator},
    Y = nothing; kwargs...
) = rand(Random.default_rng(), fp, Y; kwargs...)

function Statistics.mean(
        fp::FiniteDataPropagator{T, P, D, K, <:JointIndepDataPropagator{T, P, D, K}},
        Y::_Input;
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    prop = fp.prop
    sel  = intersect(prop.vars, vars isa Int ? [vars] : vars)
    Ym   = _to_colmajor(Y)
    Δt_delta = prop.Δt .∈ Ref(prop.delta.Δt)
    Δt_value = prop.Δt .∈ Ref(prop.value.Δt)
    vars_delta = intersect(prop.delta.vars, sel)
    sel_d_idx  = [findfirst(==(v), prop.delta.vars) for v in vars_delta]
    𝒩_delta = _data_normals(prop.delta, fp.zs[:, Δt_delta], sel_d_idx) .+
              Ym[vars_delta, Δt_delta]
    vars_value = intersect(prop.value.vars, sel)
    sel_v_idx  = [findfirst(==(v), prop.value.vars) for v in vars_value]
    𝒩_value = _data_normals(prop.value, fp.zs[:, Δt_value], sel_v_idx)
    out = Vector{T}(undef, length(sel))
    @inbounds for (k, v) in enumerate(sel)
        d_idx = findfirst(==(v), vars_delta)
        v_idx = findfirst(==(v), vars_value)
        𝒩 = vcat(
            isnothing(d_idx) ? Normal{T}[] : vec(𝒩_delta[d_idx, :]),
            isnothing(v_idx) ? Normal{T}[] : vec(𝒩_value[v_idx, :]),
        )
        out[k] = mean(mean(𝒩))
    end
    return StateSpaceSet(reshape(out, 1, length(sel)); warn = false)
end

function Statistics.var(
        fp::FiniteDataPropagator{T, P, D, K, <:JointIndepDataPropagator{T, P, D, K}};
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    prop = fp.prop
    sel  = intersect(prop.vars, vars isa Int ? [vars] : vars)
    Δt_delta = prop.Δt .∈ Ref(prop.delta.Δt)
    Δt_value = prop.Δt .∈ Ref(prop.value.Δt)
    vars_delta = intersect(prop.delta.vars, sel)
    sel_d_idx  = [findfirst(==(v), prop.delta.vars) for v in vars_delta]
    𝒩_delta = _data_normals(prop.delta, fp.zs[:, Δt_delta], sel_d_idx)
    vars_value = intersect(prop.value.vars, sel)
    sel_v_idx  = [findfirst(==(v), prop.value.vars) for v in vars_value]
    𝒩_value = _data_normals(prop.value, fp.zs[:, Δt_value], sel_v_idx)
    out = Vector{T}(undef, length(sel))
    @inbounds for (k, v) in enumerate(sel)
        d_idx = findfirst(==(v), vars_delta)
        v_idx = findfirst(==(v), vars_value)
        𝒩 = vcat(
            isnothing(d_idx) ? Normal{T}[] : vec(𝒩_delta[d_idx, :]),
            isnothing(v_idx) ? Normal{T}[] : vec(𝒩_value[v_idx, :]),
        )
        μs = mean.(𝒩); μ̄ = mean(μs)
        out[k] = mean(var.(𝒩)) + mean((μs .- μ̄) .^ 2)
    end
    return StateSpaceSet(reshape(out, 1, length(sel)); warn = false)
end

# Extended data propagators delegate to inner IndepData propagators.
function Base.rand(
        rng::Random.AbstractRNG,
        fp::FiniteDataPropagator{T, P, D, K, <:JointIndepExtendedDataPropagator{T, P, D, K}},
        Y::Union{Nothing, _Input} = nothing;
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
        aggregator::Function = mixture,
    ) where {T, P, D, K}
    isnothing(Y) && throw(ArgumentError("JointIndepExtendedDataPropagator rand requires Y"))
    prop = fp.prop
    sel  = intersect(prop.vars, vars isa Int ? [vars] : vars)
    Ym   = _to_colmajor(Y)
    Δt_delta = prop.Δt .∈ Ref(prop.delta.Δt)
    Δt_value = prop.Δt .∈ Ref(prop.value.Δt)
    vars_delta = intersect(prop.delta.vars, sel)
    sel_d_idx  = [findfirst(==(v), prop.delta.vars) for v in vars_delta]
    𝒩_delta = _data_normals(prop.delta.prop, fp.zs[:, Δt_delta], sel_d_idx) .+
              Ym[vars_delta, Δt_delta]
    vars_value = intersect(prop.value.vars, sel)
    sel_v_idx  = [findfirst(==(v), prop.value.vars) for v in vars_value]
    𝒩_value = _data_normals(prop.value.prop, fp.zs[:, Δt_value], sel_v_idx)
    out = Vector{T}(undef, length(sel))
    @inbounds for (k, v) in enumerate(sel)
        d_idx = findfirst(==(v), vars_delta)
        v_idx = findfirst(==(v), vars_value)
        𝒩 = vcat(
            isnothing(d_idx) ? Normal{T}[] : vec(𝒩_delta[d_idx, :]),
            isnothing(v_idx) ? Normal{T}[] : vec(𝒩_value[v_idx, :]),
        )
        out[k] = rand(rng, aggregator(𝒩))
    end
    return StateSpaceSet(reshape(out, 1, length(sel)); warn = false)
end
Base.rand(
    fp::FiniteDataPropagator{<:Any, <:Any, <:Any, <:Any, <:JointIndepExtendedDataPropagator},
    Y = nothing; kwargs...
) = rand(Random.default_rng(), fp, Y; kwargs...)

Base.rand(
    rng::Random.AbstractRNG,
    fp::FiniteDataPropagator{T, P, D, K, <:Union{IndepExtendedDataDeltaPropagator{T, P, D, K}, IndepExtendedDataValuePropagator{T, P, D, K}}},
    Y::Union{Nothing, _Input} = nothing;
    kwargs...
) where {T, P, D, K} = rand(rng, FiniteDataPropagator(fp.prop.prop, fp.zs), Y; kwargs...)
Base.rand(
    fp::FiniteDataPropagator{<:Any, <:Any, <:Any, <:Any, <:Union{IndepExtendedDataDeltaPropagator, IndepExtendedDataValuePropagator}},
    Y = nothing; kwargs...
) = rand(Random.default_rng(), fp, Y; kwargs...)


## FinitePhasePropagator — Indep phase variants ##

function Base.rand(
        rng::Random.AbstractRNG,
        fp::FinitePhasePropagator{T, P, K, <:Union{IndepPhaseDeltaPropagator{T, P, K}, IndepPhaseValuePropagator{T, P, K}}};
        vars::Union{Int, AbstractVector{Int}} = 1:P,
        aggregator::Function = mixture,
    ) where {T, P, K}
    M = _propmode(fp.prop)
    sel = vars isa Int ? (vars:vars) : vars
    𝒩 = _phase_normals(fp.prop, fp.zs, collect(sel))
    if M === DeltaMode
        𝒩 = 𝒩 .+ fp.zs[sel, :]
    end
    out = Vector{T}(undef, length(sel))
    @inbounds for k in 1:length(sel)
        out[k] = rand(rng, aggregator(view(𝒩, k, :)))
    end
    return StateSpaceSet(reshape(out, 1, length(sel)); warn = false)
end
Base.rand(
    fp::FinitePhasePropagator{<:Any, <:Any, <:Any, <:Union{IndepPhaseDeltaPropagator, IndepPhaseValuePropagator}};
    kwargs...
) = rand(Random.default_rng(), fp; kwargs...)

function Statistics.mean(
        fp::FinitePhasePropagator{T, P, K, <:Union{IndepPhaseDeltaPropagator{T, P, K}, IndepPhaseValuePropagator{T, P, K}}};
        vars::Union{Int, AbstractVector{Int}} = 1:P,
    ) where {T, P, K}
    M = _propmode(fp.prop)
    sel = vars isa Int ? (vars:vars) : vars
    𝒩 = _phase_normals(fp.prop, fp.zs, collect(sel))
    if M === DeltaMode
        𝒩 = 𝒩 .+ fp.zs[sel, :]
    end
    out = [mean(mean(view(𝒩, k, :))) for k in 1:length(sel)]
    return StateSpaceSet(reshape(T.(out), 1, length(sel)); warn = false)
end

function Statistics.var(
        fp::FinitePhasePropagator{T, P, K, <:Union{IndepPhaseDeltaPropagator{T, P, K}, IndepPhaseValuePropagator{T, P, K}}};
        vars::Union{Int, AbstractVector{Int}} = 1:P,
    ) where {T, P, K}
    sel = vars isa Int ? (vars:vars) : vars
    𝒩 = _phase_normals(fp.prop, fp.zs, collect(sel))
    out = Vector{T}(undef, length(sel))
    @inbounds for k in 1:length(sel)
        row = view(𝒩, k, :); μs = mean.(row); μ̄ = mean(μs)
        out[k] = mean(var.(row)) + mean((μs .- μ̄) .^ 2)
    end
    return StateSpaceSet(reshape(out, 1, length(sel)); warn = false)
end

Statistics.std(
    fp::FinitePhasePropagator{T, P, K, <:Union{IndepPhaseDeltaPropagator{T, P, K}, IndepPhaseValuePropagator{T, P, K}}};
    vars::Union{Int, AbstractVector{Int}} = 1:P,
) where {T, P, K} = StateSpaceSet(sqrt.(Matrix(var(fp; vars))); warn = false)

function StatsBase.mean_and_var(
        fp::FinitePhasePropagator{T, P, K, <:Union{IndepPhaseDeltaPropagator{T, P, K}, IndepPhaseValuePropagator{T, P, K}}};
        vars::Union{Int, AbstractVector{Int}} = 1:P,
    ) where {T, P, K}
    M = _propmode(fp.prop)
    sel = vars isa Int ? (vars:vars) : vars
    𝒩 = _phase_normals(fp.prop, fp.zs, collect(sel))
    if M === DeltaMode
        𝒩 = 𝒩 .+ fp.zs[sel, :]
    end
    μv = Vector{T}(undef, length(sel))
    σ²v = Vector{T}(undef, length(sel))
    @inbounds for k in 1:length(sel)
        row = view(𝒩, k, :); μs = mean.(row); μ̄ = mean(μs)
        μv[k] = μ̄
        σ²v[k] = mean(var.(row)) + mean((μs .- μ̄) .^ 2)
    end
    return StateSpaceSet(reshape(μv, 1, length(sel)); warn = false),
           StateSpaceSet(reshape(σ²v, 1, length(sel)); warn = false)
end

StatsBase.mean_and_std(
    fp::FinitePhasePropagator{T, P, K, <:Union{IndepPhaseDeltaPropagator{T, P, K}, IndepPhaseValuePropagator{T, P, K}}};
    vars::Union{Int, AbstractVector{Int}} = 1:P,
) where {T, P, K} = begin
    μ, σ² = mean_and_var(fp; vars)
    return μ, StateSpaceSet(sqrt.(Matrix(σ²)); warn = false)
end

function Base.rand(
        rng::Random.AbstractRNG,
        fp::FinitePhasePropagator{T, P, K, <:JointIndepPhasePropagator{T, P, K}};
        vars::Union{Int, AbstractVector{Int}} = 1:P,
        aggregator::Function = mixture,
    ) where {T, P, K}
    prop = fp.prop
    sel  = vars isa Int ? (vars:vars) : vars
    Δt_delta = prop.Δt .∈ Ref(prop.delta.Δt)
    Δt_value = prop.Δt .∈ Ref(prop.value.Δt)
    𝒩_delta = _phase_normals(prop.delta, fp.zs[:, Δt_delta], collect(sel)) .+
              fp.zs[sel, Δt_delta]
    𝒩_value = _phase_normals(prop.value, fp.zs[:, Δt_value], collect(sel))
    out = Vector{T}(undef, length(sel))
    @inbounds for k in 1:length(sel)
        𝒩 = vcat(vec(𝒩_delta[k, :]), vec(𝒩_value[k, :]))
        out[k] = rand(rng, aggregator(𝒩))
    end
    return StateSpaceSet(reshape(out, 1, length(sel)); warn = false)
end
Base.rand(
    fp::FinitePhasePropagator{<:Any, <:Any, <:Any, <:JointIndepPhasePropagator};
    kwargs...
) = rand(Random.default_rng(), fp; kwargs...)

function Statistics.mean(
        fp::FinitePhasePropagator{T, P, K, <:JointIndepPhasePropagator{T, P, K}};
        vars::Union{Int, AbstractVector{Int}} = 1:P,
    ) where {T, P, K}
    prop = fp.prop
    sel  = vars isa Int ? (vars:vars) : vars
    Δt_delta = prop.Δt .∈ Ref(prop.delta.Δt)
    Δt_value = prop.Δt .∈ Ref(prop.value.Δt)
    𝒩_delta = _phase_normals(prop.delta, fp.zs[:, Δt_delta], collect(sel)) .+
              fp.zs[sel, Δt_delta]
    𝒩_value = _phase_normals(prop.value, fp.zs[:, Δt_value], collect(sel))
    out = Vector{T}(undef, length(sel))
    @inbounds for k in 1:length(sel)
        𝒩 = vcat(vec(𝒩_delta[k, :]), vec(𝒩_value[k, :]))
        out[k] = mean(mean(𝒩))
    end
    return StateSpaceSet(reshape(T.(out), 1, length(sel)); warn = false)
end

function Statistics.var(
        fp::FinitePhasePropagator{T, P, K, <:JointIndepPhasePropagator{T, P, K}};
        vars::Union{Int, AbstractVector{Int}} = 1:P,
    ) where {T, P, K}
    prop = fp.prop
    sel  = vars isa Int ? (vars:vars) : vars
    Δt_delta = prop.Δt .∈ Ref(prop.delta.Δt)
    Δt_value = prop.Δt .∈ Ref(prop.value.Δt)
    𝒩_delta = _phase_normals(prop.delta, fp.zs[:, Δt_delta], collect(sel))
    𝒩_value = _phase_normals(prop.value, fp.zs[:, Δt_value], collect(sel))
    out = Vector{T}(undef, length(sel))
    @inbounds for k in 1:length(sel)
        𝒩 = vcat(vec(𝒩_delta[k, :]), vec(𝒩_value[k, :]))
        μs = mean.(𝒩); μ̄ = mean(μs)
        out[k] = mean(var.(𝒩)) + mean((μs .- μ̄) .^ 2)
    end
    return StateSpaceSet(reshape(out, 1, length(sel)); warn = false)
end


## FiniteDataPropagator — PCA data propagators ##
#
# For PCA variants, sampling uses the GP's own rand/mean/var since the PCA
# reconstruction is already encoded in FiniteMIMOGP statistics.

const _PCADataProp{T, P, D, K} = Union{PCADataDeltaPropagator{T, P, D, K}, PCADataValuePropagator{T, P, D, K}}

function Base.rand(
        rng::Random.AbstractRNG,
        fp::FiniteDataPropagator{T, P, D, K, <:_PCADataProp},
        y::Union{Nothing, _Input} = nothing;
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
        aggregator::Function = mixture,
    ) where {T, P, D, K}
    prop = fp.prop
    M = _propmode(prop)
    M === DeltaMode && isnothing(y) && throw(
        ArgumentError("DeltaMode rand requires y (the current data history)")
    )
    # Choose a random lag to sample from (mixture aggregator: single consistent draw).
    k = aggregator === mixture ? rand(rng, 1:K) : nothing
    fgp = isnothing(k) ? nothing : prop.gps[k](view(fp.zs, :, k))
    y_out = if isnothing(k)
        # Non-mixture: average over lags
        samples = [rand(rng, prop.gps[j](view(fp.zs, :, j))) for j in 1:K]
        vec(mean(reduce(hcat, samples); dims = 2))
    else
        vec(rand(rng, fgp))
    end
    if M === DeltaMode
        Y = _to_colmajor(y)
        y_offset = size(Y, 2) == 1 ? vec(Y[prop.vars, 1]) :
                                      vec(Y[prop.vars, isnothing(k) ? 1 : k])
        y_out .+= y_offset
    end
    sel, _ = _resolve_sel(prop.vars, vars)
    sel_idx = [findfirst(==(v), prop.vars) for v in sel]
    return StateSpaceSet(reshape(y_out[sel_idx], 1, length(sel)); warn = false)
end
Base.rand(
    fp::FiniteDataPropagator{<:Any, <:Any, <:Any, <:Any, <:Union{PCADataDeltaPropagator, PCADataValuePropagator}},
    y = nothing; kwargs...
) = rand(Random.default_rng(), fp, y; kwargs...)

function Statistics.mean(
        fp::FiniteDataPropagator{T, P, D, K, <:_PCADataProp};
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    _propmode(fp.prop) === ValueMode || throw(
        ArgumentError("mean without Y requires ValueMode; call mean(fp, y) for DeltaMode")
    )
    prop = fp.prop
    # Average GP mean over K lags.
    μ_total = zeros(D)
    for k in 1:K
        μ_total .+= vec(mean(prop.gps[k](view(fp.zs, :, k))))
    end
    y_pca = μ_total ./ K
    sel, _ = _resolve_sel(prop.vars, vars)
    sel_idx = [findfirst(==(v), prop.vars) for v in sel]
    return StateSpaceSet(reshape(T.(y_pca[sel_idx]), 1, length(sel)); warn = false)
end

function Statistics.mean(
        fp::FiniteDataPropagator{T, P, D, K, <:_PCADataProp},
        y::_Input;
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    prop = fp.prop
    μ_total = zeros(D)
    for k in 1:K
        μ_total .+= vec(mean(prop.gps[k](view(fp.zs, :, k))))
    end
    y_pca = μ_total ./ K
    if _propmode(prop) === DeltaMode
        Y = _to_colmajor(y)
        y_pca .+= vec(mean(Y[prop.vars, :]; dims = 2))
    end
    sel, _ = _resolve_sel(prop.vars, vars)
    sel_idx = [findfirst(==(v), prop.vars) for v in sel]
    return StateSpaceSet(reshape(T.(y_pca[sel_idx]), 1, length(sel)); warn = false)
end

function Statistics.var(
        fp::FiniteDataPropagator{T, P, D, K, <:_PCADataProp};
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    prop = fp.prop
    σ²_total = zeros(D)
    for k in 1:K
        fgp = prop.gps[k](view(fp.zs, :, k))
        μk = vec(mean(fgp)); σ²k = vec(var(fgp))
        σ²_total .+= σ²k .+ μk .^ 2
    end
    μ_total = zeros(D)
    for k in 1:K
        μ_total .+= vec(mean(prop.gps[k](view(fp.zs, :, k))))
    end
    μ_avg = μ_total ./ K
    σ²_avg = σ²_total ./ K .- μ_avg .^ 2
    sel, _ = _resolve_sel(prop.vars, vars)
    sel_idx = [findfirst(==(v), prop.vars) for v in sel]
    return StateSpaceSet(reshape(σ²_avg[sel_idx], 1, length(sel)); warn = false)
end

Statistics.std(
    fp::FiniteDataPropagator{T, P, D, K, <:_PCADataProp};
    vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
) where {T, P, D, K} = StateSpaceSet(sqrt.(Matrix(var(fp; vars))); warn = false)

StatsBase.mean_and_var(
    fp::FiniteDataPropagator{T, P, D, K, <:_PCADataProp};
    vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
) where {T, P, D, K} = mean(fp; vars), var(fp; vars)

StatsBase.mean_and_var(
    fp::FiniteDataPropagator{T, P, D, K, <:_PCADataProp},
    y::_Input;
    vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
) where {T, P, D, K} = mean(fp, y; vars), var(fp; vars)

StatsBase.mean_and_std(
    fp::FiniteDataPropagator{T, P, D, K, <:_PCADataProp};
    vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
) where {T, P, D, K} = begin μ, σ² = mean_and_var(fp; vars); μ, StateSpaceSet(sqrt.(Matrix(σ²)); warn = false) end

StatsBase.mean_and_std(
    fp::FiniteDataPropagator{T, P, D, K, <:_PCADataProp},
    y::_Input;
    vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
) where {T, P, D, K} = begin μ, σ² = mean_and_var(fp, y; vars); μ, StateSpaceSet(sqrt.(Matrix(σ²)); warn = false) end


## JointPCADataPropagator ##

function Base.rand(
        rng::Random.AbstractRNG,
        fp::FiniteDataPropagator{T, P, D, K, <:JointPCADataPropagator},
        y::Union{Nothing, _Input} = nothing;
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
        aggregator::Function = mixture,
    ) where {T, P, D, K}
    isnothing(y) && throw(ArgumentError("JointPCADataPropagator rand requires Y"))
    prop = fp.prop
    Y = _to_colmajor(y)
    Kv = length(prop.value.Δt); Kd = length(prop.delta.Δt)
    Δt_val = prop.Δt .∈ Ref(prop.value.Δt)
    Δt_del = prop.Δt .∈ Ref(prop.delta.Δt)
    if aggregator === mixture
        idx = rand(rng, 1:Kv + Kd)
        if idx ≤ Kv
            k = idx
            y_out = vec(rand(rng, prop.value.gps[k](view(fp.zs[:, Δt_val], :, k))))
        else
            k = idx - Kv
            y_out = vec(rand(rng, prop.delta.gps[k](view(fp.zs[:, Δt_del], :, k))))
            k_y = size(Y, 2) == 1 ? 1 : k
            y_out .+= Y[prop.vars, k_y]
        end
    else
        samples_v = [vec(rand(rng, prop.value.gps[k](view(fp.zs[:, Δt_val], :, k)))) for k in 1:Kv]
        samples_d = [vec(rand(rng, prop.delta.gps[k](view(fp.zs[:, Δt_del], :, k)))) for k in 1:Kd]
        y_v = vec(mean(reduce(hcat, samples_v); dims = 2))
        y_d = vec(mean(reduce(hcat, samples_d); dims = 2)) .+ vec(mean(Y[prop.vars, :]; dims = 2))
        y_out = (y_v .+ y_d) ./ 2
    end
    sel, _ = _resolve_sel(prop.vars, vars)
    sel_idx = [findfirst(==(v), prop.vars) for v in sel]
    return StateSpaceSet(reshape(y_out[sel_idx], 1, length(sel)); warn = false)
end
Base.rand(
    fp::FiniteDataPropagator{<:Any, <:Any, <:Any, <:Any, <:JointPCADataPropagator},
    y = nothing; kwargs...
) = rand(Random.default_rng(), fp, y; kwargs...)

function Statistics.mean(
        fp::FiniteDataPropagator{T, P, D, K, <:JointPCADataPropagator},
        y::_Input;
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    prop = fp.prop
    Y = _to_colmajor(y)
    Δt_val = prop.Δt .∈ Ref(prop.value.Δt)
    Δt_del = prop.Δt .∈ Ref(prop.delta.Δt)
    Kv = sum(Δt_val); Kd = sum(Δt_del)
    μ_v = zeros(D)
    for k in 1:Kv
        μ_v .+= vec(mean(prop.value.gps[k](view(fp.zs[:, Δt_val], :, k))))
    end
    μ_d = zeros(D)
    for k in 1:Kd
        μ_d .+= vec(mean(prop.delta.gps[k](view(fp.zs[:, Δt_del], :, k))))
    end
    y_pca = (μ_v ./ Kv .+ μ_d ./ Kd .+ vec(mean(Y[prop.vars, :]; dims = 2))) ./ 2
    sel, _ = _resolve_sel(prop.vars, vars)
    sel_idx = [findfirst(==(v), prop.vars) for v in sel]
    return StateSpaceSet(reshape(T.(y_pca[sel_idx]), 1, length(sel)); warn = false)
end

function Statistics.var(
        fp::FiniteDataPropagator{T, P, D, K, <:JointPCADataPropagator};
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    prop = fp.prop
    Δt_val = prop.Δt .∈ Ref(prop.value.Δt)
    Δt_del = prop.Δt .∈ Ref(prop.delta.Δt)
    Kv = sum(Δt_val); Kd = sum(Δt_del)
    function _lag_avg_var(gps, zs_sub, K_sub)
        σ²_tot = zeros(D); μ_tot = zeros(D)
        for k in 1:K_sub
            fgp = gps[k](view(zs_sub, :, k))
            μk = vec(mean(fgp)); σ²k = vec(var(fgp))
            σ²_tot .+= σ²k .+ μk .^ 2
            μ_tot  .+= μk
        end
        return σ²_tot ./ K_sub .- (μ_tot ./ K_sub) .^ 2
    end
    σ²_v = _lag_avg_var(prop.value.gps, fp.zs[:, Δt_val], Kv)
    σ²_d = _lag_avg_var(prop.delta.gps, fp.zs[:, Δt_del], Kd)
    σ²_out = (σ²_v .+ σ²_d) ./ 2
    sel, _ = _resolve_sel(prop.vars, vars)
    sel_idx = [findfirst(==(v), prop.vars) for v in sel]
    return StateSpaceSet(reshape(σ²_out[sel_idx], 1, length(sel)); warn = false)
end


## FinitePhasePropagator — PCA phase propagators ##

const _PCAPhaseProp{T, P, K} = Union{PCADeltaPhasePropagator{T, P, K}, PCAValuePhasePropagator{T, P, K}}

function Base.rand(
        rng::Random.AbstractRNG,
        fp::FinitePhasePropagator{T, P, K, <:_PCAPhaseProp};
        vars::Union{Int, AbstractVector{Int}} = 1:P,
        aggregator::Function = mixture,
    ) where {T, P, K}
    prop = fp.prop
    k = aggregator === mixture ? rand(rng, 1:K) : nothing
    z_next = if isnothing(k)
        samples = [vec(rand(rng, prop.gps[j](view(fp.zs, :, j)))) for j in 1:K]
        vec(mean(reduce(hcat, samples); dims = 2))
    else
        vec(rand(rng, prop.gps[k](view(fp.zs, :, k))))
    end
    if _propmode(prop) === DeltaMode
        z_t = isnothing(k) ? vec(mean(fp.zs; dims = 2)) : vec(fp.zs[:, k])
        z_next .+= z_t
    end
    sel = vars isa Int ? (vars:vars) : vars
    return StateSpaceSet(reshape(z_next[sel], 1, length(sel)); warn = false)
end
Base.rand(
    fp::FinitePhasePropagator{<:Any, <:Any, <:Any, <:Union{PCADeltaPhasePropagator, PCAValuePhasePropagator}};
    kwargs...
) = rand(Random.default_rng(), fp; kwargs...)

function Statistics.mean(
        fp::FinitePhasePropagator{T, P, K, <:_PCAPhaseProp};
        vars::Union{Int, AbstractVector{Int}} = 1:P,
    ) where {T, P, K}
    prop = fp.prop
    μ_total = zeros(P)
    for k in 1:K
        μ_total .+= vec(mean(prop.gps[k](view(fp.zs, :, k))))
    end
    z_next = μ_total ./ K
    if _propmode(prop) === DeltaMode
        z_next .+= vec(mean(fp.zs; dims = 2))
    end
    sel = vars isa Int ? (vars:vars) : vars
    return StateSpaceSet(reshape(T.(z_next[sel]), 1, length(sel)); warn = false)
end

function Statistics.var(
        fp::FinitePhasePropagator{T, P, K, <:_PCAPhaseProp};
        vars::Union{Int, AbstractVector{Int}} = 1:P,
    ) where {T, P, K}
    prop = fp.prop
    σ²_total = zeros(P); μ_total = zeros(P)
    for k in 1:K
        fgp = prop.gps[k](view(fp.zs, :, k))
        μk = vec(mean(fgp)); σ²k = vec(var(fgp))
        σ²_total .+= σ²k .+ μk .^ 2
        μ_total  .+= μk
    end
    σ²_out = σ²_total ./ K .- (μ_total ./ K) .^ 2
    sel = vars isa Int ? (vars:vars) : vars
    return StateSpaceSet(reshape(σ²_out[sel], 1, length(sel)); warn = false)
end

Statistics.std(
    fp::FinitePhasePropagator{T, P, K, <:_PCAPhaseProp};
    vars::Union{Int, AbstractVector{Int}} = 1:P,
) where {T, P, K} = StateSpaceSet(sqrt.(Matrix(var(fp; vars))); warn = false)

StatsBase.mean_and_var(
    fp::FinitePhasePropagator{T, P, K, <:_PCAPhaseProp};
    vars::Union{Int, AbstractVector{Int}} = 1:P,
) where {T, P, K} = mean(fp; vars), var(fp; vars)

StatsBase.mean_and_std(
    fp::FinitePhasePropagator{T, P, K, <:_PCAPhaseProp};
    vars::Union{Int, AbstractVector{Int}} = 1:P,
) where {T, P, K} = begin μ, σ² = mean_and_var(fp; vars); μ, StateSpaceSet(sqrt.(Matrix(σ²)); warn = false) end


## JointPCAPhasePropagator ##

function Base.rand(
        rng::Random.AbstractRNG,
        fp::FinitePhasePropagator{T, P, K, <:JointPCAPhasePropagator};
        vars::Union{Int, AbstractVector{Int}} = 1:P,
        aggregator::Function = mixture,
    ) where {T, P, K}
    prop = fp.prop
    Δt_val = prop.Δt .∈ Ref(prop.value.Δt)
    Δt_del = prop.Δt .∈ Ref(prop.delta.Δt)
    Kv = sum(Δt_val); Kd = sum(Δt_del)
    if aggregator === mixture
        idx = rand(rng, 1:Kv + Kd)
        if idx ≤ Kv
            z_next = vec(rand(rng, prop.value.gps[idx](view(fp.zs[:, Δt_val], :, idx))))
        else
            k = idx - Kv
            z_next = vec(rand(rng, prop.delta.gps[k](view(fp.zs[:, Δt_del], :, k))))
            z_next .+= vec(fp.zs[:, Δt_del][:, k])
        end
    else
        sv = [vec(rand(rng, prop.value.gps[k](view(fp.zs[:, Δt_val], :, k)))) for k in 1:Kv]
        sd = [vec(rand(rng, prop.delta.gps[k](view(fp.zs[:, Δt_del], :, k)))) for k in 1:Kd]
        z_v = vec(mean(reduce(hcat, sv); dims = 2))
        z_d = vec(mean(reduce(hcat, sd); dims = 2)) .+ vec(mean(fp.zs[:, Δt_del]; dims = 2))
        z_next = (z_v .+ z_d) ./ 2
    end
    sel = vars isa Int ? (vars:vars) : vars
    return StateSpaceSet(reshape(z_next[sel], 1, length(sel)); warn = false)
end
Base.rand(
    fp::FinitePhasePropagator{<:Any, <:Any, <:Any, <:JointPCAPhasePropagator};
    kwargs...
) = rand(Random.default_rng(), fp; kwargs...)

function Statistics.mean(
        fp::FinitePhasePropagator{T, P, K, <:JointPCAPhasePropagator};
        vars::Union{Int, AbstractVector{Int}} = 1:P,
    ) where {T, P, K}
    prop = fp.prop
    Δt_val = prop.Δt .∈ Ref(prop.value.Δt)
    Δt_del = prop.Δt .∈ Ref(prop.delta.Δt)
    Kv = sum(Δt_val); Kd = sum(Δt_del)
    μ_v = zeros(P)
    for k in 1:Kv; μ_v .+= vec(mean(prop.value.gps[k](view(fp.zs[:, Δt_val], :, k)))); end
    μ_d = zeros(P)
    for k in 1:Kd; μ_d .+= vec(mean(prop.delta.gps[k](view(fp.zs[:, Δt_del], :, k)))); end
    z_next = (μ_v ./ Kv .+ μ_d ./ Kd .+ vec(mean(fp.zs[:, Δt_del]; dims = 2))) ./ 2
    sel = vars isa Int ? (vars:vars) : vars
    return StateSpaceSet(reshape(T.(z_next[sel]), 1, length(sel)); warn = false)
end

function Statistics.var(
        fp::FinitePhasePropagator{T, P, K, <:JointPCAPhasePropagator};
        vars::Union{Int, AbstractVector{Int}} = 1:P,
    ) where {T, P, K}
    prop = fp.prop
    Δt_val = prop.Δt .∈ Ref(prop.value.Δt)
    Δt_del = prop.Δt .∈ Ref(prop.delta.Δt)
    Kv = sum(Δt_val); Kd = sum(Δt_del)
    function _phase_lag_avg_var(gps, zs_sub, K_sub)
        σ²_tot = zeros(P); μ_tot = zeros(P)
        for k in 1:K_sub
            fgp = gps[k](view(zs_sub, :, k))
            μk = vec(mean(fgp)); σ²k = vec(var(fgp))
            σ²_tot .+= σ²k .+ μk .^ 2; μ_tot .+= μk
        end
        return σ²_tot ./ K_sub .- (μ_tot ./ K_sub) .^ 2
    end
    σ²_v = _phase_lag_avg_var(prop.value.gps, fp.zs[:, Δt_val], Kv)
    σ²_d = _phase_lag_avg_var(prop.delta.gps, fp.zs[:, Δt_del], Kd)
    σ²_out = (σ²_v .+ σ²_d) ./ 2
    sel = vars isa Int ? (vars:vars) : vars
    return StateSpaceSet(reshape(σ²_out[sel], 1, length(sel)); warn = false)
end
