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
_propmode(::PCADataDeltaPropagator) = DeltaMode
_propmode(::PCADataValuePropagator) = ValueMode
_propmode(::IndepPhaseDeltaPropagator) = DeltaMode
_propmode(::IndepPhaseValuePropagator) = ValueMode
_propmode(::PCADeltaPhasePropagator) = DeltaMode
_propmode(::PCAValuePhasePropagator) = ValueMode


## Internal helpers: build Normal matrices ##
#
# _data_normals: used by FiniteDataPropagator rand/mean/var methods to avoid
# duplicating GP evaluation logic.

function _data_normals(
        prop::Union{IndepDataDeltaPropagator{T, P, D, K}, IndepDataValuePropagator{T, P, D, K}},
        zs::AbstractMatrix{T},
        sel_idx::AbstractVector{Int},
    ) where {T, P, D, K}
    fp = FinitePredictor(prop.predictor, zs)
    return Normal(fp; i = sel_idx)    # (length(sel_idx) × K) matrix of Normals
end

_data_normals(prop::Union{IndepExtendedDataDeltaPropagator, IndepExtendedDataValuePropagator}, zs, sel_idx) =
    _data_normals(prop.prop, zs, sel_idx)

function _phase_normals(
        prop::Union{IndepPhaseDeltaPropagator{T, P, K}, IndepPhaseValuePropagator{T, P, K}},
        zs::AbstractMatrix{T},
        sel_idx::AbstractVector{Int} = 1:P,
    ) where {T, P, K}
    fp = FinitePredictor(prop.predictor, zs)
    return Normal(fp; i = sel_idx)    # (length(sel_idx) × K) matrix of Normals
end


## Helper: resolve variable selection ##

function _resolve_sel(prop_vars::Vector{Int}, vars::Union{Int, AbstractVector{Int}})
    vars_vec = vars isa Int ? [vars] : vars
    sel = intersect(prop_vars, vars_vec)
    sel_idx = [findfirst(==(v), prop_vars) for v in sel]
    return sel, sel_idx
end


## FiniteDataPropagator — single-mode IndepData variants ##

"""
    rand([rng,] fp::FiniteDataPropagator, y=nothing; vars, aggregator) -> StateSpaceSet

Sample the next data state. `y` (`_Input`, `dims × K`) is required for
`DeltaMode` (the GP predicts increments; `y` provides the current observation to
add back). For `ValueMode` `y` is ignored (pass `nothing` or omit).

Returns a 1-point `StateSpaceSet` of dimension `length(selected vars)`.
"""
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
        ArgumentError(
            "DeltaMode rand requires y (the current data history, dims × K)"
        )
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

"""
    mean(fp::FiniteDataPropagator{…, IndepDataValuePropagator, …}; vars) -> StateSpaceSet
    mean(fp::FiniteDataPropagator{…, IndepDataDeltaPropagator, …}, y; vars) -> StateSpaceSet

Moment-matched mean across time lags. DeltaMode requires `y` (the current
observation). Returns a 1-point `StateSpaceSet` of dimension `length(vars)`.
"""
function Statistics.mean(
        fp::FiniteDataPropagator{
            T, P, D, K,
            <:IndepDataValuePropagator{T, P, D, K},
        };
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    sel, sel_idx = _resolve_sel(fp.prop.vars, vars)
    𝒩 = _data_normals(fp.prop, fp.zs, sel_idx)   # length(sel) × K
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

"""
    var(fp::FiniteDataPropagator; vars) -> StateSpaceSet

Total variance across time lags (law of total variance: E[Var] + Var[E]).
Independent of `Y` for DeltaMode since the current observation is not random.
"""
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
        μs = mean.(row)
        μ̄ = mean(μs)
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
    v = var(fp; vars)
    return StateSpaceSet(sqrt.(Matrix(v)); warn = false)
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
        row = view(𝒩, k, :)
        μs = mean.(row)
        μ̄ = mean(μs)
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
        row = view(𝒩, k, :)
        μs = mean.(row)
        μ̄ = mean(μs)
        μv[k] = μ̄
        σ²v[k] = mean(var.(row)) + mean((μs .- μ̄) .^ 2)
    end
    return StateSpaceSet(reshape(μv, 1, length(sel)); warn = false),
        StateSpaceSet(reshape(σ²v, 1, length(sel)); warn = false)
end

function StatsBase.mean_and_std(
        fp::FiniteDataPropagator{
            T, P, D, K,
            <:IndepDataValuePropagator{T, P, D, K},
        };
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    μ, σ² = mean_and_var(fp; vars)
    return μ, StateSpaceSet(sqrt.(Matrix(σ²)); warn = false)
end

function StatsBase.mean_and_std(
        fp::FiniteDataPropagator{
            T, P, D, K,
            <:IndepDataDeltaPropagator{T, P, D, K},
        },
        Y::_Input;
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    μ, σ² = mean_and_var(fp, Y; vars)
    return μ, StateSpaceSet(sqrt.(Matrix(σ²)); warn = false)
end


## FiniteDataPropagator — Joint and JointExtended variants ##

function Base.rand(
        rng::Random.AbstractRNG,
        fp::FiniteDataPropagator{T, P, D, K, <:JointIndepDataPropagator{T, P, D, K}},
        Y::Union{Nothing, _Input} = nothing;
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
        aggregator::Function = mixture,
    ) where {T, P, D, K}
    isnothing(Y) && throw(ArgumentError("JointIndepDataPropagator rand requires Y"))
    prop = fp.prop
    sel = intersect(prop.vars, vars isa Int ? [vars] : vars)
    Ym = _to_colmajor(Y)

    Δt_delta = prop.Δt .∈ Ref(prop.delta.Δt)
    Δt_value = prop.Δt .∈ Ref(prop.value.Δt)
    vars_delta = intersect(prop.delta.vars, sel)
    sel_d_idx = [findfirst(==(v), prop.delta.vars) for v in vars_delta]
    𝒩_delta = _data_normals(prop.delta, fp.zs[:, Δt_delta], sel_d_idx) .+ Ym[vars_delta, Δt_delta]
    vars_value = intersect(prop.value.vars, sel)
    sel_v_idx = [findfirst(==(v), prop.value.vars) for v in vars_value]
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
    sel = intersect(prop.vars, vars isa Int ? [vars] : vars)
    Ym = _to_colmajor(Y)
    Δt_delta = prop.Δt .∈ Ref(prop.delta.Δt)
    Δt_value = prop.Δt .∈ Ref(prop.value.Δt)
    vars_delta = intersect(prop.delta.vars, sel)
    sel_d_idx = [findfirst(==(v), prop.delta.vars) for v in vars_delta]
    𝒩_delta = _data_normals(prop.delta, fp.zs[:, Δt_delta], sel_d_idx) .+ Ym[vars_delta, Δt_delta]
    vars_value = intersect(prop.value.vars, sel)
    sel_v_idx = [findfirst(==(v), prop.value.vars) for v in vars_value]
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
    sel = intersect(prop.vars, vars isa Int ? [vars] : vars)
    Δt_delta = prop.Δt .∈ Ref(prop.delta.Δt)
    Δt_value = prop.Δt .∈ Ref(prop.value.Δt)
    vars_delta = intersect(prop.delta.vars, sel)
    sel_d_idx = [findfirst(==(v), prop.delta.vars) for v in vars_delta]
    𝒩_delta = _data_normals(prop.delta, fp.zs[:, Δt_delta], sel_d_idx)
    vars_value = intersect(prop.value.vars, sel)
    sel_v_idx = [findfirst(==(v), prop.value.vars) for v in vars_value]
    𝒩_value = _data_normals(prop.value, fp.zs[:, Δt_value], sel_v_idx)
    out = Vector{T}(undef, length(sel))
    @inbounds for (k, v) in enumerate(sel)
        d_idx = findfirst(==(v), vars_delta)
        v_idx = findfirst(==(v), vars_value)
        𝒩 = vcat(
            isnothing(d_idx) ? Normal{T}[] : vec(𝒩_delta[d_idx, :]),
            isnothing(v_idx) ? Normal{T}[] : vec(𝒩_value[v_idx, :]),
        )
        μs = mean.(𝒩)
        μ̄ = mean(μs)
        out[k] = mean(var.(𝒩)) + mean((μs .- μ̄) .^ 2)
    end
    return StateSpaceSet(reshape(out, 1, length(sel)); warn = false)
end

# JointIndepExtendedDataPropagator: delegates via inner IndepData propagators
function Base.rand(
        rng::Random.AbstractRNG,
        fp::FiniteDataPropagator{T, P, D, K, <:JointIndepExtendedDataPropagator{T, P, D, K}},
        Y::Union{Nothing, _Input} = nothing;
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
        aggregator::Function = mixture,
    ) where {T, P, D, K}
    isnothing(Y) && throw(ArgumentError("JointIndepExtendedDataPropagator rand requires Y"))
    prop = fp.prop
    sel = intersect(prop.vars, vars isa Int ? [vars] : vars)
    Ym = _to_colmajor(Y)
    Δt_delta = prop.Δt .∈ Ref(prop.delta.Δt)
    Δt_value = prop.Δt .∈ Ref(prop.value.Δt)
    vars_delta = intersect(prop.delta.vars, sel)
    sel_d_idx = [findfirst(==(v), prop.delta.vars) for v in vars_delta]
    𝒩_delta = _data_normals(prop.delta.prop, fp.zs[:, Δt_delta], sel_d_idx) .+
        Ym[vars_delta, Δt_delta]
    vars_value = intersect(prop.value.vars, sel)
    sel_v_idx = [findfirst(==(v), prop.value.vars) for v in vars_value]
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

# IndepExtendedData propagators: delegate to inner IndepData propagator
Base.rand(
    rng::Random.AbstractRNG,
    fp::FiniteDataPropagator{T, P, D, K, <:Union{IndepExtendedDataDeltaPropagator{T, P, D, K}, IndepExtendedDataValuePropagator{T, P, D, K}}},
    Y::Union{Nothing, _Input} = nothing;
    kwargs...
) where {T, P, D, K} =
    rand(rng, FiniteDataPropagator(fp.prop.prop, fp.zs), Y; kwargs...)
Base.rand(
    fp::FiniteDataPropagator{<:Any, <:Any, <:Any, <:Any, <:Union{IndepExtendedDataDeltaPropagator, IndepExtendedDataValuePropagator}},
    Y = nothing; kwargs...
) = rand(Random.default_rng(), fp, Y; kwargs...)


## FinitePhasePropagator statistics ##

"""
    rand([rng,] fp::FinitePhasePropagator; vars, aggregator) -> StateSpaceSet

Sample the next phase-space coordinate. Returns a 1-point `StateSpaceSet` of
dimension `length(vars)` (default: all `P` phase dimensions).
"""
function Base.rand(
        rng::Random.AbstractRNG,
        fp::FinitePhasePropagator{T, P, K, <:Union{IndepPhaseDeltaPropagator{T, P, K}, IndepPhaseValuePropagator{T, P, K}}};
        vars::Union{Int, AbstractVector{Int}} = 1:P,
        aggregator::Function = mixture,
    ) where {T, P, K}
    M = _propmode(fp.prop)
    sel = vars isa Int ? (vars:vars) : vars
    𝒩 = _phase_normals(fp.prop, fp.zs, collect(sel))  # length(sel) × K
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
    𝒩 = _phase_normals(fp.prop, fp.zs, collect(sel))   # variance is mode-independent
    out = Vector{T}(undef, length(sel))
    @inbounds for k in 1:length(sel)
        row = view(𝒩, k, :)
        μs = mean.(row)
        μ̄ = mean(μs)
        out[k] = mean(var.(row)) + mean((μs .- μ̄) .^ 2)
    end
    return StateSpaceSet(reshape(out, 1, length(sel)); warn = false)
end

function Statistics.std(
        fp::FinitePhasePropagator{T, P, K, <:Union{IndepPhaseDeltaPropagator{T, P, K}, IndepPhaseValuePropagator{T, P, K}}};
        vars::Union{Int, AbstractVector{Int}} = 1:P,
    ) where {T, P, K}
    v = var(fp; vars)
    return StateSpaceSet(sqrt.(Matrix(v)); warn = false)
end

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
        row = view(𝒩, k, :)
        μs = mean.(row)
        μ̄ = mean(μs)
        μv[k] = μ̄
        σ²v[k] = mean(var.(row)) + mean((μs .- μ̄) .^ 2)
    end
    return StateSpaceSet(reshape(μv, 1, length(sel)); warn = false),
        StateSpaceSet(reshape(σ²v, 1, length(sel)); warn = false)
end

function StatsBase.mean_and_std(
        fp::FinitePhasePropagator{T, P, K, <:Union{IndepPhaseDeltaPropagator{T, P, K}, IndepPhaseValuePropagator{T, P, K}}};
        vars::Union{Int, AbstractVector{Int}} = 1:P,
    ) where {T, P, K}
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
    sel = vars isa Int ? (vars:vars) : vars
    Δt_delta = prop.Δt .∈ Ref(prop.delta.Δt)
    Δt_value = prop.Δt .∈ Ref(prop.value.Δt)
    𝒩_delta = _phase_normals(prop.delta, fp.zs[:, Δt_delta], collect(sel)) .+ fp.zs[sel, Δt_delta]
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
    sel = vars isa Int ? (vars:vars) : vars
    Δt_delta = prop.Δt .∈ Ref(prop.delta.Δt)
    Δt_value = prop.Δt .∈ Ref(prop.value.Δt)
    𝒩_delta = _phase_normals(prop.delta, fp.zs[:, Δt_delta], collect(sel)) .+ fp.zs[sel, Δt_delta]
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
    sel = vars isa Int ? (vars:vars) : vars
    Δt_delta = prop.Δt .∈ Ref(prop.delta.Δt)
    Δt_value = prop.Δt .∈ Ref(prop.value.Δt)
    𝒩_delta = _phase_normals(prop.delta, fp.zs[:, Δt_delta], collect(sel))
    𝒩_value = _phase_normals(prop.value, fp.zs[:, Δt_value], collect(sel))
    out = Vector{T}(undef, length(sel))
    @inbounds for k in 1:length(sel)
        𝒩 = vcat(vec(𝒩_delta[k, :]), vec(𝒩_value[k, :]))
        μs = mean.(𝒩)
        μ̄ = mean(μs)
        out[k] = mean(var.(𝒩)) + mean((μs .- μ̄) .^ 2)
    end
    return StateSpaceSet(reshape(out, 1, length(sel)); warn = false)
end


## FiniteDataPropagator — PCAData propagators ##

# Dispatch union for single-mode PCA data propagators.
const _PCADataProp{T, P, D, K} = Union{PCADataDeltaPropagator{T, P, D, K}, PCADataValuePropagator{T, P, D, K}}

# Reconstruct from a single lag k (for mixture aggregator — shared lag ensures correlated sample).
function _pca_reconstruct(
        rng::Random.AbstractRNG,
        prop::_PCADataProp{T},
        𝒩_pca::AbstractMatrix{<:Normal},
        k::Int,
    ) where {T}
    R = size(𝒩_pca, 1)
    P = size(prop.W_full, 1)
    c = Vector{T}(undef, P)
    @inbounds for r in 1:R
        c[r] = rand(rng, 𝒩_pca[r, k])
    end
    @inbounds for i in eachindex(prop.λ_res)
        c[R + i] = sqrt(prop.λ_res[i]) * randn(rng, T)
    end
    ỹ = prop.W_full * c
    return ỹ .* prop.std_target.scale .+ prop.std_target.mean
end

# Reconstruct using a per-PC aggregator (for non-mixture: aggregates each PC independently).
function _pca_reconstruct_agg(
        rng::Random.AbstractRNG,
        prop::_PCADataProp{T},
        𝒩_pca::AbstractMatrix{<:Normal},
        aggregator::Function,
    ) where {T}
    R = size(𝒩_pca, 1)
    P = size(prop.W_full, 1)
    c = Vector{T}(undef, P)
    @inbounds for r in 1:R
        c[r] = rand(rng, aggregator(view(𝒩_pca, r, :)))
    end
    @inbounds for i in eachindex(prop.λ_res)
        c[R + i] = sqrt(prop.λ_res[i]) * randn(rng, T)
    end
    ỹ = prop.W_full * c
    return ỹ .* prop.std_target.scale .+ prop.std_target.mean
end

# Assemble full output vector by placing pca and indep results in correct positions.
function _pca_assemble(
        y_pca::Vector{T}, vars_pca::Vector{Int},
        y_ind::Vector{T},  vars_indep::Vector{Int},
        vars::Vector{Int},
    ) where {T}
    out = Vector{T}(undef, length(vars))
    @inbounds for (i, v) in enumerate(vars)
        j = findfirst(==(v), vars_pca)
        out[i] = !isnothing(j) ? y_pca[j] : y_ind[findfirst(==(v), vars_indep)]
    end
    return out
end

# Sample the independent (JointIndep) part of a JointPCADataPropagator.
function _joint_indep_rand(
        rng::Random.AbstractRNG,
        prop::JointPCADataPropagator{T},
        fp_zs::AbstractMatrix{T},
        Ym::AbstractMatrix{T},
        aggregator::Function,
    ) where {T}
    indep = prop.indep
    n_indep = length(prop.vars_indep)
    Δt_iv = prop.Δt .∈ Ref(indep.value.Δt)
    Δt_id = prop.Δt .∈ Ref(indep.delta.Δt)
    Kv = sum(Δt_iv); Kd = sum(Δt_id)
    sel_idx = collect(1:n_indep)
    𝒩_iv = _data_normals(indep.value, fp_zs[:, Δt_iv], sel_idx)
    𝒩_id = _data_normals(indep.delta, fp_zs[:, Δt_id], sel_idx) .+ Ym[prop.vars_indep, Δt_id]
    y_ind = Vector{T}(undef, n_indep)
    if aggregator === mixture
        idx_i = rand(rng, 1:Kv + Kd)
        for k in 1:n_indep
            y_ind[k] = idx_i ≤ Kv ? rand(rng, 𝒩_iv[k, idx_i]) : rand(rng, 𝒩_id[k, idx_i - Kv])
        end
    else
        for k in 1:n_indep
            𝒩 = vcat(vec(𝒩_iv[k, :]), vec(𝒩_id[k, :]))
            y_ind[k] = rand(rng, aggregator(𝒩))
        end
    end
    return y_ind
end

function _joint_indep_mean(prop::JointPCADataPropagator{T}, fp_zs::AbstractMatrix{T}, Ym::AbstractMatrix{T}) where {T}
    indep = prop.indep
    n_indep = length(prop.vars_indep)
    Δt_iv = prop.Δt .∈ Ref(indep.value.Δt)
    Δt_id = prop.Δt .∈ Ref(indep.delta.Δt)
    sel_idx = collect(1:n_indep)
    𝒩_iv = _data_normals(indep.value, fp_zs[:, Δt_iv], sel_idx)
    𝒩_id = _data_normals(indep.delta, fp_zs[:, Δt_id], sel_idx) .+ Ym[prop.vars_indep, Δt_id]
    μ_ind = Vector{T}(undef, n_indep)
    for k in 1:n_indep
        𝒩 = vcat(vec(𝒩_iv[k, :]), vec(𝒩_id[k, :]))
        μ_ind[k] = mean(mean(𝒩))
    end
    return μ_ind
end

function _joint_indep_var(prop::JointPCADataPropagator{T}, fp_zs::AbstractMatrix{T}) where {T}
    indep = prop.indep
    n_indep = length(prop.vars_indep)
    Δt_iv = prop.Δt .∈ Ref(indep.value.Δt)
    Δt_id = prop.Δt .∈ Ref(indep.delta.Δt)
    sel_idx = collect(1:n_indep)
    𝒩_iv = _data_normals(indep.value, fp_zs[:, Δt_iv], sel_idx)
    𝒩_id = _data_normals(indep.delta, fp_zs[:, Δt_id], sel_idx)
    v_ind = Vector{T}(undef, n_indep)
    for k in 1:n_indep
        𝒩 = vcat(vec(𝒩_iv[k, :]), vec(𝒩_id[k, :]))
        μs = mean.(𝒩); μ̄ = mean(μs)
        v_ind[k] = mean(var.(𝒩)) + mean((μs .- μ̄) .^ 2)
    end
    return v_ind
end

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
    R = size(prop.pca)[2]
    𝒩_pca = _data_normals(prop.pca, fp.zs, collect(1:R))   # R × K Normals

    if aggregator === mixture
        k = rand(rng, 1:K)
        y_pca = _pca_reconstruct(rng, prop, 𝒩_pca, k)
        if M === DeltaMode
            Y = _to_colmajor(y)
            k_y = size(Y, 2) == 1 ? 1 : k
            y_pca .+= Y[prop.vars_pca, k_y]
        end
    else
        y_pca = _pca_reconstruct_agg(rng, prop, 𝒩_pca, aggregator)
        if M === DeltaMode
            Y = _to_colmajor(y)
            y_t = vec(mean(Y[prop.vars_pca, :]; dims = 2))
            y_pca .+= y_t
        end
    end

    if isnothing(prop.indep)
        out = y_pca
    else
        fp_indep = FiniteDataPropagator(prop.indep, fp.zs)
        y_ind_sss = rand(rng, fp_indep, y; aggregator = aggregator)
        y_ind = Vector{T}(y_ind_sss[1])
        out = _pca_assemble(y_pca, prop.vars_pca, y_ind, prop.vars_indep, prop.vars)
    end
    sel, _ = _resolve_sel(prop.vars, vars)
    sel_idx = [findfirst(==(v), prop.vars) for v in sel]
    return StateSpaceSet(reshape(out[sel_idx], 1, length(sel)); warn = false)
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
    R = size(prop.pca)[2]
    𝒩_pca = _data_normals(prop.pca, fp.zs, collect(1:R))
    μ_C = [mean(mean.(view(𝒩_pca, r, :))) for r in 1:R]
    μ_C_all = vcat(μ_C, zeros(T, length(prop.λ_res)))
    y_pca = (prop.W_full * μ_C_all) .* prop.std_target.scale .+ prop.std_target.mean

    if isnothing(prop.indep)
        out = y_pca
    else
        fp_indep = FiniteDataPropagator(prop.indep, fp.zs)
        μ_ind = Vector{T}(mean(fp_indep)[1])
        out = _pca_assemble(y_pca, prop.vars_pca, μ_ind, prop.vars_indep, prop.vars)
    end
    sel, _ = _resolve_sel(prop.vars, vars)
    sel_idx = [findfirst(==(v), prop.vars) for v in sel]
    return StateSpaceSet(reshape(T.(out[sel_idx]), 1, length(sel)); warn = false)
end

function Statistics.mean(
        fp::FiniteDataPropagator{T, P, D, K, <:_PCADataProp},
        y::_Input;
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    prop = fp.prop
    R = size(prop.pca)[2]
    𝒩_pca = _data_normals(prop.pca, fp.zs, collect(1:R))
    μ_C = [mean(mean.(view(𝒩_pca, r, :))) for r in 1:R]
    μ_C_all = vcat(μ_C, zeros(T, length(prop.λ_res)))
    y_pca = (prop.W_full * μ_C_all) .* prop.std_target.scale .+ prop.std_target.mean
    if _propmode(prop) === DeltaMode
        Y = _to_colmajor(y)
        y_pca .+= vec(mean(Y[prop.vars_pca, :]; dims = 2))
    end

    if isnothing(prop.indep)
        out = y_pca
    else
        fp_indep = FiniteDataPropagator(prop.indep, fp.zs)
        μ_ind = Vector{T}(_propmode(prop) === DeltaMode ? mean(fp_indep, y)[1] : mean(fp_indep)[1])
        out = _pca_assemble(y_pca, prop.vars_pca, μ_ind, prop.vars_indep, prop.vars)
    end
    sel, _ = _resolve_sel(prop.vars, vars)
    sel_idx = [findfirst(==(v), prop.vars) for v in sel]
    return StateSpaceSet(reshape(T.(out[sel_idx]), 1, length(sel)); warn = false)
end

function Statistics.var(
        fp::FiniteDataPropagator{T, P, D, K, <:_PCADataProp};
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    prop = fp.prop
    R = size(prop.pca)[2]
    𝒩_pca = _data_normals(prop.pca, fp.zs, collect(1:R))
    σ2_C = Vector{T}(undef, R)
    @inbounds for r in 1:R
        row = view(𝒩_pca, r, :); μs = mean.(row); μ̄ = mean(μs)
        σ2_C[r] = mean(var.(row)) + mean((μs .- μ̄) .^ 2)
    end
    σ2_ỹ = (prop.W_full .^ 2) * vcat(σ2_C, prop.λ_res)
    σ2_y_pca = σ2_ỹ .* prop.std_target.scale .^ 2

    if isnothing(prop.indep)
        out = σ2_y_pca
    else
        fp_indep = FiniteDataPropagator(prop.indep, fp.zs)
        v_ind = Vector{T}(var(fp_indep)[1])
        out = _pca_assemble(σ2_y_pca, prop.vars_pca, v_ind, prop.vars_indep, prop.vars)
    end
    sel, _ = _resolve_sel(prop.vars, vars)
    sel_idx = [findfirst(==(v), prop.vars) for v in sel]
    return StateSpaceSet(reshape(out[sel_idx], 1, length(sel)); warn = false)
end

function Statistics.std(
        fp::FiniteDataPropagator{T, P, D, K, <:_PCADataProp};
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    return StateSpaceSet(sqrt.(Matrix(var(fp; vars))); warn = false)
end

function StatsBase.mean_and_var(
        fp::FiniteDataPropagator{T, P, D, K, <:_PCADataProp};
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    return mean(fp; vars), var(fp; vars)
end

function StatsBase.mean_and_var(
        fp::FiniteDataPropagator{T, P, D, K, <:_PCADataProp},
        y::_Input;
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    return mean(fp, y; vars), var(fp; vars)
end

function StatsBase.mean_and_std(
        fp::FiniteDataPropagator{T, P, D, K, <:_PCADataProp};
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    μ, σ2 = mean_and_var(fp; vars)
    return μ, StateSpaceSet(sqrt.(Matrix(σ2)); warn = false)
end

function StatsBase.mean_and_std(
        fp::FiniteDataPropagator{T, P, D, K, <:_PCADataProp},
        y::_Input;
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    μ, σ2 = mean_and_var(fp, y; vars)
    return μ, StateSpaceSet(sqrt.(Matrix(σ2)); warn = false)
end


## FiniteDataPropagator — JointPCADataPropagator ##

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
    Δt_val = prop.Δt .∈ Ref(prop.pca.value.Δt)
    Δt_del = prop.Δt .∈ Ref(prop.pca.delta.Δt)
    Kv = sum(Δt_val); Kd = sum(Δt_del)
    Rv = size(prop.pca.value.pca)[2]; Rd = size(prop.pca.delta.pca)[2]
    𝒩_val = _data_normals(prop.pca.value.pca, fp.zs[:, Δt_val], collect(1:Rv))
    𝒩_del = _data_normals(prop.pca.delta.pca, fp.zs[:, Δt_del], collect(1:Rd))

    if aggregator === mixture
        idx = rand(rng, 1:Kv + Kd)
        if idx ≤ Kv
            y_pca = _pca_reconstruct(rng, prop.pca.value, 𝒩_val, idx)
        else
            y_pca = _pca_reconstruct(rng, prop.pca.delta, 𝒩_del, idx - Kv)
            k_y = size(Y, 2) == 1 ? 1 : idx - Kv
            y_pca .+= Y[prop.vars_pca, k_y]
        end
    else
        y_v = _pca_reconstruct_agg(rng, prop.pca.value, 𝒩_val, aggregator)
        y_d = _pca_reconstruct_agg(rng, prop.pca.delta, 𝒩_del, aggregator)
        y_d .+= vec(mean(Y[prop.vars_pca, :]; dims = 2))
        y_pca = (y_v .+ y_d) ./ 2
    end

    if isnothing(prop.indep)
        out = y_pca
    else
        y_ind = _joint_indep_rand(rng, prop, fp.zs, Y, aggregator)
        out = _pca_assemble(y_pca, prop.vars_pca, y_ind, prop.vars_indep, prop.vars)
    end
    sel, _ = _resolve_sel(prop.vars, vars)
    sel_idx = [findfirst(==(v), prop.vars) for v in sel]
    return StateSpaceSet(reshape(out[sel_idx], 1, length(sel)); warn = false)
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
    Δt_val = prop.Δt .∈ Ref(prop.pca.value.Δt)
    Δt_del = prop.Δt .∈ Ref(prop.pca.delta.Δt)
    Rv = size(prop.pca.value.pca)[2]; Rd = size(prop.pca.delta.pca)[2]
    𝒩_val = _data_normals(prop.pca.value.pca, fp.zs[:, Δt_val], collect(1:Rv))
    𝒩_del = _data_normals(prop.pca.delta.pca, fp.zs[:, Δt_del], collect(1:Rd))
    μ_Cv = vcat([mean(mean.(view(𝒩_val, r, :))) for r in 1:Rv], zeros(T, length(prop.pca.value.λ_res)))
    μ_Cd = vcat([mean(mean.(view(𝒩_del, r, :))) for r in 1:Rd], zeros(T, length(prop.pca.delta.λ_res)))
    μ_val = (prop.pca.value.W_full * μ_Cv) .* prop.pca.value.std_target.scale .+ prop.pca.value.std_target.mean
    μ_del = (prop.pca.delta.W_full * μ_Cd) .* prop.pca.delta.std_target.scale .+ prop.pca.delta.std_target.mean
    μ_del .+= vec(mean(Y[prop.vars_pca, :]; dims = 2))
    y_pca = (μ_val .+ μ_del) ./ 2

    if isnothing(prop.indep)
        out = y_pca
    else
        μ_ind = _joint_indep_mean(prop, fp.zs, Y)
        out = _pca_assemble(y_pca, prop.vars_pca, μ_ind, prop.vars_indep, prop.vars)
    end
    sel, _ = _resolve_sel(prop.vars, vars)
    sel_idx = [findfirst(==(v), prop.vars) for v in sel]
    return StateSpaceSet(reshape(T.(out[sel_idx]), 1, length(sel)); warn = false)
end

function Statistics.var(
        fp::FiniteDataPropagator{T, P, D, K, <:JointPCADataPropagator};
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    prop = fp.prop
    Δt_val = prop.Δt .∈ Ref(prop.pca.value.Δt)
    Δt_del = prop.Δt .∈ Ref(prop.pca.delta.Δt)
    Rv = size(prop.pca.value.pca)[2]; Rd = size(prop.pca.delta.pca)[2]
    𝒩_val = _data_normals(prop.pca.value.pca, fp.zs[:, Δt_val], collect(1:Rv))
    𝒩_del = _data_normals(prop.pca.delta.pca, fp.zs[:, Δt_del], collect(1:Rd))
    σ2_Cv = [begin row = view(𝒩_val, r, :); μs = mean.(row); μ̄ = mean(μs)
                mean(var.(row)) + mean((μs .- μ̄) .^ 2) end for r in 1:Rv]
    σ2_Cd = [begin row = view(𝒩_del, r, :); μs = mean.(row); μ̄ = mean(μs)
                mean(var.(row)) + mean((μs .- μ̄) .^ 2) end for r in 1:Rd]
    σ2_val = ((prop.pca.value.W_full .^ 2) * vcat(σ2_Cv, prop.pca.value.λ_res)) .* prop.pca.value.std_target.scale .^ 2
    σ2_del = ((prop.pca.delta.W_full .^ 2) * vcat(σ2_Cd, prop.pca.delta.λ_res)) .* prop.pca.delta.std_target.scale .^ 2
    σ2_y_pca = (σ2_val .+ σ2_del) ./ 2

    if isnothing(prop.indep)
        out = σ2_y_pca
    else
        v_ind = _joint_indep_var(prop, fp.zs)
        out = _pca_assemble(σ2_y_pca, prop.vars_pca, v_ind, prop.vars_indep, prop.vars)
    end
    sel, _ = _resolve_sel(prop.vars, vars)
    sel_idx = [findfirst(==(v), prop.vars) for v in sel]
    return StateSpaceSet(reshape(out[sel_idx], 1, length(sel)); warn = false)
end


## FinitePhasePropagator — PCA phase propagators ##

const _PCAPhaseProp{T, P, K} = Union{PCADeltaPhasePropagator{T, P, K}, PCAValuePhasePropagator{T, P, K}}

function _pca_phase_reconstruct(
        rng::Random.AbstractRNG,
        prop::_PCAPhaseProp{T},
        𝒩_inner::AbstractMatrix{<:Normal},
        k::Int,
    ) where {T}
    R = size(𝒩_inner, 1)
    P = size(prop.W_full, 1)
    c = Vector{T}(undef, P)
    @inbounds for r in 1:R
        c[r] = rand(rng, 𝒩_inner[r, k])
    end
    @inbounds for i in eachindex(prop.λ_res)
        c[R + i] = sqrt(prop.λ_res[i]) * randn(rng, T)
    end
    z̃ = prop.W_full * c
    return z̃ .* prop.std_target.scale .+ prop.std_target.mean
end

function _pca_phase_reconstruct_agg(
        rng::Random.AbstractRNG,
        prop::_PCAPhaseProp{T},
        𝒩_inner::AbstractMatrix{<:Normal},
        aggregator::Function,
    ) where {T}
    R = size(𝒩_inner, 1)
    P = size(prop.W_full, 1)
    c = Vector{T}(undef, P)
    @inbounds for r in 1:R
        c[r] = rand(rng, aggregator(view(𝒩_inner, r, :)))
    end
    @inbounds for i in eachindex(prop.λ_res)
        c[R + i] = sqrt(prop.λ_res[i]) * randn(rng, T)
    end
    z̃ = prop.W_full * c
    return z̃ .* prop.std_target.scale .+ prop.std_target.mean
end

function Base.rand(
        rng::Random.AbstractRNG,
        fp::FinitePhasePropagator{T, P, K, <:_PCAPhaseProp};
        vars::Union{Int, AbstractVector{Int}} = 1:P,
        aggregator::Function = mixture,
    ) where {T, P, K}
    prop = fp.prop
    R = size(prop.pca)[2]
    𝒩_inner = _data_normals(prop.pca, fp.zs, collect(1:R))

    if aggregator === mixture
        k = rand(rng, 1:K)
        z_next = _pca_phase_reconstruct(rng, prop, 𝒩_inner, k)
    else
        z_next = _pca_phase_reconstruct_agg(rng, prop, 𝒩_inner, aggregator)
    end

    if _propmode(prop) === DeltaMode
        z_t = vec(mean(fp.zs; dims = 2))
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
    R = size(prop.pca)[2]
    𝒩_inner = _data_normals(prop.pca, fp.zs, collect(1:R))
    μ_C = [mean(mean.(view(𝒩_inner, r, :))) for r in 1:R]
    μ_C_all = vcat(μ_C, zeros(T, length(prop.λ_res)))
    z_next = (prop.W_full * μ_C_all) .* prop.std_target.scale .+ prop.std_target.mean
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
    R = size(prop.pca)[2]
    𝒩_inner = _data_normals(prop.pca, fp.zs, collect(1:R))
    σ2_C = Vector{T}(undef, R)
    @inbounds for r in 1:R
        row = view(𝒩_inner, r, :); μs = mean.(row); μ̄ = mean(μs)
        σ2_C[r] = mean(var.(row)) + mean((μs .- μ̄) .^ 2)
    end
    σ2_z = ((prop.W_full .^ 2) * vcat(σ2_C, prop.λ_res)) .* prop.std_target.scale .^ 2
    sel = vars isa Int ? (vars:vars) : vars
    return StateSpaceSet(reshape(σ2_z[sel], 1, length(sel)); warn = false)
end

function Statistics.std(
        fp::FinitePhasePropagator{T, P, K, <:_PCAPhaseProp};
        vars::Union{Int, AbstractVector{Int}} = 1:P,
    ) where {T, P, K}
    return StateSpaceSet(sqrt.(Matrix(var(fp; vars))); warn = false)
end

function StatsBase.mean_and_var(
        fp::FinitePhasePropagator{T, P, K, <:_PCAPhaseProp};
        vars::Union{Int, AbstractVector{Int}} = 1:P,
    ) where {T, P, K}
    return mean(fp; vars), var(fp; vars)
end

function StatsBase.mean_and_std(
        fp::FinitePhasePropagator{T, P, K, <:_PCAPhaseProp};
        vars::Union{Int, AbstractVector{Int}} = 1:P,
    ) where {T, P, K}
    μ, σ2 = mean_and_var(fp; vars)
    return μ, StateSpaceSet(sqrt.(Matrix(σ2)); warn = false)
end


## FinitePhasePropagator — JointPCAPhasePropagator ##

function Base.rand(
        rng::Random.AbstractRNG,
        fp::FinitePhasePropagator{T, P, K, <:JointPCAPhasePropagator};
        vars::Union{Int, AbstractVector{Int}} = 1:P,
        aggregator::Function = mixture,
    ) where {T, P, K}
    prop = fp.prop
    Δt_val = prop.Δt .∈ Ref(prop.pca.value.Δt)
    Δt_del = prop.Δt .∈ Ref(prop.pca.delta.Δt)
    Kv = sum(Δt_val); Kd = sum(Δt_del)
    Rv = size(prop.pca.value.pca)[2]; Rd = size(prop.pca.delta.pca)[2]
    𝒩_val = _data_normals(prop.pca.value.pca, fp.zs[:, Δt_val], collect(1:Rv))
    𝒩_del = _data_normals(prop.pca.delta.pca, fp.zs[:, Δt_del], collect(1:Rd))

    if aggregator === mixture
        idx = rand(rng, 1:Kv + Kd)
        if idx ≤ Kv
            z_next = _pca_phase_reconstruct(rng, prop.pca.value, 𝒩_val, idx)
        else
            z_next = _pca_phase_reconstruct(rng, prop.pca.delta, 𝒩_del, idx - Kv)
            z_next .+= vec(mean(fp.zs[:, Δt_del]; dims = 2))
        end
    else
        z_v = _pca_phase_reconstruct_agg(rng, prop.pca.value, 𝒩_val, aggregator)
        z_d = _pca_phase_reconstruct_agg(rng, prop.pca.delta, 𝒩_del, aggregator)
        z_d .+= vec(mean(fp.zs[:, Δt_del]; dims = 2))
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
    Δt_val = prop.Δt .∈ Ref(prop.pca.value.Δt)
    Δt_del = prop.Δt .∈ Ref(prop.pca.delta.Δt)
    Rv = size(prop.pca.value.pca)[2]; Rd = size(prop.pca.delta.pca)[2]
    𝒩_val = _data_normals(prop.pca.value.pca, fp.zs[:, Δt_val], collect(1:Rv))
    𝒩_del = _data_normals(prop.pca.delta.pca, fp.zs[:, Δt_del], collect(1:Rd))
    μ_Cv = vcat([mean(mean.(view(𝒩_val, r, :))) for r in 1:Rv], zeros(T, length(prop.pca.value.λ_res)))
    μ_Cd = vcat([mean(mean.(view(𝒩_del, r, :))) for r in 1:Rd], zeros(T, length(prop.pca.delta.λ_res)))
    μ_val = (prop.pca.value.W_full * μ_Cv) .* prop.pca.value.std_target.scale .+ prop.pca.value.std_target.mean
    μ_del = (prop.pca.delta.W_full * μ_Cd) .* prop.pca.delta.std_target.scale .+ prop.pca.delta.std_target.mean
    μ_del .+= vec(mean(fp.zs[:, Δt_del]; dims = 2))
    z_next = (μ_val .+ μ_del) ./ 2
    sel = vars isa Int ? (vars:vars) : vars
    return StateSpaceSet(reshape(T.(z_next[sel]), 1, length(sel)); warn = false)
end

function Statistics.var(
        fp::FinitePhasePropagator{T, P, K, <:JointPCAPhasePropagator};
        vars::Union{Int, AbstractVector{Int}} = 1:P,
    ) where {T, P, K}
    prop = fp.prop
    Δt_val = prop.Δt .∈ Ref(prop.pca.value.Δt)
    Δt_del = prop.Δt .∈ Ref(prop.pca.delta.Δt)
    Rv = size(prop.pca.value.pca)[2]; Rd = size(prop.pca.delta.pca)[2]
    𝒩_val = _data_normals(prop.pca.value.pca, fp.zs[:, Δt_val], collect(1:Rv))
    𝒩_del = _data_normals(prop.pca.delta.pca, fp.zs[:, Δt_del], collect(1:Rd))
    σ2_Cv = [begin row = view(𝒩_val, r, :); μs = mean.(row); μ̄ = mean(μs)
                mean(var.(row)) + mean((μs .- μ̄) .^ 2) end for r in 1:Rv]
    σ2_Cd = [begin row = view(𝒩_del, r, :); μs = mean.(row); μ̄ = mean(μs)
                mean(var.(row)) + mean((μs .- μ̄) .^ 2) end for r in 1:Rd]
    σ2_val = ((prop.pca.value.W_full .^ 2) * vcat(σ2_Cv, prop.pca.value.λ_res)) .* prop.pca.value.std_target.scale .^ 2
    σ2_del = ((prop.pca.delta.W_full .^ 2) * vcat(σ2_Cd, prop.pca.delta.λ_res)) .* prop.pca.delta.std_target.scale .^ 2
    σ2_z = (σ2_val .+ σ2_del) ./ 2
    sel = vars isa Int ? (vars:vars) : vars
    return StateSpaceSet(reshape(σ2_z[sel], 1, length(sel)); warn = false)
end
