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


#====================#
#= PropMode combine =#
#====================#
#
# DeltaMode: shift the predicted Normals by the current observation Y
# ValueMode: pass the Normals through unchanged

_combine(::Type{DeltaMode}, 𝒩::AbstractMatrix{<:Normal}, Y::AbstractMatrix{<:Real}) = 𝒩 .+ Y
_combine(::Type{ValueMode}, 𝒩::AbstractMatrix{<:Normal}, ::AbstractMatrix{<:Real}) = 𝒩

_propmode(::DataPropagator{T, M}) where {T, M} = M
_propmode(::PhasePropagator{T, M}) where {T, M} = M


#============================================#
#= Internal helpers: build Normal matrices  =#
#============================================#
#
# _data_normals: used by FiniteDataPropagator rand/mean/var methods to avoid
# duplicating GP evaluation logic.

function _data_normals(
        prop::DataPropagator{T, M, P, D, K},
        zs::Matrix{T},
        sel_idx::AbstractVector{Int},
    ) where {T, M, P, D, K}
    fp = FinitePredictor(prop.predictor, zs)
    return Normal(fp; i = sel_idx)    # (length(sel_idx) × K) matrix of Normals
end

_data_normals(prop::ExtendedDataPropagator, zs, sel_idx) =
    _data_normals(prop.inner, zs, sel_idx)

function _phase_normals(
        prop::PhasePropagator{T, M, P, K},
        zs::Matrix{T},
        sel_idx::AbstractVector{Int} = 1:P,
    ) where {T, M, P, K}
    fp = FinitePredictor(prop.predictor, zs)
    return Normal(fp; i = sel_idx)    # (length(sel_idx) × K) matrix of Normals
end


#===========================================#
#= Helper: resolve variable selection      =#
#===========================================#

function _resolve_sel(prop_vars::Vector{Int}, vars::Union{Int, AbstractVector{Int}})
    vars_vec = vars isa Int ? [vars] : vars
    sel = intersect(prop_vars, vars_vec)
    sel_idx = [findfirst(==(v), prop_vars) for v in sel]
    return sel, sel_idx
end


#================================================#
#= FiniteDataPropagator — single-mode variants  =#
#================================================#

"""
    rand([rng,] fp::FiniteDataPropagator, Y=nothing; vars, aggregator) -> StateSpaceSet

Sample the next data state. `Y` (`_Input`, `dims × K`) is required for
`DeltaMode` (the GP predicts increments; `Y` provides the current observation to
add back). For `ValueMode` `Y` is ignored (pass `nothing` or omit).

Returns a 1-point `StateSpaceSet` of dimension `length(selected vars)`.
"""
function Base.rand(
        rng::Random.AbstractRNG,
        fp::FiniteDataPropagator{
            T, P, D, K,
            <:DataPropagator{T, <:PropMode, P, D, K},
        },
        Y::Union{Nothing, _Input} = nothing;
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
        aggregator::Function = mixture,
    ) where {T, P, D, K}
    M = _propmode(fp.prop)
    M === DeltaMode && isnothing(Y) && throw(
        ArgumentError(
            "DeltaMode rand requires Y (the current data history, dims × K)"
        )
    )
    sel, sel_idx = _resolve_sel(fp.prop.vars, vars)
    𝒩 = _data_normals(fp.prop, fp.zs, sel_idx)
    if M === DeltaMode
        Ymat = _to_colmajor(Y)
        𝒩 = 𝒩 .+ Ymat[sel, :]
    end
    out = Vector{T}(undef, length(sel))
    @inbounds for k in 1:length(sel)
        out[k] = rand(rng, aggregator(view(𝒩, k, :)))
    end
    return StateSpaceSet(reshape(out, 1, length(sel)); warn = false)
end
Base.rand(
    fp::FiniteDataPropagator{<:Any, <:Any, <:Any, <:Any, <:DataPropagator},
    Y = nothing; kwargs...
) = rand(Random.default_rng(), fp, Y; kwargs...)

"""
    mean(fp::FiniteDataPropagator{…, ValueMode, …}; vars) -> StateSpaceSet
    mean(fp::FiniteDataPropagator{…, DeltaMode, …}, Y; vars) -> StateSpaceSet

Moment-matched mean across time lags. DeltaMode requires `Y` (the current
observation). Returns a 1-point `StateSpaceSet` of dimension `length(vars)`.
"""
function Statistics.mean(
        fp::FiniteDataPropagator{
            T, P, D, K,
            <:DataPropagator{T, ValueMode, P, D, K},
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
            <:DataPropagator{T, DeltaMode, P, D, K},
        },
        Y::_Input;
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    sel, sel_idx = _resolve_sel(fp.prop.vars, vars)
    𝒩 = _data_normals(fp.prop, fp.zs, sel_idx)
    Ym = _to_colmajor(Y)
    𝒩 = 𝒩 .+ Ym[sel, :]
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
            <:DataPropagator{T, <:PropMode, P, D, K},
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
            <:DataPropagator{T, <:PropMode, P, D, K},
        };
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    v = var(fp; vars)
    return StateSpaceSet(sqrt.(Matrix(v)); warn = false)
end

function StatsBase.mean_and_var(
        fp::FiniteDataPropagator{
            T, P, D, K,
            <:DataPropagator{T, ValueMode, P, D, K},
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
            <:DataPropagator{T, DeltaMode, P, D, K},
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
            <:DataPropagator{T, ValueMode, P, D, K},
        };
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    μ, σ² = mean_and_var(fp; vars)
    return μ, StateSpaceSet(sqrt.(Matrix(σ²)); warn = false)
end

function StatsBase.mean_and_std(
        fp::FiniteDataPropagator{
            T, P, D, K,
            <:DataPropagator{T, DeltaMode, P, D, K},
        },
        Y::_Input;
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    μ, σ² = mean_and_var(fp, Y; vars)
    return μ, StateSpaceSet(sqrt.(Matrix(σ²)); warn = false)
end


#============================================================#
#= FiniteDataPropagator — Joint and JointExtended variants  =#
#============================================================#

function Base.rand(
        rng::Random.AbstractRNG,
        fp::FiniteDataPropagator{T, P, D, K, <:JointDataPropagator{T, P, D, K}},
        Y::Union{Nothing, _Input} = nothing;
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
        aggregator::Function = mixture,
    ) where {T, P, D, K}
    isnothing(Y) && throw(ArgumentError("JointDataPropagator rand requires Y"))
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
    fp::FiniteDataPropagator{<:Any, <:Any, <:Any, <:Any, <:JointDataPropagator},
    Y = nothing; kwargs...
) = rand(Random.default_rng(), fp, Y; kwargs...)

function Statistics.mean(
        fp::FiniteDataPropagator{T, P, D, K, <:JointDataPropagator{T, P, D, K}},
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
        fp::FiniteDataPropagator{T, P, D, K, <:JointDataPropagator{T, P, D, K}};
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

# JointExtendedDataPropagator: delegates via inner DataPropagators
function Base.rand(
        rng::Random.AbstractRNG,
        fp::FiniteDataPropagator{T, P, D, K, <:JointExtendedDataPropagator{T, P, D, K}},
        Y::Union{Nothing, _Input} = nothing;
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
        aggregator::Function = mixture,
    ) where {T, P, D, K}
    isnothing(Y) && throw(ArgumentError("JointExtendedDataPropagator rand requires Y"))
    prop = fp.prop
    sel = intersect(prop.vars, vars isa Int ? [vars] : vars)
    Ym = _to_colmajor(Y)
    Δt_delta = prop.Δt .∈ Ref(prop.delta.Δt)
    Δt_value = prop.Δt .∈ Ref(prop.value.Δt)
    vars_delta = intersect(prop.delta.vars, sel)
    sel_d_idx = [findfirst(==(v), prop.delta.vars) for v in vars_delta]
    𝒩_delta = _data_normals(prop.delta.inner, fp.zs[:, Δt_delta], sel_d_idx) .+
        Ym[vars_delta, Δt_delta]
    vars_value = intersect(prop.value.vars, sel)
    sel_v_idx = [findfirst(==(v), prop.value.vars) for v in vars_value]
    𝒩_value = _data_normals(prop.value.inner, fp.zs[:, Δt_value], sel_v_idx)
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
    fp::FiniteDataPropagator{<:Any, <:Any, <:Any, <:Any, <:JointExtendedDataPropagator},
    Y = nothing; kwargs...
) = rand(Random.default_rng(), fp, Y; kwargs...)

# ExtendedDataPropagator: delegates to inner
Base.rand(
    rng::Random.AbstractRNG,
    fp::FiniteDataPropagator{T, P, D, K, <:ExtendedDataPropagator{T, <:PropMode, P, D, K}},
    Y::Union{Nothing, _Input} = nothing;
    kwargs...
) where {T, P, D, K} =
    rand(rng, FiniteDataPropagator(fp.prop.inner, fp.zs), Y; kwargs...)
Base.rand(
    fp::FiniteDataPropagator{<:Any, <:Any, <:Any, <:Any, <:ExtendedDataPropagator},
    Y = nothing; kwargs...
) = rand(Random.default_rng(), fp, Y; kwargs...)


#===============================================#
#= FinitePhasePropagator statistics            =#
#===============================================#

"""
    rand([rng,] fp::FinitePhasePropagator; vars, aggregator) -> StateSpaceSet

Sample the next phase-space coordinate. Returns a 1-point `StateSpaceSet` of
dimension `length(vars)` (default: all `P` phase dimensions).
"""
function Base.rand(
        rng::Random.AbstractRNG,
        fp::FinitePhasePropagator{T, P, K, <:PhasePropagator{T, <:PropMode, P, K}};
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
    fp::FinitePhasePropagator{<:Any, <:Any, <:Any, <:PhasePropagator};
    kwargs...
) = rand(Random.default_rng(), fp; kwargs...)

function Statistics.mean(
        fp::FinitePhasePropagator{T, P, K, <:PhasePropagator{T, <:PropMode, P, K}};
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
        fp::FinitePhasePropagator{T, P, K, <:PhasePropagator{T, <:PropMode, P, K}};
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
        fp::FinitePhasePropagator{T, P, K, <:PhasePropagator{T, <:PropMode, P, K}};
        vars::Union{Int, AbstractVector{Int}} = 1:P,
    ) where {T, P, K}
    v = var(fp; vars)
    return StateSpaceSet(sqrt.(Matrix(v)); warn = false)
end

function StatsBase.mean_and_var(
        fp::FinitePhasePropagator{T, P, K, <:PhasePropagator{T, <:PropMode, P, K}};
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
        fp::FinitePhasePropagator{T, P, K, <:PhasePropagator{T, <:PropMode, P, K}};
        vars::Union{Int, AbstractVector{Int}} = 1:P,
    ) where {T, P, K}
    μ, σ² = mean_and_var(fp; vars)
    return μ, StateSpaceSet(sqrt.(Matrix(σ²)); warn = false)
end

function Base.rand(
        rng::Random.AbstractRNG,
        fp::FinitePhasePropagator{T, P, K, <:JointPhasePropagator{T, P, K}};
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
    fp::FinitePhasePropagator{<:Any, <:Any, <:Any, <:JointPhasePropagator};
    kwargs...
) = rand(Random.default_rng(), fp; kwargs...)

function Statistics.mean(
        fp::FinitePhasePropagator{T, P, K, <:JointPhasePropagator{T, P, K}};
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
        fp::FinitePhasePropagator{T, P, K, <:JointPhasePropagator{T, P, K}};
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
