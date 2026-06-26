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

_propmode(::DataPropagator{T, M}) where {T, M} = M
_propmode(::PhasePropagator{T, M}) where {T, M} = M
_propmode(::PCAPropagator{T, M}) where {T, M} = M
_propmode(::PCAPhasePropagator{T, M}) where {T, M} = M


## Internal helpers: build Normal matrices ##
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


## Helper: resolve variable selection ##

function _resolve_sel(prop_vars::Vector{Int}, vars::Union{Int, AbstractVector{Int}})
    vars_vec = vars isa Int ? [vars] : vars
    sel = intersect(prop_vars, vars_vec)
    sel_idx = [findfirst(==(v), prop_vars) for v in sel]
    return sel, sel_idx
end


## FiniteDataPropagator — single-mode variants ##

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
            <:DataPropagator{T, <:PropMode, P, D, K},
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
    fp::FiniteDataPropagator{<:Any, <:Any, <:Any, <:Any, <:DataPropagator},
    y = nothing; kwargs...
) = rand(Random.default_rng(), fp, y; kwargs...)

"""
    mean(fp::FiniteDataPropagator{…, ValueMode, …}; vars) -> StateSpaceSet
    mean(fp::FiniteDataPropagator{…, DeltaMode, …}, y; vars) -> StateSpaceSet

Moment-matched mean across time lags. DeltaMode requires `y` (the current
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


## FiniteDataPropagator — Joint and JointExtended variants ##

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


## FinitePhasePropagator statistics ##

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


## FiniteDataPropagator — PCAPropagator ##

# Reconstruct from a single lag k (for mixture aggregator — shared lag ensures correlated sample).
function _pca_reconstruct(
        rng::Random.AbstractRNG,
        prop::PCAPropagator{T},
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
        prop::PCAPropagator{T},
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

function Base.rand(
        rng::Random.AbstractRNG,
        fp::FiniteDataPropagator{T, P, D, K, <:PCAPropagator},
        y::Union{Nothing, _Input} = nothing;
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
        aggregator::Function = mixture,
    ) where {T, P, D, K}
    prop = fp.prop
    M = _propmode(prop)
    M === DeltaMode && isnothing(y) && throw(
        ArgumentError("DeltaMode rand requires y (the current data history)")
    )
    R = size(prop.inner_pca)[2]
    𝒩_pca = _data_normals(prop.inner_pca, fp.zs, collect(1:R))   # R × K Normals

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

    if isnothing(prop.inner_indep)
        out = y_pca
    else
        fp_indep = FiniteDataPropagator(prop.inner_indep, fp.zs)
        y_ind_sss = rand(rng, fp_indep, y; aggregator = aggregator)
        y_ind = Vector{T}(y_ind_sss[1])
        out = _pca_assemble(y_pca, prop.vars_pca, y_ind, prop.vars_indep, prop.vars)
    end
    sel, _ = _resolve_sel(prop.vars, vars)
    sel_idx = [findfirst(==(v), prop.vars) for v in sel]
    return StateSpaceSet(reshape(out[sel_idx], 1, length(sel)); warn = false)
end
Base.rand(
    fp::FiniteDataPropagator{<:Any, <:Any, <:Any, <:Any, <:PCAPropagator},
    y = nothing; kwargs...
) = rand(Random.default_rng(), fp, y; kwargs...)

function Statistics.mean(
        fp::FiniteDataPropagator{T, P, D, K, <:PCAPropagator};
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    _propmode(fp.prop) === ValueMode || throw(
        ArgumentError("mean without Y requires ValueMode; call mean(fp, y) for DeltaMode")
    )
    prop = fp.prop
    R = size(prop.inner_pca)[2]
    𝒩_pca = _data_normals(prop.inner_pca, fp.zs, collect(1:R))
    μ_C = [mean(mean.(view(𝒩_pca, r, :))) for r in 1:R]
    μ_C_all = vcat(μ_C, zeros(T, length(prop.λ_res)))
    y_pca = (prop.W_full * μ_C_all) .* prop.std_target.scale .+ prop.std_target.mean

    if isnothing(prop.inner_indep)
        out = y_pca
    else
        fp_indep = FiniteDataPropagator(prop.inner_indep, fp.zs)
        μ_ind = Vector{T}(mean(fp_indep)[1])
        out = _pca_assemble(y_pca, prop.vars_pca, μ_ind, prop.vars_indep, prop.vars)
    end
    sel, _ = _resolve_sel(prop.vars, vars)
    sel_idx = [findfirst(==(v), prop.vars) for v in sel]
    return StateSpaceSet(reshape(T.(out[sel_idx]), 1, length(sel)); warn = false)
end

function Statistics.mean(
        fp::FiniteDataPropagator{T, P, D, K, <:PCAPropagator},
        y::_Input;
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    prop = fp.prop
    R = size(prop.inner_pca)[2]
    𝒩_pca = _data_normals(prop.inner_pca, fp.zs, collect(1:R))
    μ_C = [mean(mean.(view(𝒩_pca, r, :))) for r in 1:R]
    μ_C_all = vcat(μ_C, zeros(T, length(prop.λ_res)))
    y_pca = (prop.W_full * μ_C_all) .* prop.std_target.scale .+ prop.std_target.mean
    if _propmode(prop) === DeltaMode
        Y = _to_colmajor(y)
        y_pca .+= vec(mean(Y[prop.vars_pca, :]; dims = 2))
    end

    if isnothing(prop.inner_indep)
        out = y_pca
    else
        fp_indep = FiniteDataPropagator(prop.inner_indep, fp.zs)
        μ_ind = Vector{T}(_propmode(prop) === DeltaMode ? mean(fp_indep, y)[1] : mean(fp_indep)[1])
        out = _pca_assemble(y_pca, prop.vars_pca, μ_ind, prop.vars_indep, prop.vars)
    end
    sel, _ = _resolve_sel(prop.vars, vars)
    sel_idx = [findfirst(==(v), prop.vars) for v in sel]
    return StateSpaceSet(reshape(T.(out[sel_idx]), 1, length(sel)); warn = false)
end

function Statistics.var(
        fp::FiniteDataPropagator{T, P, D, K, <:PCAPropagator};
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    prop = fp.prop
    R = size(prop.inner_pca)[2]
    𝒩_pca = _data_normals(prop.inner_pca, fp.zs, collect(1:R))
    σ2_C = Vector{T}(undef, R)
    @inbounds for r in 1:R
        row = view(𝒩_pca, r, :); μs = mean.(row); μ̄ = mean(μs)
        σ2_C[r] = mean(var.(row)) + mean((μs .- μ̄) .^ 2)
    end
    σ2_ỹ = (prop.W_full .^ 2) * vcat(σ2_C, prop.λ_res)
    σ2_y_pca = σ2_ỹ .* prop.std_target.scale .^ 2

    if isnothing(prop.inner_indep)
        out = σ2_y_pca
    else
        fp_indep = FiniteDataPropagator(prop.inner_indep, fp.zs)
        v_ind = Vector{T}(var(fp_indep)[1])
        out = _pca_assemble(σ2_y_pca, prop.vars_pca, v_ind, prop.vars_indep, prop.vars)
    end
    sel, _ = _resolve_sel(prop.vars, vars)
    sel_idx = [findfirst(==(v), prop.vars) for v in sel]
    return StateSpaceSet(reshape(out[sel_idx], 1, length(sel)); warn = false)
end

function Statistics.std(
        fp::FiniteDataPropagator{T, P, D, K, <:PCAPropagator};
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    return StateSpaceSet(sqrt.(Matrix(var(fp; vars))); warn = false)
end

function StatsBase.mean_and_var(
        fp::FiniteDataPropagator{T, P, D, K, <:PCAPropagator};
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    return mean(fp; vars), var(fp; vars)
end

function StatsBase.mean_and_var(
        fp::FiniteDataPropagator{T, P, D, K, <:PCAPropagator},
        y::_Input;
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    return mean(fp, y; vars), var(fp; vars)
end

function StatsBase.mean_and_std(
        fp::FiniteDataPropagator{T, P, D, K, <:PCAPropagator};
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    μ, σ2 = mean_and_var(fp; vars)
    return μ, StateSpaceSet(sqrt.(Matrix(σ2)); warn = false)
end

function StatsBase.mean_and_std(
        fp::FiniteDataPropagator{T, P, D, K, <:PCAPropagator},
        y::_Input;
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    μ, σ2 = mean_and_var(fp, y; vars)
    return μ, StateSpaceSet(sqrt.(Matrix(σ2)); warn = false)
end


## FiniteDataPropagator — JointPCAPropagator ##

function Base.rand(
        rng::Random.AbstractRNG,
        fp::FiniteDataPropagator{T, P, D, K, <:JointPCAPropagator},
        y::Union{Nothing, _Input} = nothing;
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
        aggregator::Function = mixture,
    ) where {T, P, D, K}
    isnothing(y) && throw(ArgumentError("JointPCAPropagator rand requires Y"))
    prop = fp.prop
    Y = _to_colmajor(y)
    Δt_val = prop.Δt .∈ Ref(prop.val_prop.Δt)
    Δt_del = prop.Δt .∈ Ref(prop.del_prop.Δt)
    Kv = sum(Δt_val); Kd = sum(Δt_del)
    Rv = size(prop.val_prop.inner_pca)[2]; Rd = size(prop.del_prop.inner_pca)[2]
    𝒩_val = _data_normals(prop.val_prop.inner_pca, fp.zs[:, Δt_val], collect(1:Rv))
    𝒩_del = _data_normals(prop.del_prop.inner_pca, fp.zs[:, Δt_del], collect(1:Rd))

    if aggregator === mixture
        idx = rand(rng, 1:Kv + Kd)
        if idx ≤ Kv
            y_pca = _pca_reconstruct(rng, prop.val_prop, 𝒩_val, idx)
        else
            y_pca = _pca_reconstruct(rng, prop.del_prop, 𝒩_del, idx - Kv)
            k_y = size(Y, 2) == 1 ? 1 : idx - Kv
            y_pca .+= Y[prop.vars_pca, k_y]
        end
    else
        y_v = _pca_reconstruct_agg(rng, prop.val_prop, 𝒩_val, aggregator)
        y_d = _pca_reconstruct_agg(rng, prop.del_prop, 𝒩_del, aggregator)
        y_d .+= vec(mean(Y[prop.vars_pca, :]; dims = 2))
        y_pca = (y_v .+ y_d) ./ 2
    end

    if isnothing(prop.inner_indep)
        out = y_pca
    else
        fp_indep = FiniteDataPropagator(prop.inner_indep, fp.zs)
        y_ind = Vector{T}(rand(rng, fp_indep, y; aggregator = aggregator)[1])
        out = _pca_assemble(y_pca, prop.vars_pca, y_ind, prop.vars_indep, prop.vars)
    end
    sel, _ = _resolve_sel(prop.vars, vars)
    sel_idx = [findfirst(==(v), prop.vars) for v in sel]
    return StateSpaceSet(reshape(out[sel_idx], 1, length(sel)); warn = false)
end
Base.rand(
    fp::FiniteDataPropagator{<:Any, <:Any, <:Any, <:Any, <:JointPCAPropagator},
    y = nothing; kwargs...
) = rand(Random.default_rng(), fp, y; kwargs...)

function Statistics.mean(
        fp::FiniteDataPropagator{T, P, D, K, <:JointPCAPropagator},
        y::_Input;
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    prop = fp.prop
    Y = _to_colmajor(y)
    Δt_val = prop.Δt .∈ Ref(prop.val_prop.Δt)
    Δt_del = prop.Δt .∈ Ref(prop.del_prop.Δt)
    Rv = size(prop.val_prop.inner_pca)[2]; Rd = size(prop.del_prop.inner_pca)[2]
    𝒩_val = _data_normals(prop.val_prop.inner_pca, fp.zs[:, Δt_val], collect(1:Rv))
    𝒩_del = _data_normals(prop.del_prop.inner_pca, fp.zs[:, Δt_del], collect(1:Rd))
    μ_Cv = vcat([mean(mean.(view(𝒩_val, r, :))) for r in 1:Rv], zeros(T, length(prop.val_prop.λ_res)))
    μ_Cd = vcat([mean(mean.(view(𝒩_del, r, :))) for r in 1:Rd], zeros(T, length(prop.del_prop.λ_res)))
    μ_val = (prop.val_prop.W_full * μ_Cv) .* prop.val_prop.std_target.scale .+ prop.val_prop.std_target.mean
    μ_del = (prop.del_prop.W_full * μ_Cd) .* prop.del_prop.std_target.scale .+ prop.del_prop.std_target.mean
    μ_del .+= vec(mean(Y[prop.vars_pca, :]; dims = 2))
    y_pca = (μ_val .+ μ_del) ./ 2

    if isnothing(prop.inner_indep)
        out = y_pca
    else
        fp_indep = FiniteDataPropagator(prop.inner_indep, fp.zs)
        μ_ind = Vector{T}(mean(fp_indep, y)[1])
        out = _pca_assemble(y_pca, prop.vars_pca, μ_ind, prop.vars_indep, prop.vars)
    end
    sel, _ = _resolve_sel(prop.vars, vars)
    sel_idx = [findfirst(==(v), prop.vars) for v in sel]
    return StateSpaceSet(reshape(T.(out[sel_idx]), 1, length(sel)); warn = false)
end

function Statistics.var(
        fp::FiniteDataPropagator{T, P, D, K, <:JointPCAPropagator};
        vars::Union{Int, AbstractVector{Int}} = fp.prop.vars,
    ) where {T, P, D, K}
    prop = fp.prop
    Δt_val = prop.Δt .∈ Ref(prop.val_prop.Δt)
    Δt_del = prop.Δt .∈ Ref(prop.del_prop.Δt)
    Rv = size(prop.val_prop.inner_pca)[2]; Rd = size(prop.del_prop.inner_pca)[2]
    𝒩_val = _data_normals(prop.val_prop.inner_pca, fp.zs[:, Δt_val], collect(1:Rv))
    𝒩_del = _data_normals(prop.del_prop.inner_pca, fp.zs[:, Δt_del], collect(1:Rd))
    σ2_Cv = [begin row = view(𝒩_val, r, :); μs = mean.(row); μ̄ = mean(μs)
                mean(var.(row)) + mean((μs .- μ̄) .^ 2) end for r in 1:Rv]
    σ2_Cd = [begin row = view(𝒩_del, r, :); μs = mean.(row); μ̄ = mean(μs)
                mean(var.(row)) + mean((μs .- μ̄) .^ 2) end for r in 1:Rd]
    σ2_val = ((prop.val_prop.W_full .^ 2) * vcat(σ2_Cv, prop.val_prop.λ_res)) .* prop.val_prop.std_target.scale .^ 2
    σ2_del = ((prop.del_prop.W_full .^ 2) * vcat(σ2_Cd, prop.del_prop.λ_res)) .* prop.del_prop.std_target.scale .^ 2
    σ2_y_pca = (σ2_val .+ σ2_del) ./ 2

    if isnothing(prop.inner_indep)
        out = σ2_y_pca
    else
        fp_indep = FiniteDataPropagator(prop.inner_indep, fp.zs)
        v_ind = Vector{T}(var(fp_indep)[1])
        out = _pca_assemble(σ2_y_pca, prop.vars_pca, v_ind, prop.vars_indep, prop.vars)
    end
    sel, _ = _resolve_sel(prop.vars, vars)
    sel_idx = [findfirst(==(v), prop.vars) for v in sel]
    return StateSpaceSet(reshape(out[sel_idx], 1, length(sel)); warn = false)
end


## FinitePhasePropagator — PCAPhasePropagator ##

function _pca_phase_reconstruct(
        rng::Random.AbstractRNG,
        prop::PCAPhasePropagator{T},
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
        prop::PCAPhasePropagator{T},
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
        fp::FinitePhasePropagator{T, P, K, <:PCAPhasePropagator};
        vars::Union{Int, AbstractVector{Int}} = 1:P,
        aggregator::Function = mixture,
    ) where {T, P, K}
    prop = fp.prop
    R = size(prop.inner)[2]
    𝒩_inner = _data_normals(prop.inner, fp.zs, collect(1:R))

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
    fp::FinitePhasePropagator{<:Any, <:Any, <:Any, <:PCAPhasePropagator};
    kwargs...
) = rand(Random.default_rng(), fp; kwargs...)

function Statistics.mean(
        fp::FinitePhasePropagator{T, P, K, <:PCAPhasePropagator};
        vars::Union{Int, AbstractVector{Int}} = 1:P,
    ) where {T, P, K}
    prop = fp.prop
    R = size(prop.inner)[2]
    𝒩_inner = _data_normals(prop.inner, fp.zs, collect(1:R))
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
        fp::FinitePhasePropagator{T, P, K, <:PCAPhasePropagator};
        vars::Union{Int, AbstractVector{Int}} = 1:P,
    ) where {T, P, K}
    prop = fp.prop
    R = size(prop.inner)[2]
    𝒩_inner = _data_normals(prop.inner, fp.zs, collect(1:R))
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
        fp::FinitePhasePropagator{T, P, K, <:PCAPhasePropagator};
        vars::Union{Int, AbstractVector{Int}} = 1:P,
    ) where {T, P, K}
    return StateSpaceSet(sqrt.(Matrix(var(fp; vars))); warn = false)
end

function StatsBase.mean_and_var(
        fp::FinitePhasePropagator{T, P, K, <:PCAPhasePropagator};
        vars::Union{Int, AbstractVector{Int}} = 1:P,
    ) where {T, P, K}
    return mean(fp; vars), var(fp; vars)
end

function StatsBase.mean_and_std(
        fp::FinitePhasePropagator{T, P, K, <:PCAPhasePropagator};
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
    Δt_val = prop.Δt .∈ Ref(prop.val_prop.Δt)
    Δt_del = prop.Δt .∈ Ref(prop.del_prop.Δt)
    Kv = sum(Δt_val); Kd = sum(Δt_del)
    Rv = size(prop.val_prop.inner)[2]; Rd = size(prop.del_prop.inner)[2]
    𝒩_val = _data_normals(prop.val_prop.inner, fp.zs[:, Δt_val], collect(1:Rv))
    𝒩_del = _data_normals(prop.del_prop.inner, fp.zs[:, Δt_del], collect(1:Rd))

    if aggregator === mixture
        idx = rand(rng, 1:Kv + Kd)
        if idx ≤ Kv
            z_next = _pca_phase_reconstruct(rng, prop.val_prop, 𝒩_val, idx)
        else
            z_next = _pca_phase_reconstruct(rng, prop.del_prop, 𝒩_del, idx - Kv)
            z_next .+= vec(mean(fp.zs[:, Δt_del]; dims = 2))
        end
    else
        z_v = _pca_phase_reconstruct_agg(rng, prop.val_prop, 𝒩_val, aggregator)
        z_d = _pca_phase_reconstruct_agg(rng, prop.del_prop, 𝒩_del, aggregator)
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
    Δt_val = prop.Δt .∈ Ref(prop.val_prop.Δt)
    Δt_del = prop.Δt .∈ Ref(prop.del_prop.Δt)
    Rv = size(prop.val_prop.inner)[2]; Rd = size(prop.del_prop.inner)[2]
    𝒩_val = _data_normals(prop.val_prop.inner, fp.zs[:, Δt_val], collect(1:Rv))
    𝒩_del = _data_normals(prop.del_prop.inner, fp.zs[:, Δt_del], collect(1:Rd))
    μ_Cv = vcat([mean(mean.(view(𝒩_val, r, :))) for r in 1:Rv], zeros(T, length(prop.val_prop.λ_res)))
    μ_Cd = vcat([mean(mean.(view(𝒩_del, r, :))) for r in 1:Rd], zeros(T, length(prop.del_prop.λ_res)))
    μ_val = (prop.val_prop.W_full * μ_Cv) .* prop.val_prop.std_target.scale .+ prop.val_prop.std_target.mean
    μ_del = (prop.del_prop.W_full * μ_Cd) .* prop.del_prop.std_target.scale .+ prop.del_prop.std_target.mean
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
    Δt_val = prop.Δt .∈ Ref(prop.val_prop.Δt)
    Δt_del = prop.Δt .∈ Ref(prop.del_prop.Δt)
    Rv = size(prop.val_prop.inner)[2]; Rd = size(prop.del_prop.inner)[2]
    𝒩_val = _data_normals(prop.val_prop.inner, fp.zs[:, Δt_val], collect(1:Rv))
    𝒩_del = _data_normals(prop.del_prop.inner, fp.zs[:, Δt_del], collect(1:Rd))
    σ2_Cv = [begin row = view(𝒩_val, r, :); μs = mean.(row); μ̄ = mean(μs)
                mean(var.(row)) + mean((μs .- μ̄) .^ 2) end for r in 1:Rv]
    σ2_Cd = [begin row = view(𝒩_del, r, :); μs = mean.(row); μ̄ = mean(μs)
                mean(var.(row)) + mean((μs .- μ̄) .^ 2) end for r in 1:Rd]
    σ2_val = ((prop.val_prop.W_full .^ 2) * vcat(σ2_Cv, prop.val_prop.λ_res)) .* prop.val_prop.std_target.scale .^ 2
    σ2_del = ((prop.del_prop.W_full .^ 2) * vcat(σ2_Cd, prop.del_prop.λ_res)) .* prop.del_prop.std_target.scale .^ 2
    σ2_z = (σ2_val .+ σ2_del) ./ 2
    sel = vars isa Int ? (vars:vars) : vars
    return StateSpaceSet(reshape(σ2_z[sel], 1, length(sel)); warn = false)
end
