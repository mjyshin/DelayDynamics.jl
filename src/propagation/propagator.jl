## PropMode ##

"""
    PropMode

Singleton-trait supertype selecting the *rollout rule* of a [`Propagator`](@ref),
passed as `prop_mode=…` to the [`Propagator`](@ref) constructors. Concrete subtypes:

- [`DeltaMode`](@ref): `x' = x + f(x)` — the propagator GPs model increments.
- [`ValueMode`](@ref): `x' = f(x)`     — the propagator GPs model raw values.
- [`JointMode`](@ref): fit both a delta and a value propagator (the default).
"""
abstract type PropMode end
struct DeltaMode <: PropMode end
struct ValueMode <: PropMode end
struct JointMode <: PropMode end


## Propagator ##

abstract type Propagator{T <: AbstractFloat, P, K} end

"""
    AbstractDataPropagator{T, P, D, K} <: Propagator{T, P, K}

Common supertype for all data propagators.
"""
abstract type AbstractDataPropagator{T <: AbstractFloat, P, D, K} <: Propagator{T, P, K} end

"""
    AbstractPhasePropagator{T, P, K} <: Propagator{T, P, K}

Phase-side analogue of [`AbstractDataPropagator`](@ref).
"""
abstract type AbstractPhasePropagator{T <: AbstractFloat, P, K} <: Propagator{T, P, K} end


## Data propagators ##

"""
    DataDeltaPropagator{T, P, D, K, GI, GP} <: AbstractDataPropagator{T, P, D, K}

Propagates `D` data variables forward via `K` GPs per lag in delta (increment) mode.
`gps_indep` is a length-K `Vector{GI}` of independent MO/SO GPs for `vars_indep`,
or `nothing` when all variables are correlated. `gps_corr` is a length-K `Vector{GP}`
of correlated MO GPs for `vars_corr`, or `nothing` when all variables use independent GPs.
"""
struct DataDeltaPropagator{
        T <: AbstractFloat, P, D, K,
        GI <: GaussianProcess{T},
        GP <: GaussianProcess{T},
    } <: AbstractDataPropagator{T, P, D, K}
    gps_indep::Union{Nothing, Vector{GI}}
    gps_corr::Union{Nothing, Vector{GP}}
    vars_indep::Vector{Int}
    vars_corr::Vector{Int}
    vars::Vector{Int}
    Δt::Vector{Int}

    function DataDeltaPropagator{T, P, D, K, GI, GP}(
            gps_indep::Union{Nothing, Vector{GI}},
            gps_corr::Union{Nothing, Vector{GP}},
            vars_indep::AbstractVector{Int}, vars_corr::AbstractVector{Int},
            vars::AbstractVector{Int}, Δt::AbstractVector{Int},
        ) where {T, P, D, K, GI, GP}
        (isnothing(gps_indep) && isnothing(gps_corr)) &&
            throw(ArgumentError("At least one of gps_indep, gps_corr must be non-nothing"))
        if !isnothing(gps_indep)
            length(gps_indep) == K ||
                throw(DimensionMismatch("Expected $K gps_indep, got $(length(gps_indep))"))
        end
        if !isnothing(gps_corr)
            length(gps_corr) == K ||
                throw(DimensionMismatch("Expected $K gps_corr, got $(length(gps_corr))"))
        end
        _check_propagator_vars(vars, D)
        _check_propagator_Δt(Δt, K)
        isempty(intersect(vars_indep, vars_corr)) ||
            throw(ArgumentError("vars_indep and vars_corr must be disjoint"))
        return new{T, P, D, K, GI, GP}(
            gps_indep, gps_corr,
            Vector{Int}(vars_indep), Vector{Int}(vars_corr),
            Vector{Int}(vars), Vector{Int}(Δt),
        )
    end
end

function DataDeltaPropagator(
        gps_indep::Union{Nothing, Vector{<:GaussianProcess}},
        gps_corr::Union{Nothing, Vector{<:GaussianProcess}},
        vars_indep::AbstractVector{Int}, vars_corr::AbstractVector{Int},
        Δt::AbstractVector{Int},
    )
    (isnothing(gps_indep) && isnothing(gps_corr)) &&
        throw(ArgumentError("At least one of gps_indep, gps_corr must be non-nothing"))
    ref_gp = isnothing(gps_indep) ? first(gps_corr) : first(gps_indep)
    T = eltype(ref_gp); P = indim(ref_gp); K = length(Δt)
    vars = sort(union(vars_indep, vars_corr)); D = length(vars)
    GI = isnothing(gps_indep) ? typeof(ref_gp) : eltype(gps_indep)
    GP = isnothing(gps_corr)   ? typeof(ref_gp) : eltype(gps_corr)
    DataDeltaPropagator{T, P, D, K, GI, GP}(gps_indep, gps_corr, vars_indep, vars_corr, vars, Δt)
end


"""
    DataValuePropagator{T, P, D, K, GI, GP} <: AbstractDataPropagator{T, P, D, K}

Value-mode analogue of [`DataDeltaPropagator`](@ref): GPs predict `yᵢ(t+Δtₖ)` directly.
"""
struct DataValuePropagator{
        T <: AbstractFloat, P, D, K,
        GI <: GaussianProcess{T},
        GP <: GaussianProcess{T},
    } <: AbstractDataPropagator{T, P, D, K}
    gps_indep::Union{Nothing, Vector{GI}}
    gps_corr::Union{Nothing, Vector{GP}}
    vars_indep::Vector{Int}
    vars_corr::Vector{Int}
    vars::Vector{Int}
    Δt::Vector{Int}

    function DataValuePropagator{T, P, D, K, GI, GP}(
            gps_indep::Union{Nothing, Vector{GI}},
            gps_corr::Union{Nothing, Vector{GP}},
            vars_indep::AbstractVector{Int}, vars_corr::AbstractVector{Int},
            vars::AbstractVector{Int}, Δt::AbstractVector{Int},
        ) where {T, P, D, K, GI, GP}
        (isnothing(gps_indep) && isnothing(gps_corr)) &&
            throw(ArgumentError("At least one of gps_indep, gps_corr must be non-nothing"))
        if !isnothing(gps_indep)
            length(gps_indep) == K ||
                throw(DimensionMismatch("Expected $K gps_indep, got $(length(gps_indep))"))
        end
        if !isnothing(gps_corr)
            length(gps_corr) == K ||
                throw(DimensionMismatch("Expected $K gps_corr, got $(length(gps_corr))"))
        end
        _check_propagator_vars(vars, D)
        _check_propagator_Δt(Δt, K)
        isempty(intersect(vars_indep, vars_corr)) ||
            throw(ArgumentError("vars_indep and vars_corr must be disjoint"))
        return new{T, P, D, K, GI, GP}(
            gps_indep, gps_corr,
            Vector{Int}(vars_indep), Vector{Int}(vars_corr),
            Vector{Int}(vars), Vector{Int}(Δt),
        )
    end
end

function DataValuePropagator(
        gps_indep::Union{Nothing, Vector{<:GaussianProcess}},
        gps_corr::Union{Nothing, Vector{<:GaussianProcess}},
        vars_indep::AbstractVector{Int}, vars_corr::AbstractVector{Int},
        Δt::AbstractVector{Int},
    )
    (isnothing(gps_indep) && isnothing(gps_corr)) &&
        throw(ArgumentError("At least one of gps_indep, gps_corr must be non-nothing"))
    ref_gp = isnothing(gps_indep) ? first(gps_corr) : first(gps_indep)
    T = eltype(ref_gp); P = indim(ref_gp); K = length(Δt)
    vars = sort(union(vars_indep, vars_corr)); D = length(vars)
    GI = isnothing(gps_indep) ? typeof(ref_gp) : eltype(gps_indep)
    GP = isnothing(gps_corr)   ? typeof(ref_gp) : eltype(gps_corr)
    DataValuePropagator{T, P, D, K, GI, GP}(gps_indep, gps_corr, vars_indep, vars_corr, vars, Δt)
end


## Joint data propagator ##

"""
    JointDataPropagator{T, P, D, K}

Pair of [`DataDeltaPropagator`](@ref) + [`DataValuePropagator`](@ref).
"""
struct JointDataPropagator{T <: AbstractFloat, P, D, K} <: AbstractDataPropagator{T, P, D, K}
    delta::DataDeltaPropagator{T, P}
    value::DataValuePropagator{T, P}
    vars::Vector{Int}
    Δt::Vector{Int}

    function JointDataPropagator(
            delta::DataDeltaPropagator{T, P},
            value::DataValuePropagator{T, P},
            vars::AbstractVector{Int},
            Δt::AbstractVector{Int},
        ) where {T, P}
        D = length(vars)
        K = length(Δt)
        vars == sort(union(delta.vars, value.vars)) ||
            throw(ArgumentError("Invalid joint propagator vars."))
        Δt == sort(union(delta.Δt, value.Δt)) ||
            throw(ArgumentError("Invalid joint propagator time lags."))
        return new{T, P, D, K}(delta, value, Vector{Int}(vars), Vector{Int}(Δt))
    end
end

JointDataPropagator(delta::DataDeltaPropagator, value::DataValuePropagator) =
    JointDataPropagator(
        delta, value,
        sort(union(delta.vars, value.vars)),
        sort(union(delta.Δt, value.Δt)),
    )


## Extended data propagators ##

"""
    ExtendedDataDeltaPropagator{T, Pe, Do, K}

Wrapper around a [`DataDeltaPropagator`](@ref) trained on extended phase input
`vcat(Y_std, Z)` (size `Pe = Di + P`). Always uses independent GPs. `std` is the
propagator's own `ZScoreTransform`, fit on its own `y` — it (not the `Embedding`) owns the
standardization used to build `Y_std` at both training and rollout time, so this type
carries no dependency on any `Embedding`/`Encoder`.
"""
struct ExtendedDataDeltaPropagator{T <: AbstractFloat, Pe, Do, K} <: AbstractDataPropagator{T, Pe, Do, K}
    prop::DataDeltaPropagator{T, Pe, Do, K}
    std::ZScoreTransform{T, Vector{T}}
end

"""
    ExtendedDataValuePropagator{T, Pe, Do, K}

Value-mode analogue of [`ExtendedDataDeltaPropagator`](@ref).
"""
struct ExtendedDataValuePropagator{T <: AbstractFloat, Pe, Do, K} <: AbstractDataPropagator{T, Pe, Do, K}
    prop::DataValuePropagator{T, Pe, Do, K}
    std::ZScoreTransform{T, Vector{T}}
end

Base.getproperty(p::ExtendedDataDeltaPropagator, s::Symbol) =
    s === :prop || s === :std ? getfield(p, s) : getproperty(getfield(p, :prop), s)
Base.getproperty(p::ExtendedDataValuePropagator, s::Symbol) =
    s === :prop || s === :std ? getfield(p, s) : getproperty(getfield(p, :prop), s)

"""
    _input_std(p) -> ZScoreTransform

The propagator-owned z-score transform used to build an extended propagator's `Y_std`
input block, at both training and rollout time. Delegates through
[`JointExtendedDataPropagator`](@ref) (`delta`/`value` always share the same fitted
instance) and [`TransformedDataPropagator`](@ref).
"""
_input_std(p::ExtendedDataDeltaPropagator) = p.std
_input_std(p::ExtendedDataValuePropagator) = p.std


## Joint extended data propagator ##

struct JointExtendedDataPropagator{T <: AbstractFloat, Pe, Do, K} <: AbstractDataPropagator{T, Pe, Do, K}
    delta::ExtendedDataDeltaPropagator{T, Pe}
    value::ExtendedDataValuePropagator{T, Pe}
    vars::Vector{Int}
    Δt::Vector{Int}

    function JointExtendedDataPropagator(
            delta::ExtendedDataDeltaPropagator{T, Pe},
            value::ExtendedDataValuePropagator{T, Pe},
            vars::AbstractVector{Int},
            Δt::AbstractVector{Int},
        ) where {T, Pe}
        Do = length(vars); K = length(Δt)
        vars == sort(union(delta.vars, value.vars)) ||
            throw(ArgumentError("Invalid joint extended propagator vars."))
        Δt == sort(union(delta.Δt, value.Δt)) ||
            throw(ArgumentError("Invalid joint extended propagator time lags."))
        return new{T, Pe, Do, K}(delta, value, Vector{Int}(vars), Vector{Int}(Δt))
    end
end

JointExtendedDataPropagator(delta::ExtendedDataDeltaPropagator, value::ExtendedDataValuePropagator) =
    JointExtendedDataPropagator(
        delta, value,
        sort(union(delta.vars, value.vars)),
        sort(union(delta.Δt, value.Δt)),
    )

_input_std(p::JointExtendedDataPropagator) = p.delta.std


## TransformedDataPropagator ##

"""
    TransformedDataPropagator{T, P, D, K, Prop} <: AbstractDataPropagator{T, P, D, K}

An [`AbstractDataPropagator`](@ref) fit against an `asinh`-warped target (`Propagator(...;
asinh=true)`). Generic over the wrapped propagator `Prop` — delta/value/joint, extended or
not — since it's a pure composition wrapper: `prop` is fit exactly as it would be without
`asinh`, just against `asinh(zscore(y))` instead of raw `y`. `std` carries what's needed to
invert predictions back to native `y` units. All fields other than `prop`/`std` delegate
transparently to the wrapped propagator.

Note the two different `.std`s in play when `Prop` is an extended type: `tp.std` here is
sized to `Prop`'s output `vars` (for inverting *target* predictions); `_input_std(tp)`
reaches past this wrapper into `tp.prop`'s own, differently-sized `.std` (the full-`Di`-row
transform used to build the *input* block — see [`_input_std`](@ref)). Same field name,
same underlying fit (one is a [`_slice_std`](@ref) of the other when both exist), different
scope — not the same lookup.
"""
struct TransformedDataPropagator{
        T <: AbstractFloat, P, D, K,
        Prop <: AbstractDataPropagator{T, P, D, K},
    } <: AbstractDataPropagator{T, P, D, K}
    prop::Prop
    std::ZScoreTransform{T, Vector{T}}
end

function Base.getproperty(tp::TransformedDataPropagator, s::Symbol)
    (s === :prop || s === :std) && return getfield(tp, s)
    return getproperty(getfield(tp, :prop), s)
end

Base.size(tp::TransformedDataPropagator) = size(tp.prop)

_input_std(p::TransformedDataPropagator) = _input_std(p.prop)

"""
    _input_asinh(p) -> Bool

Whether `p`'s extended input block (`_input_std`) is additionally `asinh`-warped. True
exactly when `p` is a [`TransformedDataPropagator`](@ref) wrapping an extended propagator:
for `extend_phase=true`, `asinh=true` warps the input block and the regression target from
the *same* fit (see `Propagator`'s `extend_phase` docs), so the wrapper's mere presence is
sufficient — no separate field is needed to track it.
"""
_input_asinh(::AbstractDataPropagator) = false
_input_asinh(::TransformedDataPropagator) = true

"""
    _apply_input_transform!(out, prop, src)

Standardize `src` (raw data) by `prop`'s own [`_input_std`](@ref), in place into `out`,
then `asinh` too if [`_input_asinh`](@ref)`(prop)` — exactly how an
`ExtendedData*Propagator`'s input block was built at training time, replayed identically
here for rollout (`ExtendedDataDynamics`, see `dynamics/problem.jl`). Matrix and vector
(single-timestep) forms mirror [`apply!`](@ref)/[`apply_step!`](@ref).
"""
function _apply_input_transform!(out::AbstractMatrix, prop::AbstractDataPropagator, src::AbstractMatrix)
    apply!(out, _input_std(prop), src)
    _input_asinh(prop) && (out .= asinh.(out))
    return out
end
function _apply_input_transform!(out::AbstractVector, prop::AbstractDataPropagator, src::AbstractVector)
    apply_step!(out, _input_std(prop), src)
    _input_asinh(prop) && (out .= asinh.(out))
    return out
end


## Phase propagators ##

"""
    PhaseDeltaPropagator{T, P, K, GI, GP} <: AbstractPhasePropagator{T, P, K}

Propagates phase-space coordinates via `K` GPs per lag in delta mode.
`gps_indep` is a length-K `Vector{GI}` of independent MO/SO GPs for `vars_indep`,
or `nothing`. `gps_corr` is a length-K `Vector{GP}` of correlated MO GPs for
`vars_corr`, or `nothing`. `vars_indep` and `vars_corr` partition `1:P`.
"""
struct PhaseDeltaPropagator{
        T <: AbstractFloat, P, K,
        GI <: GaussianProcess{T},
        GP <: GaussianProcess{T},
    } <: AbstractPhasePropagator{T, P, K}
    gps_indep::Union{Nothing, Vector{GI}}
    gps_corr::Union{Nothing, Vector{GP}}
    vars_indep::Vector{Int}
    vars_corr::Vector{Int}
    Δt::Vector{Int}

    function PhaseDeltaPropagator{T, P, K, GI, GP}(
            gps_indep::Union{Nothing, Vector{GI}},
            gps_corr::Union{Nothing, Vector{GP}},
            vars_indep::AbstractVector{Int}, vars_corr::AbstractVector{Int},
            Δt::AbstractVector{Int},
        ) where {T, P, K, GI, GP}
        (isnothing(gps_indep) && isnothing(gps_corr)) &&
            throw(ArgumentError("At least one of gps_indep, gps_corr must be non-nothing"))
        if !isnothing(gps_indep)
            length(gps_indep) == K ||
                throw(DimensionMismatch("Expected $K gps_indep, got $(length(gps_indep))"))
        end
        if !isnothing(gps_corr)
            length(gps_corr) == K ||
                throw(DimensionMismatch("Expected $K gps_corr, got $(length(gps_corr))"))
        end
        _check_propagator_Δt(Δt, K)
        return new{T, P, K, GI, GP}(
            gps_indep, gps_corr,
            Vector{Int}(vars_indep), Vector{Int}(vars_corr),
            Vector{Int}(Δt),
        )
    end
end

function PhaseDeltaPropagator(
        gps_indep::Union{Nothing, Vector{<:GaussianProcess}},
        gps_corr::Union{Nothing, Vector{<:GaussianProcess}},
        vars_indep::AbstractVector{Int}, vars_corr::AbstractVector{Int},
        Δt::AbstractVector{Int},
    )
    (isnothing(gps_indep) && isnothing(gps_corr)) &&
        throw(ArgumentError("At least one of gps_indep, gps_corr must be non-nothing"))
    ref_gp = isnothing(gps_indep) ? first(gps_corr) : first(gps_indep)
    T = eltype(ref_gp); P = indim(ref_gp); K = length(Δt)
    GI = isnothing(gps_indep) ? typeof(ref_gp) : eltype(gps_indep)
    GP = isnothing(gps_corr)   ? typeof(ref_gp) : eltype(gps_corr)
    PhaseDeltaPropagator{T, P, K, GI, GP}(gps_indep, gps_corr, vars_indep, vars_corr, Δt)
end

"""
    PhaseValuePropagator{T, P, K, GI, GP} <: AbstractPhasePropagator{T, P, K}

Value-mode analogue of [`PhaseDeltaPropagator`](@ref).
"""
struct PhaseValuePropagator{
        T <: AbstractFloat, P, K,
        GI <: GaussianProcess{T},
        GP <: GaussianProcess{T},
    } <: AbstractPhasePropagator{T, P, K}
    gps_indep::Union{Nothing, Vector{GI}}
    gps_corr::Union{Nothing, Vector{GP}}
    vars_indep::Vector{Int}
    vars_corr::Vector{Int}
    Δt::Vector{Int}

    function PhaseValuePropagator{T, P, K, GI, GP}(
            gps_indep::Union{Nothing, Vector{GI}},
            gps_corr::Union{Nothing, Vector{GP}},
            vars_indep::AbstractVector{Int}, vars_corr::AbstractVector{Int},
            Δt::AbstractVector{Int},
        ) where {T, P, K, GI, GP}
        (isnothing(gps_indep) && isnothing(gps_corr)) &&
            throw(ArgumentError("At least one of gps_indep, gps_corr must be non-nothing"))
        if !isnothing(gps_indep)
            length(gps_indep) == K ||
                throw(DimensionMismatch("Expected $K gps_indep, got $(length(gps_indep))"))
        end
        if !isnothing(gps_corr)
            length(gps_corr) == K ||
                throw(DimensionMismatch("Expected $K gps_corr, got $(length(gps_corr))"))
        end
        _check_propagator_Δt(Δt, K)
        return new{T, P, K, GI, GP}(
            gps_indep, gps_corr,
            Vector{Int}(vars_indep), Vector{Int}(vars_corr),
            Vector{Int}(Δt),
        )
    end
end

function PhaseValuePropagator(
        gps_indep::Union{Nothing, Vector{<:GaussianProcess}},
        gps_corr::Union{Nothing, Vector{<:GaussianProcess}},
        vars_indep::AbstractVector{Int}, vars_corr::AbstractVector{Int},
        Δt::AbstractVector{Int},
    )
    (isnothing(gps_indep) && isnothing(gps_corr)) &&
        throw(ArgumentError("At least one of gps_indep, gps_corr must be non-nothing"))
    ref_gp = isnothing(gps_indep) ? first(gps_corr) : first(gps_indep)
    T = eltype(ref_gp); P = indim(ref_gp); K = length(Δt)
    GI = isnothing(gps_indep) ? typeof(ref_gp) : eltype(gps_indep)
    GP = isnothing(gps_corr)   ? typeof(ref_gp) : eltype(gps_corr)
    PhaseValuePropagator{T, P, K, GI, GP}(gps_indep, gps_corr, vars_indep, vars_corr, Δt)
end


## Joint phase propagator ##

struct JointPhasePropagator{T <: AbstractFloat, P, K} <: AbstractPhasePropagator{T, P, K}
    delta::PhaseDeltaPropagator{T, P}
    value::PhaseValuePropagator{T, P}
    Δt::Vector{Int}

    function JointPhasePropagator(
            delta::PhaseDeltaPropagator{T, P},
            value::PhaseValuePropagator{T, P},
            Δt::AbstractVector{Int},
        ) where {T, P}
        K = length(Δt)
        Δt == sort(union(delta.Δt, value.Δt)) ||
            throw(ArgumentError("Invalid joint propagator time lags."))
        return new{T, P, K}(delta, value, Vector{Int}(Δt))
    end
end

JointPhasePropagator(delta::PhaseDeltaPropagator, value::PhaseValuePropagator) =
    JointPhasePropagator(delta, value, sort(union(delta.Δt, value.Δt)))


## Validation helpers ##

function _check_propagator_vars(vars::AbstractVector{Int}, D::Int)
    length(vars) == D            || throw(DimensionMismatch("vars must have length $D, got $(length(vars))"))
    length(unique(vars)) == D    || throw(ArgumentError("Repeated variables."))
    issorted(vars)               || throw(ArgumentError("Unordered variables."))
    all(vars .> 0)               || throw(ArgumentError("Invalid variables."))
    return nothing
end

function _check_propagator_Δt(Δt::AbstractVector{Int}, K::Int)
    length(Δt) == K              || throw(DimensionMismatch("Δt must have length $K, got $(length(Δt))"))
    length(unique(Δt)) == K      || throw(ArgumentError("Repeated time lags."))
    issorted(Δt)                 || throw(ArgumentError("Unordered time lags."))
    all(Δt .> 0)                 || throw(ArgumentError("Invalid time lags."))
    return nothing
end


## Size API ##

Base.size(::DataDeltaPropagator{T, P, D, K}) where {T, P, D, K} = (P, D, K)
Base.size(::DataValuePropagator{T, P, D, K}) where {T, P, D, K} = (P, D, K)
Base.size(::JointDataPropagator{T, P, D, K}) where {T, P, D, K} = (P, D, K)
Base.size(::ExtendedDataDeltaPropagator{T, Pe, Do, K}) where {T, Pe, Do, K} = (Pe, Do, K)
Base.size(::ExtendedDataValuePropagator{T, Pe, Do, K}) where {T, Pe, Do, K} = (Pe, Do, K)
Base.size(::JointExtendedDataPropagator{T, Pe, Do, K}) where {T, Pe, Do, K} = (Pe, Do, K)
Base.size(::PhaseDeltaPropagator{T, P, K}) where {T, P, K} = (P, P, K)
Base.size(::PhaseValuePropagator{T, P, K}) where {T, P, K} = (P, P, K)
Base.size(::JointPhasePropagator{T, P, K}) where {T, P, K} = (P, P, K)
Base.size(p::Propagator, i::Int) = size(p)[i]


## Finite propagators ##

"""
    FiniteDataPropagator{T, P, D, K, Prop}

An [`AbstractDataPropagator`](@ref) pinned at a specific phase history `zs`
(`P × K`). Created by calling a propagator: `prop(Z)`.
"""
struct FiniteDataPropagator{
        T <: AbstractFloat, P, D, K,
        Prop <: AbstractDataPropagator{T, P, D, K},
    }
    prop::Prop
    zs::Matrix{T}   # P × K

    function FiniteDataPropagator(
            prop::AbstractDataPropagator{T, P, D, K},
            zs::AbstractMatrix{<:Real},
        ) where {T, P, D, K}
        size(zs) == (P, K) || throw(
            DimensionMismatch("zs has size $(size(zs)) but propagator expects (P=$P, K=$K)")
        )
        return new{T, P, D, K, typeof(prop)}(prop, Matrix{T}(zs))
    end
end

"""
    FinitePhasePropagator{T, P, K, Prop}

A [`AbstractPhasePropagator`](@ref) pinned at a specific phase history `zs`
(`P × K`). Created by calling a phase propagator: `prop(Z)`.
"""
struct FinitePhasePropagator{
        T <: AbstractFloat, P, K,
        Prop <: AbstractPhasePropagator{T, P, K},
    }
    prop::Prop
    zs::Matrix{T}   # P × K

    function FinitePhasePropagator(
            prop::AbstractPhasePropagator{T, P, K},
            zs::AbstractMatrix{<:Real},
        ) where {T, P, K}
        size(zs) == (P, K) || throw(
            DimensionMismatch("zs has size $(size(zs)) but phase propagator expects (P=$P, K=$K)")
        )
        return new{T, P, K, typeof(prop)}(prop, Matrix{T}(zs))
    end
end

Base.eltype(::FiniteDataPropagator{T}) where {T} = T
Base.eltype(::FinitePhasePropagator{T}) where {T} = T
Base.size(::FiniteDataPropagator{T, P, D, K}) where {T, P, D, K} = (P, D, K)
Base.size(::FinitePhasePropagator{T, P, K}) where {T, P, K} = (P, P, K)
Base.size(fp::Union{FiniteDataPropagator, FinitePhasePropagator}, i::Int) = size(fp)[i]

MultivariateStats.indim(::FiniteDataPropagator{T, P}) where {T, P} = P
MultivariateStats.outdim(::FiniteDataPropagator{T, P, D}) where {T, P, D} = D
MultivariateStats.indim(::FinitePhasePropagator{T, P}) where {T, P} = P
MultivariateStats.outdim(::FinitePhasePropagator{T, P}) where {T, P} = P


## Callable: propagator → finite type ##

function (prop::AbstractDataPropagator{T, P, D, K})(Z::_Input) where {T, P, D, K}
    Z_mat = _to_colmajor(Z)
    size(Z_mat, 1) == P || throw(
        DimensionMismatch("Z is $(size(Z_mat, 1))-dimensional but propagator expects P = $P")
    )
    size(Z_mat, 2) == K || throw(
        DimensionMismatch("Z has $(size(Z_mat, 2)) columns but propagator has K = $K lags")
    )
    return FiniteDataPropagator(prop, Z_mat)
end

function (prop::AbstractDataPropagator{T, P, D, K})(z::AbstractVector{<:Real}) where {T, P, D, K}
    length(z) == P || throw(
        DimensionMismatch("z has length $(length(z)) but propagator expects P = $P")
    )
    return FiniteDataPropagator(prop, repeat(convert(Vector{T}, z), 1, K))
end

function (prop::AbstractPhasePropagator{T, P, K})(Z::_Input) where {T, P, K}
    Z_mat = _to_colmajor(Z)
    size(Z_mat, 1) == P || throw(
        DimensionMismatch("Z is $(size(Z_mat, 1))-dimensional but phase propagator expects P = $P")
    )
    size(Z_mat, 2) == K || throw(
        DimensionMismatch("Z has $(size(Z_mat, 2)) columns but phase propagator has K = $K lags")
    )
    return FinitePhasePropagator(prop, Z_mat)
end

function (prop::AbstractPhasePropagator{T, P, K})(z::AbstractVector{<:Real}) where {T, P, K}
    length(z) == P || throw(
        DimensionMismatch("z has length $(length(z)) but phase propagator expects P = $P")
    )
    return FinitePhasePropagator(prop, repeat(convert(Vector{T}, z), 1, K))
end
