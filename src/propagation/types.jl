## PropMode ##

"""
    PropMode

Singleton-trait supertype. It selects the *rollout rule* of a [`Propagator`](@ref),
passed as `prop_mode=…` to the [`Propagator`](@ref) constructors. Concrete subtypes:

- [`DeltaMode`](@ref): `y' = y + f(z)` — the propagator GPs model increments.
- [`ValueMode`](@ref): `y' = f(z)`     — the propagator GPs model raw values.
- [`JointMode`](@ref): fits both a delta and a value propagator (the default).
"""
abstract type PropMode end

"""
    DeltaMode

Rollout rule `y' = y + f(z)` (`z' = z + f(z)` for a phase propagator): the propagator
GPs model increments. Pass as `prop_mode=DeltaMode()` to the [`Propagator`](@ref)
constructors.
"""
struct DeltaMode <: PropMode end

"""
    ValueMode

Rollout rule `y' = f(z)` (`z' = f(z)` for a phase propagator): the propagator GPs model
raw values. Pass as `prop_mode=ValueMode()` to the [`Propagator`](@ref) constructors.
"""
struct ValueMode <: PropMode end

"""
    JointMode

Fits both a delta and a value propagator (the default `prop_mode` for the
[`Propagator`](@ref) constructors).
"""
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
`gps_independent` is a length-K `Vector{GI}` of independent MO/SO GPs for `vars_independent`,
or `nothing` when all variables are correlated. `gps_correlated` is a length-K `Vector{GP}`
of correlated MO GPs for `vars_correlated`, or `nothing` when all variables use independent GPs.
"""
struct DataDeltaPropagator{
    T <: AbstractFloat, P, D, K,
    GI <: GaussianProcess{T},
    GP <: GaussianProcess{T}
} <: AbstractDataPropagator{T, P, D, K}
    gps_independent::Union{Nothing, Vector{GI}}
    gps_correlated::Union{Nothing, Vector{GP}}
    vars_independent::Vector{Int}
    vars_correlated::Vector{Int}
    vars_propagated::Vector{Int}
    Δt::Vector{Int}

    function DataDeltaPropagator{T, P, D, K, GI, GP}(
            gps_independent::Union{Nothing, Vector{GI}},
            gps_correlated::Union{Nothing, Vector{GP}},
            vars_independent::AbstractVector{Int}, vars_correlated::AbstractVector{Int},
            vars::AbstractVector{Int}, Δt::AbstractVector{Int}
    ) where {T, P, D, K, GI, GP}
        (isnothing(gps_independent) && isnothing(gps_correlated)) &&
            throw(ArgumentError("At least one of gps_independent, gps_correlated must be non-nothing"))
        if !isnothing(gps_independent)
            length(gps_independent) == K ||
                throw(DimensionMismatch("Expected $K gps_independent, got $(length(gps_independent))"))
        end
        if !isnothing(gps_correlated)
            length(gps_correlated) == K ||
                throw(DimensionMismatch("Expected $K gps_correlated, got $(length(gps_correlated))"))
        end
        _check_propagator_vars(vars, D)
        _check_propagator_Δt(Δt, K)
        isempty(intersect(vars_independent, vars_correlated)) ||
            throw(ArgumentError("vars_independent and vars_correlated must be disjoint"))
        return new{T, P, D, K, GI, GP}(
            gps_independent, gps_correlated,
            Vector{Int}(vars_independent), Vector{Int}(vars_correlated),
            Vector{Int}(vars), Vector{Int}(Δt)
        )
    end
end

function DataDeltaPropagator(
        gps_independent::Union{Nothing, Vector{<:GaussianProcess}},
        gps_correlated::Union{Nothing, Vector{<:GaussianProcess}},
        vars_independent::AbstractVector{Int}, vars_correlated::AbstractVector{Int},
        Δt::AbstractVector{Int}
)
    (isnothing(gps_independent) && isnothing(gps_correlated)) &&
        throw(ArgumentError("At least one of gps_independent, gps_correlated must be non-nothing"))
    ref_gp = isnothing(gps_independent) ? first(gps_correlated) : first(gps_independent)
    T = eltype(ref_gp)
    P = indim(ref_gp)
    K = length(Δt)
    vars = sort(union(vars_independent, vars_correlated))
    D = length(vars)
    GI = isnothing(gps_independent) ? typeof(ref_gp) : eltype(gps_independent)
    GP = isnothing(gps_correlated) ? typeof(ref_gp) : eltype(gps_correlated)
    DataDeltaPropagator{T, P, D, K, GI, GP}(
        gps_independent, gps_correlated, vars_independent, vars_correlated, vars, Δt)
end

"""
    DataValuePropagator{T, P, D, K, GI, GP} <: AbstractDataPropagator{T, P, D, K}

Value-mode analogue of [`DataDeltaPropagator`](@ref): GPs predict `yᵢ(t+Δtₖ)` directly.
"""
struct DataValuePropagator{
    T <: AbstractFloat, P, D, K,
    GI <: GaussianProcess{T},
    GP <: GaussianProcess{T}
} <: AbstractDataPropagator{T, P, D, K}
    gps_independent::Union{Nothing, Vector{GI}}
    gps_correlated::Union{Nothing, Vector{GP}}
    vars_independent::Vector{Int}
    vars_correlated::Vector{Int}
    vars_propagated::Vector{Int}
    Δt::Vector{Int}

    function DataValuePropagator{T, P, D, K, GI, GP}(
            gps_independent::Union{Nothing, Vector{GI}},
            gps_correlated::Union{Nothing, Vector{GP}},
            vars_independent::AbstractVector{Int}, vars_correlated::AbstractVector{Int},
            vars::AbstractVector{Int}, Δt::AbstractVector{Int}
    ) where {T, P, D, K, GI, GP}
        (isnothing(gps_independent) && isnothing(gps_correlated)) &&
            throw(ArgumentError("At least one of gps_independent, gps_correlated must be non-nothing"))
        if !isnothing(gps_independent)
            length(gps_independent) == K ||
                throw(DimensionMismatch("Expected $K gps_independent, got $(length(gps_independent))"))
        end
        if !isnothing(gps_correlated)
            length(gps_correlated) == K ||
                throw(DimensionMismatch("Expected $K gps_correlated, got $(length(gps_correlated))"))
        end
        _check_propagator_vars(vars, D)
        _check_propagator_Δt(Δt, K)
        isempty(intersect(vars_independent, vars_correlated)) ||
            throw(ArgumentError("vars_independent and vars_correlated must be disjoint"))
        return new{T, P, D, K, GI, GP}(
            gps_independent, gps_correlated,
            Vector{Int}(vars_independent), Vector{Int}(vars_correlated),
            Vector{Int}(vars), Vector{Int}(Δt)
        )
    end
end

function DataValuePropagator(
        gps_independent::Union{Nothing, Vector{<:GaussianProcess}},
        gps_correlated::Union{Nothing, Vector{<:GaussianProcess}},
        vars_independent::AbstractVector{Int}, vars_correlated::AbstractVector{Int},
        Δt::AbstractVector{Int}
)
    (isnothing(gps_independent) && isnothing(gps_correlated)) &&
        throw(ArgumentError("At least one of gps_independent, gps_correlated must be non-nothing"))
    ref_gp = isnothing(gps_independent) ? first(gps_correlated) : first(gps_independent)
    T = eltype(ref_gp)
    P = indim(ref_gp)
    K = length(Δt)
    vars = sort(union(vars_independent, vars_correlated))
    D = length(vars)
    GI = isnothing(gps_independent) ? typeof(ref_gp) : eltype(gps_independent)
    GP = isnothing(gps_correlated) ? typeof(ref_gp) : eltype(gps_correlated)
    DataValuePropagator{T, P, D, K, GI, GP}(
        gps_independent, gps_correlated, vars_independent, vars_correlated, vars, Δt)
end

## Joint data propagator ##

"""
    JointDataPropagator{T, P, D, K}

Pair of [`DataDeltaPropagator`](@ref) + [`DataValuePropagator`](@ref).
"""
struct JointDataPropagator{T <: AbstractFloat, P, D, K} <:
       AbstractDataPropagator{T, P, D, K}
    delta::DataDeltaPropagator{T, P}
    value::DataValuePropagator{T, P}
    vars_propagated::Vector{Int}
    Δt::Vector{Int}

    function JointDataPropagator(
            delta::DataDeltaPropagator{T, P},
            value::DataValuePropagator{T, P},
            vars::AbstractVector{Int},
            Δt::AbstractVector{Int}
    ) where {T, P}
        D = length(vars)
        K = length(Δt)
        vars == sort(union(delta.vars_propagated, value.vars_propagated)) ||
            throw(ArgumentError("Invalid joint propagator vars."))
        Δt == sort(union(delta.Δt, value.Δt)) ||
            throw(ArgumentError("Invalid joint propagator time lags."))
        return new{T, P, D, K}(delta, value, Vector{Int}(vars), Vector{Int}(Δt))
    end
end

function JointDataPropagator(delta::DataDeltaPropagator, value::DataValuePropagator)
    JointDataPropagator(
        delta, value,
        sort(union(delta.vars_propagated, value.vars_propagated)),
        sort(union(delta.Δt, value.Δt))
    )
end

## Extended data propagators ##

"""
    ExtendedDataDeltaPropagator{T, Pe, Do, K}

Wrapper around a [`DataDeltaPropagator`](@ref) trained on extended phase
input `vcat(Y_std, Z)` (size `Pe = length(vars_extended) + P`). Uses
independent GPs by default; pass `correlate` to couple some or
all of the extended output variables instead.

`std_extend` is the propagator's own `ZScoreTransform`, fit on its own data (in
transformed units `u` if it has a `transform`; sliced to `vars_extended`) — not the
`Embedding`'s — so this type has no dependency on any `Embedding`/`Encoder`.

`vars_extended` is always non-empty: an `ExtendedData*Propagator` always
prepends at least one raw variable. `Propagator(emb, y; extend_phase=true)`
downgrades to a plain propagator instead of ever constructing one with
nothing to prepend.
"""
struct ExtendedDataDeltaPropagator{T <: AbstractFloat, Pe, Do, K} <:
       AbstractDataPropagator{T, Pe, Do, K}
    propagator::DataDeltaPropagator{T, Pe, Do, K}
    std_extend::ZScoreTransform{T, Vector{T}}
    vars_extended::Vector{Int}

    function ExtendedDataDeltaPropagator{T, Pe, Do, K}(
            prop::DataDeltaPropagator{T, Pe, Do, K},
            std::ZScoreTransform{T, Vector{T}},
            vars_extended::AbstractVector{Int}
    ) where {T, Pe, Do, K}
        _check_vars_extended(vars_extended, std, Pe)
        return new{T, Pe, Do, K}(prop, std, Vector{Int}(vars_extended))
    end
end
function ExtendedDataDeltaPropagator(
        prop::DataDeltaPropagator{T, Pe, Do, K}, std::ZScoreTransform{T, Vector{T}},
        vars_extended::AbstractVector{Int}
) where {T, Pe, Do, K}
    ExtendedDataDeltaPropagator{T, Pe, Do, K}(prop, std, vars_extended)
end

"""
    ExtendedDataValuePropagator{T, Pe, Do, K}

Value-mode analogue of [`ExtendedDataDeltaPropagator`](@ref).
"""
struct ExtendedDataValuePropagator{T <: AbstractFloat, Pe, Do, K} <:
       AbstractDataPropagator{T, Pe, Do, K}
    propagator::DataValuePropagator{T, Pe, Do, K}
    std_extend::ZScoreTransform{T, Vector{T}}
    vars_extended::Vector{Int}

    function ExtendedDataValuePropagator{T, Pe, Do, K}(
            prop::DataValuePropagator{T, Pe, Do, K},
            std::ZScoreTransform{T, Vector{T}},
            vars_extended::AbstractVector{Int}
    ) where {T, Pe, Do, K}
        _check_vars_extended(vars_extended, std, Pe)
        return new{T, Pe, Do, K}(prop, std, Vector{Int}(vars_extended))
    end
end
function ExtendedDataValuePropagator(
        prop::DataValuePropagator{T, Pe, Do, K}, std::ZScoreTransform{T, Vector{T}},
        vars_extended::AbstractVector{Int}
) where {T, Pe, Do, K}
    ExtendedDataValuePropagator{T, Pe, Do, K}(prop, std, vars_extended)
end

# Shared validation for both Extended*Propagator inner constructors: enforces "≥1
# prepended row" at the type's only construction boundary, not just by caller convention.
function _check_vars_extended(
        vars_extended::AbstractVector{Int}, std::ZScoreTransform, Pe::Int)
    isempty(vars_extended) && throw(ArgumentError(
        "vars_extended must be non-empty — an Extended*Propagator always prepends at " *
        "least one raw variable; use extend_phase=false for a plain propagator"))
    issorted(vars_extended) && allunique(vars_extended) && all(vars_extended .> 0) ||
        throw(ArgumentError("vars_extended must be sorted, unique, positive indices"))
    length(vars_extended) == length(std.mean) || throw(DimensionMismatch(
        "vars_extended has length $(length(vars_extended)) but std is fit to " *
        "$(length(std.mean)) rows"))
    length(vars_extended) ≤ Pe || throw(DimensionMismatch(
        "vars_extended has length $(length(vars_extended)), exceeding the propagator's own " *
        "input dim Pe=$Pe"))
    return nothing
end

function Base.getproperty(p::ExtendedDataDeltaPropagator, s::Symbol)
    s === :propagator || s === :std_extend || s === :vars_extended ? getfield(p, s) :
    getproperty(getfield(p, :propagator), s)
end
function Base.getproperty(p::ExtendedDataValuePropagator, s::Symbol)
    s === :propagator || s === :std_extend || s === :vars_extended ? getfield(p, s) :
    getproperty(getfield(p, :propagator), s)
end

"""
    _input_std(p) -> ZScoreTransform

The propagator-owned z-score transform used to build an extended
propagator's `Y_std` input block, at both training and rollout time.
"""
_input_std(p::ExtendedDataDeltaPropagator) = p.std_extend
_input_std(p::ExtendedDataValuePropagator) = p.std_extend

"""
    _vars_extended(p) -> Union{Nothing, Vector{Int}}

Original variable indices that an `ExtendedData*Propagator` prepends as its
raw input block. `nothing` for any non-extended propagator, otherwise
always non-empty. Used by [`ExtendedDataDynamics`](@ref) and rollout
(`dynamics/step.jl`, `dynamics/sciml.jl`) to know which rows to slice out of
raw data.
"""
_vars_extended(::AbstractDataPropagator) = nothing
_vars_extended(p::ExtendedDataDeltaPropagator) = p.vars_extended
_vars_extended(p::ExtendedDataValuePropagator) = p.vars_extended

## Joint extended data propagator ##

struct JointExtendedDataPropagator{T <: AbstractFloat, Pe, Do, K} <:
       AbstractDataPropagator{T, Pe, Do, K}
    delta::ExtendedDataDeltaPropagator{T, Pe}
    value::ExtendedDataValuePropagator{T, Pe}
    vars_propagated::Vector{Int}
    Δt::Vector{Int}

    function JointExtendedDataPropagator(
            delta::ExtendedDataDeltaPropagator{T, Pe},
            value::ExtendedDataValuePropagator{T, Pe},
            vars::AbstractVector{Int},
            Δt::AbstractVector{Int}
    ) where {T, Pe}
        Do = length(vars)
        K = length(Δt)
        vars == sort(union(delta.vars_propagated, value.vars_propagated)) ||
            throw(ArgumentError("Invalid joint extended propagator vars."))
        Δt == sort(union(delta.Δt, value.Δt)) ||
            throw(ArgumentError("Invalid joint extended propagator time lags."))
        delta.vars_extended == value.vars_extended ||
            throw(ArgumentError("Invalid joint extended propagator: delta/value vars_extended differ."))
        return new{T, Pe, Do, K}(delta, value, Vector{Int}(vars), Vector{Int}(Δt))
    end
end

function JointExtendedDataPropagator(delta::ExtendedDataDeltaPropagator, value::ExtendedDataValuePropagator)
    JointExtendedDataPropagator(
        delta, value,
        sort(union(delta.vars_propagated, value.vars_propagated)),
        sort(union(delta.Δt, value.Δt))
    )
end

_input_std(p::JointExtendedDataPropagator) = p.delta.std_extend
_vars_extended(p::JointExtendedDataPropagator) = p.delta.vars_extended

## TransformedDataPropagator ##

"""
    TransformedDataPropagator{T, P, D, K, Prop} <: AbstractDataPropagator{T, P, D, K}

An [`AbstractDataPropagator`](@ref) fit on transformed data `u = f(y / s)`
(`Propagator(...; transform=…)`, or `Propagator(embedding, y)` for an `embedding` with a
`transform`), generic over the wrapped propagator `Prop` (delta/value/joint, extended or
not). `propagator` is fit exactly as it would be on raw data, just on `u`. `transform` is the
fitted [`RowTransform`](@ref): its public methods take a raw `y` history and report
predictions in raw `y` units. A `Dynamics` stores the unwrapped `propagator` and runs in
`u`. Fields other than `propagator`/`transform` delegate to the wrapped propagator.
"""
struct TransformedDataPropagator{
    T <: AbstractFloat, P, D, K,
    Prop <: AbstractDataPropagator{T, P, D, K}, Tr <: RowTransform{T}
} <: AbstractDataPropagator{T, P, D, K}
    propagator::Prop
    transform::Tr
end

function Base.getproperty(tp::TransformedDataPropagator, s::Symbol)
    (s === :propagator || s === :transform) && return getfield(tp, s)
    return getproperty(getfield(tp, :propagator), s)
end

Base.size(tp::TransformedDataPropagator) = size(tp.propagator)

_input_std(p::TransformedDataPropagator) = _input_std(p.propagator)
_vars_extended(p::TransformedDataPropagator) = _vars_extended(p.propagator)

# The propagator that runs on transformed data `u` (what a `Dynamics` stores)
_untransformed(p::AbstractDataPropagator) = p
_untransformed(p::TransformedDataPropagator) = p.propagator

"""
    _apply_input_transform!(out, prop, src)

Standardize `src` by `prop`'s own [`_input_std`](@ref), in place into `out`. Replays how
an `ExtendedData*Propagator`'s input block was built at training time — needed for
rollout (`dynamics/step.jl`), whose buffers already hold transformed data `u`.
"""
function _apply_input_transform!(out::AbstractMatrix, prop::AbstractDataPropagator, src::AbstractMatrix)
    return apply!(out, _input_std(prop), src)
end
function _apply_input_transform!(out::AbstractVector, prop::AbstractDataPropagator, src::AbstractVector)
    return apply_step!(out, _input_std(prop), src)
end

## Phase propagators ##

"""
    PhaseDeltaPropagator{T, P, K, GI, GP} <: AbstractPhasePropagator{T, P, K}

Propagates phase-space coordinates via `K` GPs per lag in delta mode.
`gps_independent` is a length-K `Vector{GI}` of independent MO/SO GPs for `vars_independent`,
or `nothing`. `gps_correlated` is a length-K `Vector{GP}` of correlated MO GPs for
`vars_correlated`, or `nothing`. `vars_independent` and `vars_correlated` partition `1:P`.
"""
struct PhaseDeltaPropagator{
    T <: AbstractFloat, P, K,
    GI <: GaussianProcess{T},
    GP <: GaussianProcess{T}
} <: AbstractPhasePropagator{T, P, K}
    gps_independent::Union{Nothing, Vector{GI}}
    gps_correlated::Union{Nothing, Vector{GP}}
    vars_independent::Vector{Int}
    vars_correlated::Vector{Int}
    Δt::Vector{Int}

    function PhaseDeltaPropagator{T, P, K, GI, GP}(
            gps_independent::Union{Nothing, Vector{GI}},
            gps_correlated::Union{Nothing, Vector{GP}},
            vars_independent::AbstractVector{Int}, vars_correlated::AbstractVector{Int},
            Δt::AbstractVector{Int}
    ) where {T, P, K, GI, GP}
        (isnothing(gps_independent) && isnothing(gps_correlated)) &&
            throw(ArgumentError("At least one of gps_independent, gps_correlated must be non-nothing"))
        if !isnothing(gps_independent)
            length(gps_independent) == K ||
                throw(DimensionMismatch("Expected $K gps_independent, got $(length(gps_independent))"))
        end
        if !isnothing(gps_correlated)
            length(gps_correlated) == K ||
                throw(DimensionMismatch("Expected $K gps_correlated, got $(length(gps_correlated))"))
        end
        _check_propagator_Δt(Δt, K)
        return new{T, P, K, GI, GP}(
            gps_independent, gps_correlated,
            Vector{Int}(vars_independent), Vector{Int}(vars_correlated),
            Vector{Int}(Δt)
        )
    end
end

function PhaseDeltaPropagator(
        gps_independent::Union{Nothing, Vector{<:GaussianProcess}},
        gps_correlated::Union{Nothing, Vector{<:GaussianProcess}},
        vars_independent::AbstractVector{Int}, vars_correlated::AbstractVector{Int},
        Δt::AbstractVector{Int}
)
    (isnothing(gps_independent) && isnothing(gps_correlated)) &&
        throw(ArgumentError("At least one of gps_independent, gps_correlated must be non-nothing"))
    ref_gp = isnothing(gps_independent) ? first(gps_correlated) : first(gps_independent)
    T = eltype(ref_gp)
    P = indim(ref_gp)
    K = length(Δt)
    GI = isnothing(gps_independent) ? typeof(ref_gp) : eltype(gps_independent)
    GP = isnothing(gps_correlated) ? typeof(ref_gp) : eltype(gps_correlated)
    PhaseDeltaPropagator{T, P, K, GI, GP}(
        gps_independent, gps_correlated, vars_independent, vars_correlated, Δt)
end

"""
    PhaseValuePropagator{T, P, K, GI, GP} <: AbstractPhasePropagator{T, P, K}

Value-mode analogue of [`PhaseDeltaPropagator`](@ref).
"""
struct PhaseValuePropagator{
    T <: AbstractFloat, P, K,
    GI <: GaussianProcess{T},
    GP <: GaussianProcess{T}
} <: AbstractPhasePropagator{T, P, K}
    gps_independent::Union{Nothing, Vector{GI}}
    gps_correlated::Union{Nothing, Vector{GP}}
    vars_independent::Vector{Int}
    vars_correlated::Vector{Int}
    Δt::Vector{Int}

    function PhaseValuePropagator{T, P, K, GI, GP}(
            gps_independent::Union{Nothing, Vector{GI}},
            gps_correlated::Union{Nothing, Vector{GP}},
            vars_independent::AbstractVector{Int}, vars_correlated::AbstractVector{Int},
            Δt::AbstractVector{Int}
    ) where {T, P, K, GI, GP}
        (isnothing(gps_independent) && isnothing(gps_correlated)) &&
            throw(ArgumentError("At least one of gps_independent, gps_correlated must be non-nothing"))
        if !isnothing(gps_independent)
            length(gps_independent) == K ||
                throw(DimensionMismatch("Expected $K gps_independent, got $(length(gps_independent))"))
        end
        if !isnothing(gps_correlated)
            length(gps_correlated) == K ||
                throw(DimensionMismatch("Expected $K gps_correlated, got $(length(gps_correlated))"))
        end
        _check_propagator_Δt(Δt, K)
        return new{T, P, K, GI, GP}(
            gps_independent, gps_correlated,
            Vector{Int}(vars_independent), Vector{Int}(vars_correlated),
            Vector{Int}(Δt)
        )
    end
end

function PhaseValuePropagator(
        gps_independent::Union{Nothing, Vector{<:GaussianProcess}},
        gps_correlated::Union{Nothing, Vector{<:GaussianProcess}},
        vars_independent::AbstractVector{Int}, vars_correlated::AbstractVector{Int},
        Δt::AbstractVector{Int}
)
    (isnothing(gps_independent) && isnothing(gps_correlated)) &&
        throw(ArgumentError("At least one of gps_independent, gps_correlated must be non-nothing"))
    ref_gp = isnothing(gps_independent) ? first(gps_correlated) : first(gps_independent)
    T = eltype(ref_gp)
    P = indim(ref_gp)
    K = length(Δt)
    GI = isnothing(gps_independent) ? typeof(ref_gp) : eltype(gps_independent)
    GP = isnothing(gps_correlated) ? typeof(ref_gp) : eltype(gps_correlated)
    PhaseValuePropagator{T, P, K, GI, GP}(
        gps_independent, gps_correlated, vars_independent, vars_correlated, Δt)
end

## Joint phase propagator ##

struct JointPhasePropagator{T <: AbstractFloat, P, K} <: AbstractPhasePropagator{T, P, K}
    delta::PhaseDeltaPropagator{T, P}
    value::PhaseValuePropagator{T, P}
    Δt::Vector{Int}

    function JointPhasePropagator(
            delta::PhaseDeltaPropagator{T, P},
            value::PhaseValuePropagator{T, P},
            Δt::AbstractVector{Int}
    ) where {T, P}
        K = length(Δt)
        Δt == sort(union(delta.Δt, value.Δt)) ||
            throw(ArgumentError("Invalid joint propagator time lags."))
        _phase_vars_out(delta) == _phase_vars_out(value) || throw(ArgumentError(
            "the delta and value parts of a joint phase propagator must model the same " *
            "phase coordinates"))
        return new{T, P, K}(delta, value, Vector{Int}(Δt))
    end
end

function JointPhasePropagator(delta::PhaseDeltaPropagator, value::PhaseValuePropagator)
    JointPhasePropagator(delta, value, sort(union(delta.Δt, value.Δt)))
end

## Validation helpers ##

function _check_propagator_vars(vars::AbstractVector{Int}, D::Int)
    length(vars) == D ||
        throw(DimensionMismatch("vars must have length $D, got $(length(vars))"))
    length(unique(vars)) == D || throw(ArgumentError("Repeated variables."))
    issorted(vars) || throw(ArgumentError("Unordered variables."))
    all(vars .> 0) || throw(ArgumentError("Invalid variables."))
    return nothing
end

function _check_propagator_Δt(Δt::AbstractVector{Int}, K::Int)
    length(Δt) == K || throw(DimensionMismatch("Δt must have length $K, got $(length(Δt))"))
    length(unique(Δt)) == K || throw(ArgumentError("Repeated time lags."))
    issorted(Δt) || throw(ArgumentError("Unordered time lags."))
    all(Δt .> 0) || throw(ArgumentError("Invalid time lags."))
    return nothing
end

## Size API ##

Base.size(::DataDeltaPropagator{T, P, D, K}) where {T, P, D, K} = (P, D, K)
Base.size(::DataValuePropagator{T, P, D, K}) where {T, P, D, K} = (P, D, K)
Base.size(::JointDataPropagator{T, P, D, K}) where {T, P, D, K} = (P, D, K)
Base.size(::ExtendedDataDeltaPropagator{T, Pe, Do, K}) where {T, Pe, Do, K} = (Pe, Do, K)
Base.size(::ExtendedDataValuePropagator{T, Pe, Do, K}) where {T, Pe, Do, K} = (Pe, Do, K)
Base.size(::JointExtendedDataPropagator{T, Pe, Do, K}) where {T, Pe, Do, K} = (Pe, Do, K)
# The output count of a phase propagator leaves out its known (clock) coordinates
function Base.size(p::Union{PhaseDeltaPropagator{T, P, K}, PhaseValuePropagator{T, P, K},
        JointPhasePropagator{T, P, K}}) where {T, P, K}
    (P, length(_phase_vars_out(p)), K)
end
Base.size(p::Propagator, i::Int) = size(p)[i]

## Finite propagators ##

"""
    FiniteDataPropagator{T, P, D, K, Prop}

An [`AbstractDataPropagator`](@ref) pinned at a specific phase history `Z`
(`P × K`). Created by calling a propagator: `prop(Z)`.

!!! warning
    A NaN lag in `Z` (from missing data) is dropped from `mean`/`var`/`rand`'s
    combination of the `K` per-lag predictions, not treated as an error; the result
    itself comes out NaN once every lag is NaN (or, in the rare case every lag is
    non-finite but not all NaN, e.g. a mix with an unrelated `Inf` overflow, the
    fallback may return `Inf` instead — see [`_finite_mean`](@ref)). `var` (unlike `mean`/`rand`) takes no
    `y`, so under `DeltaMode` it can retain a lag that a separately-called `mean(fp, y)`
    drops, when the gap is in `y` rather than `Z` — use [`mean_and_var`](@ref) for a
    mutually consistent pair.
"""
struct FiniteDataPropagator{
    T <: AbstractFloat, P, D, K,
    Prop <: AbstractDataPropagator{T, P, D, K}
}
    propagator::Prop
    Z::Matrix{T}   # P × K

    function FiniteDataPropagator(
            prop::AbstractDataPropagator{T, P, D, K},
            Z::AbstractMatrix{<:Real}
    ) where {T, P, D, K}
        size(Z) == (P, K) || throw(
            DimensionMismatch("Z has size $(size(Z)) but propagator expects (P=$P, K=$K)")
        )
        return new{T, P, D, K, typeof(prop)}(prop, Matrix{T}(Z))
    end
end

"""
    FinitePhasePropagator{T, P, K, Prop}

A [`AbstractPhasePropagator`](@ref) pinned at a specific phase history `Z`
(`P × K`). Created by calling a phase propagator: `prop(Z)`.

!!! warning
    Same NaN-lag handling as [`FiniteDataPropagator`](@ref): a NaN lag is dropped from
    the `K`-lag combination, not treated as an error.
"""
struct FinitePhasePropagator{
    T <: AbstractFloat, P, K,
    Prop <: AbstractPhasePropagator{T, P, K}
}
    propagator::Prop
    Z::Matrix{T}   # P × K

    function FinitePhasePropagator(
            prop::AbstractPhasePropagator{T, P, K},
            Z::AbstractMatrix{<:Real}
    ) where {T, P, K}
        size(Z) == (P, K) || throw(
            DimensionMismatch("Z has size $(size(Z)) but phase propagator expects (P=$P, K=$K)")
        )
        return new{T, P, K, typeof(prop)}(prop, Matrix{T}(Z))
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

function (prop::AbstractDataPropagator{T, P, D, K})(z::_Input) where {T, P, D, K}
    Z_mat = _to_colmajor(z)
    size(Z_mat, 1) == P || throw(
        DimensionMismatch("z is $(size(Z_mat, 1))-dimensional but propagator expects P = $P")
    )
    size(Z_mat, 2) == K || throw(
        DimensionMismatch("z has $(size(Z_mat, 2)) columns but propagator has K = $K lags")
    )
    return FiniteDataPropagator(prop, Z_mat)
end

# `z` is an already-encoded point: a missing-data gap already arrives as `NaN`, a valid
# `Real` — no Missing widening needed here.
function (prop::AbstractDataPropagator{T, P, D, K})(z::AbstractVector{<:Real}) where {
        T, P, D, K}
    length(z) == P || throw(
        DimensionMismatch("z has length $(length(z)) but propagator expects P = $P")
    )
    return FiniteDataPropagator(prop, repeat(convert(Vector{T}, z), 1, K))
end

function (prop::AbstractPhasePropagator{T, P, K})(z::_Input) where {T, P, K}
    Z_mat = _to_colmajor(z)
    size(Z_mat, 1) == P || throw(
        DimensionMismatch("z is $(size(Z_mat, 1))-dimensional but phase propagator expects P = $P")
    )
    size(Z_mat, 2) == K || throw(
        DimensionMismatch("z has $(size(Z_mat, 2)) columns but phase propagator has K = $K lags")
    )
    return FinitePhasePropagator(prop, Z_mat)
end

# Same as the data-propagator's z::AbstractVector method above: already-encoded, no
# Missing widening needed.
function (prop::AbstractPhasePropagator{T, P, K})(z::AbstractVector{<:Real}) where {T, P, K}
    length(z) == P || throw(
        DimensionMismatch("z has length $(length(z)) but phase propagator expects P = $P")
    )
    return FinitePhasePropagator(prop, repeat(convert(Vector{T}, z), 1, K))
end
