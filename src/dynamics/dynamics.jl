#=================#
#= Data dynamics =#
#=================#

abstract type Dynamics{F<:AbstractFloat, P, K} end
abstract type DataDynamics{F, I, P, O, K} <: Dynamics{F, P, K} end

Base.size(::DataDynamics{F, I, P, O, K}) where {F, I, P, O, K} = (I, P, O, K)
Base.size(dynamics::Dynamics, i::Int) = size(dynamics)[i]
Base.eltype(::Dynamics{F}) where {F} = F

"""
    SimpleDataDynamics{F, I, P, O, K}

Data dynamics where the propagator consumes only the phase coordinates produced
by the encoder. `I = indim(encoder)`, `P = outdim(encoder)`, `O` = output vars
of the propagator, `K` = number of time-step lags.

Accepts either a [`DataPropagator`](@ref) (single rollout mode) or a
[`JointDataPropagator`](@ref) via the shared [`AbstractDataPropagator`](@ref)
supertype.
"""
struct SimpleDataDynamics{F<:AbstractFloat, I, P, O, K} <: DataDynamics{F, I, P, O, K}
    propagator::AbstractDataPropagator{F, P, O, K}
    encoder::Encoder

    function SimpleDataDynamics(;
        propagator::AbstractDataPropagator{F, P, O, K},
        encoder::Encoder,
    ) where {F, P, O, K}
        I = indim(encoder)
        outdim(encoder) == P || throw(DimensionMismatch(
            "encoder outdim $(outdim(encoder)) must equal propagator phase dim P=$P"
        ))
        I ≥ O || throw(ArgumentError("indim(encoder)=$I must be ≥ propagator output O=$O"))
        all(propagator.vars .≤ I) ||
            throw(ArgumentError("propagator vars exceed indim(encoder)=$I"))

        new{F, I, P, O, K}(propagator, encoder)
    end
end

"""
    ExtendedDataDynamics{F, I, P, O, K}

Data dynamics where the propagator's input is the *concatenation* of the
standardized raw data and the phase coordinates (size `I + P`). Accepts
either a [`DataPropagator`](@ref) or a [`JointDataPropagator`](@ref).
"""
struct ExtendedDataDynamics{F<:AbstractFloat, I, P, O, K} <: DataDynamics{F, I, P, O, K}
    propagator::AbstractDataPropagator{F, Q, O, K} where {Q}
    encoder::Encoder

    function ExtendedDataDynamics(;
        propagator::AbstractDataPropagator{F, Q, O, K},
        encoder::Encoder,
    ) where {F, Q, O, K}
        I = indim(encoder)
        P = outdim(encoder)
        Q == I + P || throw(DimensionMismatch(
            "propagator phase dim Q=$Q must equal indim(encoder) + outdim(encoder) = $(I + P)"
        ))
        O ≤ I || throw(ArgumentError("propagator output O=$O must be ≤ indim(encoder)=$I"))
        all(propagator.vars .≤ I) ||
            throw(ArgumentError("propagator vars exceed indim(encoder)=$I"))

        new{F, I, P, O, K}(propagator, encoder)
    end
end

"""
    DataDynamics(; propagator, encoder)

Dispatch to [`SimpleDataDynamics`](@ref) or [`ExtendedDataDynamics`](@ref) based
on the propagator's phase dimension relative to the encoder's input/output dims.
"""
function DataDynamics(; propagator::AbstractDataPropagator{F, Q, O, K},
                       encoder::Encoder) where {F, Q, O, K}
    I = indim(encoder)
    P = outdim(encoder)
    if Q == P
        SimpleDataDynamics(; propagator, encoder)
    elseif Q == I + P
        ExtendedDataDynamics(; propagator, encoder)
    else
        throw(DimensionMismatch(
            "propagator phase dim Q=$Q must equal P=$P or I+P=$(I + P)"
        ))
    end
end


#==================#
#= Phase dynamics =#
#==================#

"""
    PhaseDynamics{F, P, D, K}

Phase-space dynamics: a phase propagator that advances the phase coordinates,
plus a decoder that maps phase back to (a subset of) the data variables.
Accepts either a [`PhasePropagator`](@ref) or a [`JointPhasePropagator`](@ref).
"""
struct PhaseDynamics{F<:AbstractFloat, P, D, K} <: Dynamics{F, P, K}
    propagator::AbstractPhasePropagator{F, P, K}
    decoder::Decoder{F, P, D}

    function PhaseDynamics(;
        propagator::AbstractPhasePropagator{F, P, K},
        decoder::Decoder{F, P, D},
    ) where {F, P, D, K}
        new{F, P, D, K}(propagator, decoder)
    end
end

Base.size(::PhaseDynamics{F, P, D, K}) where {F, P, D, K} = (P, D, K)


#=========================#
#= Dynamics wrapper      =#
#=========================#

"""
    Dynamics(; propagator, encoder=nothing, decoder=nothing)

Wrapper that dispatches to [`DataDynamics`](@ref) (when `encoder` is supplied)
or [`PhaseDynamics`](@ref) (when `decoder` is supplied). Exactly one of
`encoder` / `decoder` must be non-`nothing`.
"""
function Dynamics(; propagator, encoder=nothing, decoder=nothing)
    if !isnothing(encoder) && isnothing(decoder)
        return DataDynamics(; propagator, encoder)
    elseif isnothing(encoder) && !isnothing(decoder)
        return PhaseDynamics(; propagator, decoder)
    else
        throw(ArgumentError(
            "Supply exactly one of `encoder` (for data dynamics) or `decoder` (for phase dynamics)"
        ))
    end
end

# Positional dispatch:
#   Dynamics(propagator, encoder) → DataDynamics
#   Dynamics(propagator, decoder) → PhaseDynamics
Dynamics(propagator::AbstractDataPropagator, encoder::Encoder)  = DataDynamics(; propagator, encoder)
Dynamics(propagator::AbstractPhasePropagator, decoder::Decoder) = PhaseDynamics(; propagator, decoder)

# Positional sugar for the concrete types too
SimpleDataDynamics(propagator::AbstractDataPropagator, encoder::Encoder) =
    SimpleDataDynamics(; propagator, encoder)
ExtendedDataDynamics(propagator::AbstractDataPropagator, encoder::Encoder) =
    ExtendedDataDynamics(; propagator, encoder)
PhaseDynamics(propagator::AbstractPhasePropagator, decoder::Decoder) =
    PhaseDynamics(; propagator, decoder)
DataDynamics(propagator::AbstractDataPropagator, encoder::Encoder) =
    DataDynamics(; propagator, encoder)
