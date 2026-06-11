#=================#
#= Data dynamics =#
#=================#

abstract type Dynamics{F <: AbstractFloat, P, K} end
abstract type AbstractDataDynamics{F, Di, P, Do, K} <: Dynamics{F, P, K} end

Base.size(::AbstractDataDynamics{F, Di, P, Do, K}) where {F, Di, P, Do, K} = (Di, P, Do, K)
Base.size(dynamics::Dynamics, i::Int) = size(dynamics)[i]
Base.eltype(::Dynamics{F}) where {F} = F

"""
    DataDynamics{F, Di, P, Do, K}

Data dynamics where the propagator consumes only the phase coordinates produced
by the encoder. `Di = indim(encoder)`, `P = outdim(encoder)`, `Do` = output vars
of the propagator, `K` = number of time-step lags.

Accepts either a [`DataPropagator`](@ref) or a [`JointDataPropagator`](@ref).
"""
struct DataDynamics{F <: AbstractFloat, Di, P, Do, K} <: AbstractDataDynamics{F, Di, P, Do, K}
    propagator::AbstractDataPropagator{F, P, Do, K}
    encoder::Encoder

    function DataDynamics(
            propagator::AbstractDataPropagator{F, P, Do, K},
            encoder::Encoder,
        ) where {F, P, Do, K}
        Di = indim(encoder)
        outdim(encoder) == P || throw(
            DimensionMismatch(
                "encoder outdim $(outdim(encoder)) must equal propagator phase dim P=$P"
            )
        )
        Di ≥ Do || throw(ArgumentError("indim(encoder)=$Di must be ≥ propagator output Do=$Do"))
        all(propagator.vars .≤ Di) ||
            throw(ArgumentError("propagator vars exceed indim(encoder)=$Di"))
        return new{F, Di, P, Do, K}(propagator, encoder)
    end
end

"""
    ExtendedDataDynamics{F, Di, P, Do, K}

Data dynamics where the propagator's input is the *concatenation* of the
standardized raw data and the phase coordinates (size `Di + P`). Use
`Propagator(emb, Y; extend=true)` to build the compatible propagator.
"""
struct ExtendedDataDynamics{F <: AbstractFloat, Di, P, Do, K} <: AbstractDataDynamics{F, Di, P, Do, K}
    propagator::AbstractDataPropagator{F, Pe, Do, K} where {Pe}
    encoder::Encoder

    function ExtendedDataDynamics(
            propagator::AbstractDataPropagator{F, Pe, Do, K},
            encoder::Encoder,
        ) where {F, Pe, Do, K}
        Di = indim(encoder)
        P = outdim(encoder)
        Pe == Di + P || throw(
            DimensionMismatch(
                "propagator phase dim Pe=$Pe must equal indim + outdim = $(Di + P)"
            )
        )
        Do ≤ Di || throw(ArgumentError("propagator output Do=$Do must be ≤ indim(encoder)=$Di"))
        all(propagator.vars .≤ Di) ||
            throw(ArgumentError("propagator vars exceed indim(encoder)=$Di"))
        return new{F, Di, P, Do, K}(propagator, encoder)
    end
end


#==================#
#= Phase dynamics =#
#==================#

"""
    PhaseDynamics{F, P, D, K}

Phase-space dynamics: a phase propagator that advances the phase coordinates,
plus a decoder that maps phase back to (a subset of) the data variables.
"""
struct PhaseDynamics{F <: AbstractFloat, P, D, K} <: Dynamics{F, P, K}
    propagator::AbstractPhasePropagator{F, P, K}
    decoder::Decoder{F, P, D}

    function PhaseDynamics(
            propagator::AbstractPhasePropagator{F, P, K},
            decoder::Decoder{F, P, D},
        ) where {F, P, D, K}
        return new{F, P, D, K}(propagator, decoder)
    end
end

Base.size(::PhaseDynamics{F, P, D, K}) where {F, P, D, K} = (P, D, K)


#=========================#
#= Dynamics constructors =#
#=========================#

"""
    Dynamics(propagator, encoder::Encoder) -> DataDynamics or ExtendedDataDynamics
    Dynamics(propagator, decoder::Decoder) -> PhaseDynamics

Dispatch to [`DataDynamics`](@ref) / [`ExtendedDataDynamics`](@ref) (when
`encoder` is supplied) or [`PhaseDynamics`](@ref) (when `decoder` is supplied).

Pass an [`ExtendedDataPropagator`](@ref) or [`JointExtendedDataPropagator`](@ref)
as `propagator` to obtain `ExtendedDataDynamics`; any other
`AbstractDataPropagator` gives `DataDynamics`.
"""
Dynamics(propagator::JointExtendedDataPropagator, encoder::Encoder) = ExtendedDataDynamics(propagator, encoder)
Dynamics(propagator::ExtendedDataPropagator, encoder::Encoder) = ExtendedDataDynamics(propagator, encoder)
Dynamics(propagator::AbstractDataPropagator, encoder::Encoder) = DataDynamics(propagator, encoder)
Dynamics(propagator::AbstractPhasePropagator, decoder::Decoder) = PhaseDynamics(propagator, decoder)

Dynamics(p::JointExtendedDataPropagator, emb::Embedding) = Dynamics(p, emb.encoder)
Dynamics(p::ExtendedDataPropagator, emb::Embedding) = Dynamics(p, emb.encoder)
Dynamics(p::AbstractDataPropagator, emb::Embedding) = Dynamics(p, emb.encoder)

# Type-promotion: DataDynamics(ExtendedDataPropagator, enc) → ExtendedDataDynamics
DataDynamics(p::JointExtendedDataPropagator, enc::Encoder) = ExtendedDataDynamics(p, enc)
DataDynamics(p::ExtendedDataPropagator, enc::Encoder) = ExtendedDataDynamics(p, enc)
