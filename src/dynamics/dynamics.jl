#=================#
#= Data dynamics =#
#=================#

abstract type Dynamics{P, T} end
abstract type DataDynamics{I, P, O, T} <: Dynamics{P, T} end

Base.size(::DataDynamics{I, P, O, T}) where {I, P, O, T} = (I, P, O, T)
Base.size(dyn::Dynamics, i::Int) = size(dyn)[i]

struct SimpleDataDynamics{I, P, O, T} <: DataDynamics{I, P, O, T}
    enc::Encoder
    prop::DataPropagator{P, O, T}

    function SimpleDataDynamics(
        enc::Encoder,
        prop::DataPropagator{P, O, T},
    ) where {P, O, T}
        I = indim(enc)
        outdim(enc) == P || throw(DimensionMismatch(
            "encoder outdim $(outdim(enc)) must equal propagator phase dim P=$P"
        ))
        I ≥ O || throw(ArgumentError("indim(enc)=$I must be ≥ propagator output O=$O"))
        all(prop.vars .≤ I) ||
            throw(ArgumentError("propagator vars exceed indim(enc)=$I"))

        new{I, P, O, T}(enc, prop)
    end
end

struct ExtendedDataDynamics{I, P, O, T} <: DataDynamics{I, P, O, T}
    enc::Encoder
    prop::DataPropagator{Q, O, T} where Q

    function ExtendedDataDynamics(
        enc::Encoder,
        prop::DataPropagator{Q, O, T},
    ) where {Q, O, T}
        I = indim(enc)
        P = outdim(enc)
        Q == I + P || throw(DimensionMismatch(
            "propagator phase dim Q=$Q must equal indim(enc) + outdim(enc) = $(I + P)"
        ))
        O ≤ I || throw(ArgumentError("propagator output O=$O must be ≤ indim(enc)=$I"))
        all(prop.vars .≤ I) ||
            throw(ArgumentError("propagator vars exceed indim(enc)=$I"))

        new{I, P, O, T}(enc, prop)
    end
end

function DataDynamics(enc::Encoder, prop::DataPropagator{Q, O, T}) where {Q, O, T}
    I = indim(enc)
    P = outdim(enc)
    if Q == P
        SimpleDataDynamics(enc, prop)
    elseif Q == I + P
        ExtendedDataDynamics(enc, prop)
    else
        throw(DimensionMismatch(
            "propagator phase dim Q=$Q must equal P=$P or I+P=$(I + P)"
        ))
    end
end


#==================#
#= Phase dynamics =#
#==================#

struct PhaseDynamics{P, D, T} <: Dynamics{P, T}
    prop::PhasePropagator{P, T}
    dec::Decoder{P, D}

    function PhaseDynamics(
        prop::PhasePropagator{P, T},
        dec::Decoder{P, D},
    ) where {P, D, T}
        new{P, D, T}(prop, dec)
    end
end

Base.size(::PhaseDynamics{P, D, T}) where {P, D, T} = (P, D, T)
Base.size(dyn::PhaseDynamics, i::Int) = size(dyn)[i]


#=========================#
#= Dynamics constructors =#
#=========================#

Dynamics(enc::Encoder, prop::DataPropagator) = DataDynamics(enc, prop)
Dynamics(prop::PhasePropagator, dec::Decoder) = PhaseDynamics(prop, dec)
