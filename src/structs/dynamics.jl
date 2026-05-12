#=================#
#= Data dynamics =#
#=================#

abstract type Dynamics{P, T} end
abstract type DataDynamics{I, P, O, T} <: Dynamics{P, T} end

Base.size(::DataDynamics{I, P, O, T}) where {I, P, O, T} = (I, P, O, T)
Base.size(dyn::Dynamics, i::Int) = size(dyn)[i]

struct SimpleDataDynamics{I, P, O, T} <: DataDynamics{I, P, O, T}
    enc::Encoder{I, P}
    prop::DataPropagator{P, O, T}

    function SimpleDataDynamics(
        enc::Encoder{I, P},
        prop::DataPropagator{P, O, T}
    ) where {I, P, O, T}
        @assert I ≥ O
        @assert all(prop.vars .≤ I)

        new{I, P, O, T}(enc, prop)
    end
end
struct ExtendedDataDynamics{I, P, O, T} <: DataDynamics{I, P, O, T}
    enc::Encoder{I, P}
    prop::DataPropagator{Q, O, T} where Q

    function ExtendedDataDynamics(
        enc::Encoder{I, P},
        prop::DataPropagator{Q, O, T}
    ) where {I, P, Q, O, T}
        @assert Q == I + P
        @assert O ≤ I
        @assert all(prop.vars .≤ I)

        new{I, P, O, T}(enc, prop)
    end
end

DataDynamics(enc::Encoder{I, P}, prop::DataPropagator{Q, O, T}) where {I, P, Q, O, T} = begin
    if Q == P
        SimpleDataDynamics(enc, prop)
    elseif Q == I + P
        ExtendedDataDynamics(enc, prop)
    else
        throw(DimensionMismatch("prop phase dim $Q must equal P = $P or I + P = $(I + P)."))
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
        dec::Decoder{P, D}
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
