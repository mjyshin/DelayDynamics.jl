#=================#
#= Data dynamics =#
#=================#

abstract type Dynamics end

struct DataDynamics <: Dynamics
    prop::DataPropagator
    enc::Encoder
    extend::Bool
    dims_data::Int
    dims_phase::Int
    function DataDynamics(
        prop::DataPropagator,
        enc::Encoder,
        extend::Bool,
        dims_data::Int,
        dims_phase::Int
    )
        @assert dims_data == enc.dims_data  == prop.dims_data "Data dimensions mismatch."
        @assert dims_phase == prop.dims_phase "Phase dimensions mismatch."
        if extend @assert dims_phase == enc.dims_data + enc.dims_phase
        else @assert dims_phase == enc.dims_phase
        end
        new(prop, enc, extend, dims_data, dims_phase)
    end
end
DataDynamics(prop::DataPropagator, enc::Encoder) = begin
    DataDynamics(prop, enc, prop.dims_phase ≠ enc.dims_phase, prop.dims_data, prop.dims_phase)
end


#==================#
#= Phase dynamics =#
#==================#

struct PhaseDynamics <: Dynamics
    prop::PhasePropagator
    dec::Decoder
    dims_phase::Int
    function PhaseDynamics(
        prop::PhasePropagator,
        dec::Decoder,
        dims_phase::Int
    )
        @assert dims_phase == prop.dims_phase == dec.dims_phase "Phase dimensions mismatch."
        new(prop, dec, dims_phase)
    end
end
PhaseDynamics(prop::PhasePropagator, dec::Decoder) = PhaseDynamics(prop, dec, prop.dims_phase)
