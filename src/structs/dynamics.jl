#===================#
#= Simple dynamics =#
#===================#

abstract type Dynamics end

struct PhaseDynamics <: Dynamics
    emb::PhaseEmbedding
    prop::PhasePropagator
    dims_data::Int
    dims_phase::Int
    function PhaseDynamics(
        emb::PhaseEmbedding,
        prop::PhasePropagator,
        dims_data::Int,
        dims_phase::Int
    )
        @assert dims_data == emb.dims_data  == prop.dims_data "Data dimensions mismatch."
        @assert dims_phase == emb.dims_phase == prop.dims_phase "Phase dimensions mismatch."
        new(emb, prop, dims_data, dims_phase)
    end
end
PhaseDynamics(emb::PhaseEmbedding, prop::PhasePropagator) = PhaseDynamics(emb, prop, emb.dims_data, emb.dims_phase)
PhaseDynamics(prop::PhasePropagator, emb::PhaseEmbedding) = PhaseDynamics(emb, prop)


#====================#
#= Chained dynamics =#
#====================#

struct ChainedDynamics <: Dynamics
    emb::ChainedEmbedding
    prop::ChainedPropagator
    dims_data::Int
    dims_phase::AbstractVector{Int}
    function ChainedDynamics(
        emb::ChainedEmbedding,
        prop::ChainedPropagator,
        dims_data::Int,
        dims_phase::AbstractVector{Int}
    )
        @assert length(emb) == length(prop) "Dynamics chain length mismatch."
        @assert dims_data == emb.dims_data == prop.dims_data "Data dimensions mismatch."
        @assert dims_phase == emb.dims_phase == prop.dims_phase "Phase dimensions mismatch."
        if length(emb) == 1 return PhaseDynamics(emb[1], prop[1], dims_data, dims_phase) end
        new(emb, prop, dims_data, dims_phase)
    end
end
ChainedDynamics(emb::ChainedEmbedding, prop::ChainedPropagator) = ChainedDynamics(emb, prop, emb.dims_data, emb.dims_phase)
ChainedDynamics(prop::ChainedPropagator, emb::ChainedEmbedding) = ChainedDynamics(emb, prop)

Dynamics(emb::PhaseEmbedding, prop::PhasePropagator) = PhaseDynamics(emb, prop)
Dynamics(prop::PhasePropagator, emb::PhaseEmbedding) = Dynamics(emb, prop)
Dynamics(emb::ChainedEmbedding, prop::ChainedPropagator) = ChainedDynamics(emb, prop)
Dynamics(prop::ChainedPropagator, emb::ChainedEmbedding) = Dynamics(emb, prop)


#=====================#
#= Utility functions =#
#=====================#

Base.getindex(dyn::ChainedDynamics, i::Int) = PhaseDynamics(dyn.emb[i], dyn.prop[i])
Base.getindex(dyn::ChainedDynamics, i::AbstractVector{Int}) = ChainedDynamics(dyn.emb[i], dyn.prop[i])
