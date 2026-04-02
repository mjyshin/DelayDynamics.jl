#====================#
#= Dynamics objects =#
#====================#

abstract type Dynamics end

struct PhaseDynamics <: Dynamics
    emb::Embedding
    prop::Propagator
    function PhaseDynamics(emb::Embedding, prop::Propagator)
        @assert emb.dims_data  == prop.dims_data  "Data dimensions mismatch."
        @assert emb.dims_phase == prop.dims_phase   "Phase dimensions mismatch."
        new(emb, prop)
    end
end

struct FilteredDynamics <: Dynamics
    phase::PhaseDynamics
    filt::Filter
    function FilteredDynamics(phase::PhaseDynamics, filt::Filter)
        @assert phase.emb.dims_data == filt.dims_data "Data dimensions mismatch."
        @assert phase.emb.dims_phase == filt.dims_phase "Phase dimensions mismatch."
        new(phase, filt)
    end
end
