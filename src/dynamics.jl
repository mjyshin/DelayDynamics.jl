#====================#
#= Dynamics objects =#
#====================#

abstract type Dynamics end

struct PhaseDynamics <: Dynamics
    emb::Embedding
    prop::Propagator
    function PhaseDynamics(emb::Embedding, prop::Propagator)
        @assert emb.dims_in  == prop.dims_out  "Data dimensions mismatch."
        @assert emb.dims_out == prop.dims_in   "Phase dimensions mismatch."
        new(emb, prop)
    end
end

struct FilteredDynamics <: Dynamics
    phase::PhaseDynamics
    filt::Filter
    function FilteredDynamics(phase::PhaseDynamics, filt::Filter)
        @assert phase.emb.dims_out == filt.dims_in "Phase dimensions mismatch."    # phase dims
        new(phase, filt)
    end
end
