#====================#
#= Dynamics objects =#
#====================#

abstract type Dynamics end

struct PhaseDynamics <: Dynamics
    emb::Embedding
    prop::Propagator
end

struct FilteredDynamics <: Dynamics
    phase::PhaseDynamics
    filt::Filter
end
