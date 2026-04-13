#============================#
#= Common utility functions =#
#============================#

Base.length(x::Union{PhaseEmbedding, PhaseSpace, PhasePropagator, PhaseDynamics}) = 1
Base.length(x::Union{EnsembleEmbedding, EnsembleSpace, EnsemblePropagator, EnsembleDynamics}) = length(x.dims_phase)
Base.firstindex(x::Union{Embedding, Space, Propagator, Dynamics, Stats, Forecast}) = 1
Base.lastindex(x::Union{Embedding, Space, Propagator, Dynamics, Stats, Forecast}) = length(x)
Base.checkbounds(x::Union{Embedding, Space, Propagator, Dynamics, Stats, Forecast}, i::Int) = begin
    if i < firstindex(x) || i > lastindex(x)
        throw(BoundsError(x, i))
    end
end
Base.checkbounds(x::Union{EnsembleEmbedding, EnsembleSpace, EnsemblePropagator, EnsembleDynamics}, i::AbstractVector{Int}) = begin
    if any(i .< firstindex(x)) || any(i .> lastindex(x))
        throw(BoundsError(x, i))
    end
end
Base.getindex(x::Union{PhaseEmbedding, PhaseSpace, PhasePropagator, PhaseDynamics}, i::Int) = begin
    checkbounds(x, i)
    x
end
Base.iterate(x::Union{Embedding, Space, Propagator, Dynamics, Stats, Forecast}) = (x[1], 2)
Base.iterate(x::Union{Embedding, Space, Propagator, Dynamics, Stats, Forecast}, i::Int) = i > length(x) ? nothing : (x[i], i+1)
