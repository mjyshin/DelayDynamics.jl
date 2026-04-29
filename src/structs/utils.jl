#============================#
#= Common utility functions =#
#============================#

Base.firstindex(x::Union{Stats, Forecast}) = 1
Base.lastindex(x::Union{Stats, Forecast}) = length(x)
Base.checkbounds(x::Union{Stats, Forecast}, i::Int) = begin
    if i < firstindex(x) || i > lastindex(x)
        throw(BoundsError(x, i))
    end
end
Base.checkbounds(x::Union{Stats, Forecast}, i::AbstractVector{Int}) = begin
    if any(i .< firstindex(x)) || any(i .> lastindex(x))
        throw(BoundsError(x, i))
    end
end
# Base.getindex(x::Union{PhaseEmbedding, PhaseSpace, PhasePropagator, PhaseDynamics}, i::Int) = begin
#     checkbounds(x, i)
#     x
# end
Base.iterate(x::Union{Stats, Forecast}) = (x[1], 2)
Base.iterate(x::Union{Stats, Forecast}, i::Int) = i > length(x) ? nothing : (x[i], i+1)
