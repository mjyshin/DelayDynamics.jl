#===================#
#= Forecast struct =#
#===================#

struct Forecast{N}
    samples::AbstractArray{<:Real, M} where M
    stats::Stats{N}

    function Forecast(samples::AbstractArray{<:Real, M}, stats::Stats{N}) where {N, M}
        @assert M == N + 1 "Data size mismatch."
        @assert size(samples)[end] == stats.n_samples "Sample size mismatch."

        new{N}(samples, stats)
    end
end
# Forecast(samples::AbstractArray{<:Real, N+1}, stats::Stats{N}) where N = Forecast{N}(samples, stats)


#======================#
#= Construct forecast =#
#======================#

Stats(cast::Forecast, f::Function=identity; sig::AbstractVector{<:Real}=cast.stats.sig) = begin
    f == identity && sig == cast.stats.sig ? cast.stats : Stats(f.(cast.samples), sig=sig)
end

function Forecast(
    samples::AbstractArray{<:Real},
    f::Function=identity;
    sig::AbstractVector{<:Real}=[0.1:0.1:0.9; 0.95; 0.98]
)
    samples = f.(samples)
    stats = Stats(samples, sig=sig)
    return Forecast(samples, stats)
end
Forecast(cast::Forecast, f::Function=identity; sig::AbstractVector{<:Real}=cast.stats.sig) = begin
    f == identity && sig == cast.stats.sig ? cast : Forecast(cast.samples, f, sig=sig)
end
function Base.:+(cast1::Forecast{N}, cast2::Forecast{N}) where N
    sig = union(cast1.stats.sig, cast2.stats.sig)
    return Forecast(cat(cast1.samples, cast2.samples, dims=N+1), sig=sig)
end


#=====================#
#= Utility functions =#
#=====================#

# Base.ndims(cast::Forecast) = ndims(cast.stats)
Base.length(cast::Forecast) = length(cast.stats)
Base.getindex(cast::Forecast{N}, i::Union{Int, AbstractVector{Int}}) where N = begin
    checkbounds(cast, i)
    N == 2 ?    # multi var, multi time
        Forecast(cast.samples[i, :, :], cast.stats[i]) :
    N == 1 ?    # single var, multi time
        Forecast(cast.samples[i, :], cast.stats[i]) :
    cast    # scalar
end
