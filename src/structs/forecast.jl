#===================#
#= Forecast struct =#
#===================#

struct Forecast
    samples::AbstractArray{<:Real}
    stats::Stats
    function Forecast(samples::AbstractArray{<:Real}, stats::Stats)
        @assert 1 ≤ ndims(samples) ≤ 3 "Invalid data dimensions."
        @assert ndims(samples) == ndims(stats.l) "Data dimensions mismatch."
        @assert size(samples)[end] == stats.n_samples "Sample size mismatch."
        new(samples, stats)
    end
end
Forecast(stats::Stats, samples::AbstractArray{<:Real}) = Forecast(samples, stats)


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
function Base.:+(cast1::Forecast, cast2::Forecast)
    @assert ndims(cast1.samples) == ndims(cast2.samples) "Dimensions mismatch."
    sig = union(cast1.stats.sig, cast2.stats.sig)
    return Forecast(cat(cast1.samples, cast2.samples, dims=ndims(cast1.samples)), sig=sig)
end


#=====================#
#= Utility functions =#
#=====================#

Base.ndims(cast::Forecast) = ndims(cast.stats)
Base.length(cast::Forecast) = ndims(cast) == 0 ? 1 : size(cast.samples, 1)
Base.getindex(cast::Forecast, i::Union{Int, AbstractVector{Int}}) = begin
    checkbounds(cast, i)
    ndims(cast) == 2 ?    # multi var, multi time
        Forecast(cast.samples[i, :, :], cast.stats[i]) :
    ndims(cast) == 1 ?    # single var, multi time
        Forecast(cast.samples[i, :], cast.stats[i]) :
    cast    # scalar
end
