#===================#
#= Forecast struct =#
#===================#

struct Forecast{N, D, T, S}
    samples::AbstractArray{<:Real, M} where M
    stats::Stats{N, D, T, S}

    function Forecast(
        samples::AbstractArray{<:Real, M},
        stats::Stats{N, D, T, S}
    ) where {N, D, T, S, M}
        @assert M == N + 1 "Data dimensions mismatch."
        @assert size(samples)[end] == stats.n_samples "Sample size mismatch."
        if !iszero(N)
            @assert size(samples)[end-1] == T "Number of time points mismatch."
            if N == 2
                @assert size(samples, 1) == D "Variable size mismatch."
            end
        end

        new{N, D, T, S}(samples, stats)
    end
end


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
function Base.:+(cast1::Forecast{N, D, T, S}, cast2::Forecast{N, D, T, S}) where {N, D, T, S}
    sig = union(cast1.stats.sig, cast2.stats.sig)
    return Forecast(cat(cast1.samples, cast2.samples, dims=N+1), sig=sig)
end


#=====================#
#= Utility functions =#
#=====================#

Base.length(cast::Forecast) = length(cast.stats)
Base.getindex(cast::Forecast{N, D, T, S}, i::Union{Int, AbstractVector{Int}}) where {N, D, T, S} = begin
    checkbounds(cast, i)
    N == 2 ?    # multi var, multi time
        Forecast(cast.samples[i, :, :], cast.stats[i]) :
    N == 1 ?    # single var, multi time
        Forecast(cast.samples[i, :], cast.stats[i]) :
    cast    # scalar
end
