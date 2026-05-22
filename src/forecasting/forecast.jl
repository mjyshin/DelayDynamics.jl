#=====================#
#= Statistics struct =#
#=====================#

struct Stats{N, D, T, S}
    μ::Union{Real, AbstractVecOrMat{<:Real}}
    σ::Union{Real, AbstractVecOrMat{<:Real}}
    m::Union{Real, AbstractVecOrMat{<:Real}}
    l::AbstractArray{<:Real, M} where M
    u::AbstractArray{<:Real, M} where M
    n_samples::Int
    sig::AbstractVector{<:Real}

    function Stats{N, D, T, S}(
        μ::Union{Real, AbstractVecOrMat{<:Real}},
        σ::Union{Real, AbstractVecOrMat{<:Real}},
        m::Union{Real, AbstractVecOrMat{<:Real}},
        l::AbstractArray{<:Real, M},
        u::AbstractArray{<:Real, M},
        n_samples::Int,
        sig::AbstractVector{<:Real}
    ) where {N, D, T, S, M}
        @assert ndims(m) == N "Data size mismatch."
        @assert M == N + 1 "Data size mismatch."
        @assert size(μ) == size(σ) == size(m) "Data size mismatch."
        @assert size(l) == size(u) "Data size mismatch."
        if !iszero(N)
            if isone(N)
                @assert length(m) == size(l, 1) == T "Data size mismatch."
            else
                @assert size(m) == size(l)[1:2] == (D, T) "Data size mismatch."
            end
        end
        @assert length(sig) == length(unique(sig)) "Repeated PIs."
        @assert size(l)[end] == size(u)[end] == length(sig) == S "Incomplete PIs."
        @assert n_samples > 0 "Invalid sample size."
        @assert all(0 .< sig .≤ 1) "Invalid percentile(s)."

        new{N, D, T, S}(μ, σ, m, l, u, n_samples, sig)
    end
end
Stats(
    μ::Real,
    σ::Real,
    m::Real,
    l::AbstractVector{<:Real},
    u::AbstractVector{<:Real},
    n_samples::Int,
    sig::AbstractVector{<:Real},
) = Stats{0, 1, 1, length(sig)}(μ, σ, m, l, u, n_samples, sig)
Stats(
    μ::AbstractVector{<:Real},
    σ::AbstractVector{<:Real},
    m::AbstractVector{<:Real},
    l::AbstractMatrix{<:Real},
    u::AbstractMatrix{<:Real},
    n_samples::Int,
    sig::AbstractVector{<:Real},
) = Stats{1, 1, length(μ), length(sig)}(μ, σ, m, l, u, n_samples, sig)
Stats(
    μ::AbstractMatrix{<:Real},
    σ::AbstractMatrix{<:Real},
    m::AbstractMatrix{<:Real},
    l::AbstractArray{<:Real, 3},
    u::AbstractArray{<:Real, 3},
    n_samples::Int,
    sig::AbstractVector{<:Real},
) = Stats{2, size(μ, 1), size(μ, 2), length(sig)}(μ, σ, m, l, u, n_samples, sig)


#======================#
#= Compute statistics =#
#======================#

function Stats(x::AbstractVector{<:Real}; sig::AbstractVector{<:Real}=[0.1:0.1:0.9; 0.95; 0.98])
    sig = sort(unique(sig))
    α = (1 .- sig)/2
    μ = mean(x)
    σ = std(x)
    m = median(x)
    l = quantile.(Ref(x), α)
    u = quantile.(Ref(x), 1 .- α)
    n_samples = length(x)

    return Stats(μ, σ, m, l, u, n_samples, sig)
end
function Stats(X::AbstractMatrix{<:Real}; sig::AbstractVector{<:Real}=[0.1:0.1:0.9; 0.95; 0.98])
    stats = Stats.(eachrow(X), sig=sig)
    μ = getfield.(stats, :μ)
    σ = getfield.(stats, :σ)
    m = getfield.(stats, :m)
    l = hcat(getfield.(stats, :l)...)'[:, :]
    u = hcat(getfield.(stats, :u)...)'[:, :]
    n_samples = size(X, 2)

    return Stats(μ, σ, m, l, u, n_samples, sig)
end
function Stats(X::AbstractArray{<:Real, 3}; sig::AbstractVector{<:Real}=[0.1:0.1:0.9; 0.95; 0.98])
    stats = Stats.(eachslice(X, dims=1), sig=sig)
    μ = hcat(getfield.(stats, :μ)...)'[:, :]
    σ = hcat(getfield.(stats, :σ)...)'[:, :]
    m = hcat(getfield.(stats, :m)...)'[:, :]
    l = permutedims(cat(getfield.(stats, :l)..., dims=3), (3, 1, 2))
    u = permutedims(cat(getfield.(stats, :u)..., dims=3), (3, 1, 2))
    n_samples = size(X, 3)

    return Stats(μ, σ, m, l, u, n_samples, sig)
end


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

Base.length(::Stats{N, D, T, S}) where {N, D, T, S} = N == 0 ? 1 : N == 1 ? T : D
Base.length(cast::Forecast) = length(cast.stats)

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
Base.iterate(x::Union{Stats, Forecast}) = (x[1], 2)
Base.iterate(x::Union{Stats, Forecast}, i::Int) = i > length(x) ? nothing : (x[i], i+1)

Base.getindex(stats::Stats{N, D, T, S}, i::Union{Int, AbstractVector{Int}}) where {N, D, T, S} = begin
    checkbounds(stats, i)
    N == 2 ?    # multi var, multi time
        Stats(stats.μ[i, :], stats.σ[i, :], stats.m[i, :], stats.l[i, :, :], stats.u[i, :, :], stats.n_samples, stats.sig) :
    N == 1 ?    # single var, multi time
        Stats(stats.μ[i], stats.σ[i], stats.m[i], stats.l[i, :], stats.u[i, :], stats.n_samples, stats.sig) :
    stats    # scalar
end
Base.getindex(cast::Forecast{N, D, T, S}, i::Union{Int, AbstractVector{Int}}) where {N, D, T, S} = begin
    checkbounds(cast, i)
    N == 2 ?    # multi var, multi time
        Forecast(cast.samples[i, :, :], cast.stats[i]) :
    N == 1 ?    # single var, multi time
        Forecast(cast.samples[i, :], cast.stats[i]) :
    cast    # scalar
end
