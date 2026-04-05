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
    μ = getindex.(stats, :μ)
    σ = getindex.(stats, :σ)
    m = getindex.(stats, :m)
    l = hcat(getindex.(stats, :l)...)'[:, :]
    u = hcat(getindex.(stats, :u)...)'[:, :]
    n_samples = size(X, 2)

    return Stats(μ, σ, m, l, u, n_samples, sig)
end
function Stats(X::AbstractArray{<:Real}; sig::AbstractVector{<:Real}=[0.1:0.1:0.9; 0.95; 0.98])
    @assert ndims(X) == 3 "Invalid data dimensions."
    stats = Stats.(eachslice(X, dims=1), sig=sig)
    μ = hcat(getindex.(stats, :μ)...)'[:, :]
    σ = hcat(getindex.(stats, :σ)...)'[:, :]
    m = hcat(getindex.(stats, :m)...)'[:, :]
    l = permutedims(cat(getindex.(stats, :l)..., dims=3), (3, 1, 2))
    u = permutedims(cat(getindex.(stats, :u)..., dims=3), (3, 1, 2))
    n_samples = size(X, 3)

    return Stats(μ, σ, m, l, u, n_samples, sig)
end
Stats(cast::Forecast, f::Function=identity; sig::AbstractVector{<:Real}=cast.stats.sig) = begin
    f == identity && sig == cast.stats.sig ? cast.stats : Stats(f.(cast.samples), sig=sig)
end

Base.ndims(stats::Stats) = ndims(stats.μ)
Base.length(stats::Stats) = ndims(stats) == 2 ? size(stats.μ, 1) : ndims(stats) == 1 ? length(stats.μ) : 1
Base.firstindex(stats::Stats) = 1
Base.lastindex(stats::Stats) = length(stats)
Base.getindex(stats::Stats, key::Symbol) = getfield(stats, key)
Base.getindex(stats::Stats, i::Union{Int, AbstractVector{Int}}) = begin
    ndims(stats) == 2 ?
        Stats(stats.μ[i, :], stats.σ[i, :], stats.m[i, :], stats.l[i, :, :], stats.u[i, :, :], stats.n_samples, stats.sig) :
    ndims(stats) == 1 ?
        Stats(stats.μ[i], stats.σ[i], stats.m[i], stats.l[i, :], stats.u[i, :], stats.n_samples, stats.sig) :
    Stats(stats.μ[i], stats.σ[i], stats.m[i], stats.l[:, i], stats.u[:, i], stats.n_samples, stats.sig)
end
Base.iterate(stats::Stats) = (stats[1], 2)
Base.iterate(stats::Stats, i::Int) = i > length(stats) ? nothing : (stats[i], i+1)
