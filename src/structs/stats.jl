#=====================#
#= Statistics struct =#
#=====================#

struct Stats
    μ::Union{Real, AbstractVecOrMat{<:Real}}
    σ::Union{Real, AbstractVecOrMat{<:Real}}
    m::Union{Real, AbstractVecOrMat{<:Real}}
    l::AbstractArray{<:Real}
    u::AbstractArray{<:Real}
    n_samples::Int
    sig::AbstractVector{<:Real}
    function Stats(
        μ::Union{Real, AbstractVecOrMat{<:Real}},
        σ::Union{Real, AbstractVecOrMat{<:Real}},
        m::Union{Real, AbstractVecOrMat{<:Real}},
        l::AbstractArray{<:Real},
        u::AbstractArray{<:Real},
        n_samples::Int,
        sig::AbstractVector{<:Real}
    )
        @assert size(μ) == size(σ) == size(m) && size(l) == size(u) && ndims(m) == ndims(l) - 1  "Data size mismatch."
        if ndims(m) == 2
            @assert size(m) == size(l)[1:2] "Data size mismatch."
        elseif ndims(m) == 1
            @assert length(m) == size(l)[1] "Data size mismatch."
        end
        @assert length(sig) == length(unique(sig)) "Repeated PIs."
        @assert size(l)[end] == size(u)[end] == length(sig) "Incomplete PIs."
        @assert n_samples > 0 "Invalid sample size."
        @assert all(0 .< sig .≤ 1) "Invalid percentile(s)."
        new(μ, σ, m, l, u, n_samples, sig)
    end
end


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


#=====================#
#= Utility functions =#
#=====================#

Base.ndims(stats::Stats) = ndims(stats.μ)
Base.length(stats::Stats) = ndims(stats) == 2 ? size(stats.μ, 1) : ndims(stats) == 1 ? length(stats.μ) : 1
Base.getindex(stats::Stats, i::Union{Int, AbstractVector{Int}}) = begin
    checkbounds(stats, i)
    ndims(stats) == 2 ?    # multi var, multi time
        Stats(stats.μ[i, :], stats.σ[i, :], stats.m[i, :], stats.l[i, :, :], stats.u[i, :, :], stats.n_samples, stats.sig) :
    ndims(stats) == 1 ?    # single var, multi time
        Stats(stats.μ[i], stats.σ[i], stats.m[i], stats.l[i, :], stats.u[i, :], stats.n_samples, stats.sig) :
    stats    # scalar
end
