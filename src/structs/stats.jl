#=====================#
#= Statistics struct =#
#=====================#

struct Stats{N}
    μ::Union{Real, AbstractVecOrMat{<:Real}}
    σ::Union{Real, AbstractVecOrMat{<:Real}}
    m::Union{Real, AbstractVecOrMat{<:Real}}
    l::AbstractArray{<:Real, M} where M
    u::AbstractArray{<:Real, M} where M
    n_samples::Int
    sig::AbstractVector{<:Real}

    function Stats{N}(
        μ::Union{Real, AbstractVecOrMat{<:Real}},
        σ::Union{Real, AbstractVecOrMat{<:Real}},
        m::Union{Real, AbstractVecOrMat{<:Real}},
        l::AbstractArray{<:Real, M},
        u::AbstractArray{<:Real, M},
        n_samples::Int,
        sig::AbstractVector{<:Real}
    ) where {N, M}
        @assert ndims(m) == N "Data size mismatch."
        @assert M == N + 1 "Data size mismatch."
        @assert size(μ) == size(σ) == size(m) "Data size mismatch."
        @assert size(l) == size(u) "Data size mismatch."
        if N == 2
            @assert size(m) == size(l)[1:2] "Data size mismatch."
        elseif N == 1
            @assert length(m) == size(l)[1] "Data size mismatch."
        end
        @assert length(sig) == length(unique(sig)) "Repeated PIs."
        @assert size(l)[end] == size(u)[end] == length(sig) "Incomplete PIs."
        @assert n_samples > 0 "Invalid sample size."
        @assert all(0 .< sig .≤ 1) "Invalid percentile(s)."

        new{N}(μ, σ, m, l, u, n_samples, sig)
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
) = Stats{0}(μ, σ, m, l, u, n_samples, sig)
Stats(
    μ::AbstractVector{<:Real},
    σ::AbstractVector{<:Real},
    m::AbstractVector{<:Real},
    l::AbstractMatrix{<:Real},
    u::AbstractMatrix{<:Real},
    n_samples::Int,
    sig::AbstractVector{<:Real},
) = Stats{1}(μ, σ, m, l, u, n_samples, sig)
Stats(
    μ::AbstractMatrix{<:Real},
    σ::AbstractMatrix{<:Real},
    m::AbstractMatrix{<:Real},
    l::AbstractArray{<:Real, 3},
    u::AbstractArray{<:Real, 3},
    n_samples::Int,
    sig::AbstractVector{<:Real},
) = Stats{2}(μ, σ, m, l, u, n_samples, sig)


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

# Base.ndims(stats::Stats{N}) where N = N
Base.length(stats::Stats{N}) where N = N == 2 ? size(stats.μ, 1) : N == 1 ? length(stats.μ) : 1
Base.getindex(stats::Stats{N}, i::Union{Int, AbstractVector{Int}}) where N = begin
    checkbounds(stats, i)
    N == 2 ?    # multi var, multi time
        Stats(stats.μ[i, :], stats.σ[i, :], stats.m[i, :], stats.l[i, :, :], stats.u[i, :, :], stats.n_samples, stats.sig) :
    N == 1 ?    # single var, multi time
        Stats(stats.μ[i], stats.σ[i], stats.m[i], stats.l[i, :], stats.u[i, :], stats.n_samples, stats.sig) :
    stats    # scalar
end
