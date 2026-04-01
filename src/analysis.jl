#=========================#
#= Trajectory statistics =#
#=========================#

function get_stats(X::AbstractMatrix{<:Real}, sig::AbstractVector{<:Real})
    @assert all(0 .≤ sig .≤ 1) "Invalid percentile(s)."
    sig = sort(sig)
    α = (1 .- sig)/2
    μ = mean(X, dims=2)[:]
    σ = std(X, dims=2)[:]
    m = median(X, dims=2)[:]
    l = [quantile.(eachrow(X), a) for a ∈ α]
    u = [quantile.(eachrow(X), 1-a) for a ∈ α]
    n = size(X, 2)

    return (μ=μ, σ=σ, m=m, l=l, u=u, n=n, sig=sig)
end
get_stats(x::AbstractVector{<:Real}, sig::AbstractVector{<:Real}) = begin
    stats = get_stats(x', sig)
    stats = (stats..., μ=stats.μ[1], σ=stats.σ[1], m=stats.m[1], l=first.(stats.l), u=first.(stats.u))
end


#===========================#
#= Weighted interval score =#
#===========================#

function score(y::Real, l::Real, u::Real, α::Real)
    @assert 0 ≤ α ≤ 1
    @assert y ≥ 0
    @assert 0 ≤ l ≤ u
    if α == 1 @assert l == u end

    return α == 1 ? abs(l-y) : u-l + 2/α*((l-y)*(y ≤ l) + (y-u)*(y > u))
end
function wis(
    y::Real,
    m::Real,
    l::AbstractVector{<:Real},
    u::AbstractVector{<:Real},
    α::AbstractVector{<:Real},
    w::Function=α -> α/2
)
    @assert 1 ∉ α
    @assert length(α) == length(l) == length(u)
    perm = unique(i -> α[i], eachindex(α))
    α, l, u = α[perm], l[perm], u[perm]
    perm = sortperm(α)
    α, l, u = [α[perm]; 1], [l[perm]; m], [u[perm]; m]

    return 1/(length(α)-1+1/2) * sum(w.(α) .* score.(y, l, u, α))
end
wis(
    y::AbstractVector{<:Real},
    m::Real,
    l::AbstractVector{<:Real},
    u::AbstractVector{<:Real},
    α::AbstractVector{<:Real},
    w::Function=α -> α/2
) = wis.(y, m, Ref(l), Ref(u), Ref(α), w)
wis(
    y::AbstractVector{<:Real},
    m::AbstractVector{<:Real},
    l::Vector{<:AbstractVector{<:Real}},
    u::Vector{<:AbstractVector{<:Real}},
    α::AbstractVector{<:Real},
    w::Function=α -> α/2
) = begin
    l = hcat(l...)'[:, :]
    u = hcat(u...)'[:, :]
    @assert length(y) == length(m) == size(l, 2) == size(u, 2)
    wis.(y, m, eachcol(l), eachcol(u), Ref(α), w)
end
wis(y::AbstractVector{<:Real}, stats::NamedTuple, w::Function=α -> α/2) = wis(y, stats.m, stats.l, stats.u, 1 .- stats.sig, w)
wis(y::AbstractVector{<:Real}, cast::Forecast, w::Function=α -> α/2) = begin
    @assert length(cast) == 1
    wis(y, cast.stats, w)
end
wis(Y::AbstractMatrix{<:Real}, cast::Forecast, w::Function=α -> α/2) = begin
    @assert length(cast) == size(Y, 1)
    hcat(wis.(eachrow(Y), cast, w)...)'[:, :]
end
