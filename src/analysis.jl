function get_stats(X::AbstractMatrix{<:Real}, sig::AbstractVector{<:Real}=[0.5, 0.9])
    @assert all(0 .≤ sig .≤ 1)
    α = (1 .- sig)/2
    m = median(X, dims=2)[:]
    l = [quantile.(eachrow(X), a) for a ∈ α]
    u = [quantile.(eachrow(X), 1-a) for a ∈ α]
    return (m=m, l=l, u=u, sig=sig)
end
get_stats(x::AbstractVector{<:Real}, sig::AbstractVector{<:Real}=[0.5, 0.9]) = get_stats(x', sig)

function score(y::Real, α::Real, l::Real, u::Real)
    @assert 0 ≤ α ≤ 1
    @assert y ≥ 0
    @assert 0 ≤ l ≤ u
    if α == 1 @assert l == u end

    α == 1 ? abs(l-y) : u-l + 2/α*((l-y)*(y ≤ l) + (y-u)*(y > u))
end
function wis(y::Real, α::AbstractVector{<:Real}, l::AbstractVector{<:Real}, u::AbstractVector{<:Real}, w::AbstractVector{<:Real}=α/2)
    @assert 1 ∈ α
    @assert length(α) == length(l) == length(u) == length(w)
    perm = unique(i -> α[i], eachindex(α))
    α, l, u, w = α[perm], l[perm], u[perm], w[perm]
    perm = sortperm(α)
    α, l, u, w = α[perm], l[perm], u[perm], w[perm]
    @assert all(diff(l) .≥ 0)
    @assert all(diff(u) .≤ 0)

    1/(length(α)+1/2) * sum(w .* score.(y, α, l, u))
end
wis(
    y::AbstractVector{<:Real}, α::AbstractVector{<:Real}, l::AbstractVector{<:Real}, u::AbstractVector{<:Real}, w::AbstractVector{<:Real}=α/2
) = wis.(y, Ref(α), Ref(l), Ref(u), Ref(w))
