#=========================#
#= Trajectory statistics =#
#=========================#

function get_stats(X::AbstractMatrix{<:Real}, sig::AbstractVector{<:Real})
    @assert all(0 .≤ sig .≤ 1) "Invalid percentile(s)."
    sig = sort(unique(sig))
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
    @assert 0 < α ≤ 1 "Invalid α value: Must be 0 < α ≤ 1."
    @assert l ≤ u "Invalid PI: Must be l ≤ u."
    if α == 1 @assert l == u "Invalid median: Must be l = m = u for α = 1." end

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
    @assert length(α) == length(unique(α)) "Repeated α value(s)."
    @assert length(α) == length(l) == length(u) "Incomplete PIs."
    @assert 1 ∉ α "Invalid α value: Do not include median (α = 1) in PIs."
    @assert all(l .≤ m .≤ u) "Invalid PI(s): Must be l ≤ m ≤ u."

    K = length(α)
    α, l, u = [α; 1], [l; m], [u; m]

    return 1/(K + 1/2) * sum(w.(α) .* score.(y, l, u, α))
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
    @assert length(y) == length(m) == size(l, 2) == size(u, 2) "Sample size mismatch."
    wis.(y, m, eachcol(l), eachcol(u), Ref(α), w)
end
wis(y::AbstractVector{<:Real}, stats::NamedTuple, w::Function=α -> α/2) = wis(y, stats.m, stats.l, stats.u, 1 .- stats.sig, w)
function wis(y::AbstractVector{<:Real}, cast::Forecast, w::Function=α -> α/2; sig::AbstractVector{<:Real}=[0.1:0.1:0.9; 0.95; 0.98])
    @assert length(cast) == 1
    stats = cast.sig == sig ? cast[1].stats : get_stats(cast[1].samples, sig)
    wis(y, stats, w)
end
wis(Y::AbstractMatrix{<:Real}, cast::Forecast, w::Function=α -> α/2; sig::AbstractVector{<:Real}=[0.1:0.1:0.9; 0.95; 0.98]) = begin
    @assert length(cast) == size(Y, 1)
    hcat(wis.(eachrow(Y), cast, w, sig=sig)...)'[:, :]
end
