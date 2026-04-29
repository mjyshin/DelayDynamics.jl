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
    @assert 1 ∉ α "Invalid α value: Do not include median (α = 1) in PIs."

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
    l::AbstractMatrix{<:Real},
    u::AbstractMatrix{<:Real},
    α::AbstractVector{<:Real},
    w::Function=α -> α/2
) = wis.(y, m, eachrow(l), eachrow(u), Ref(α), w)
wis(y::AbstractVector{<:Real}, stats::Stats, w::Function=α -> α/2) = wis(y, stats.m, stats.l, stats.u, 1 .- stats.sig, w)
function wis(y::AbstractVector{<:Real}, cast::Forecast, w::Function=α -> α/2; sig::AbstractVector{<:Real}=[0.1:0.1:0.9; 0.95; 0.98])
    @assert ndims(cast) == 1 "Data dimensions mismatch."
    stats = cast.stats.sig == sig ? cast.stats : Stats(cast.samples, sig=sig)
    wis(y, stats, w)
end
function wis(Y::AbstractMatrix{<:Real}, cast::Forecast, w::Function=α -> α/2; sig::AbstractVector{<:Real}=[0.1:0.1:0.9; 0.95; 0.98])
    @assert ndims(cast) == 2 && size(cast.samples)[1:2] == size(Y) "Data dimensions mismatch."
    hcat(wis.(eachrow(Y), cast, w, sig=sig)...)'[:, :]
end
