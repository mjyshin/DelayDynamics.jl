## Plain z-score fitting ##

"""
    _fit_std(Y) -> (std, Y_std)

Fit a `ZScoreTransform` on `Y` (`dims × samples`). The only place this package ever fits
one — a narrower view comes from slicing an existing fit ([`_slice_std`](@ref)), never
from fitting again.

!!! warning
    A row with `NaN` entries has its mean/scale estimated from that row's finite entries
    only, not the whole row — one `NaN` does not poison the other rows' statistics.
"""
function _fit_std(Y::AbstractMatrix{T}) where {T <: AbstractFloat}
    if any(isnan, Y)
        d = size(Y, 1)
        μ = Vector{T}(undef, d)
        σ = Vector{T}(undef, d)
        for i in 1:d
            row = filter(!isnan, view(Y, i, :))
            length(row) >= 2 || throw(ArgumentError(
                "row $i of $d has fewer than 2 finite entries; cannot fit a z-score on it"
            ))
            μ[i] = mean(row)
            σ[i] = std(row)
        end
        std_t = ZScoreTransform(d, 2, μ, σ)
        _check_scale(std_t)
        return std_t, StatsBase.transform(std_t, Y)
    end
    std_t = StatsBase.fit(ZScoreTransform, Y; dims = 2)
    _check_scale(std_t)
    return std_t, StatsBase.transform(std_t, Y)
end

function _check_scale(std_t::ZScoreTransform)
    T = eltype(std_t.scale)
    rows = findall(i -> std_t.scale[i] ≤ 100 * eps(T) * abs(std_t.mean[i]),
        eachindex(std_t.scale))
    isempty(rows) || throw(ArgumentError(
        "row(s) $rows are constant to working precision, so they cannot be " *
        "standardized; remove them from the data"))
    return nothing
end

"""
    _slice_std(std, idxs) -> ZScoreTransform

Restrict an already-fit `std` to rows `idxs`. Since `ZScoreTransform` stats are
per-row-independent, this gives the same numbers as fitting fresh on `Y[idxs, :]`, for
the cost of a slice instead of a second pass.
"""
function _slice_std(std::ZScoreTransform{T}, idxs::Vector{Int}) where {T}
    ZScoreTransform(length(idxs), std.dims, std.mean[idxs], std.scale[idxs])
end
