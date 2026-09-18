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
        return std_t, StatsBase.transform(std_t, Y)
    end
    std_t = StatsBase.fit(ZScoreTransform, Y; dims = 2)
    return std_t, StatsBase.transform(std_t, Y)
end

"""
    _slice_std(std, vars) -> ZScoreTransform

Restrict an already-fit `std` to rows `vars`. Since `ZScoreTransform` stats are
per-row-independent, this gives the same numbers as fitting fresh on `Y[vars, :]`, for
the cost of a slice instead of a second pass.
"""
function _slice_std(std::ZScoreTransform{T}, vars::Vector{Int}) where {T}
    ZScoreTransform(length(vars), std.dims, std.mean[vars], std.scale[vars])
end

## Target-space "warped GP" transform ##

"""
    _asinh_target(Y, asinh) -> (Yt, std)

Fit and apply the `asinh=true` target transform: `asinh(zscore(y))`. `asinh=false` is a
no-op. Unlike log/Box-Cox, `asinh` is defined for zero/negative values too, needed since
`DeltaMode` targets are signed increments — see [1].

Fits `std` on all rows of `Y`, not just the caller's rows — cheap, and lets
`extend_phase` reuse it for its full-width input block.

[1] - Snelson, Ghahramani & Rasmussen. "Warped Gaussian Processes". NeurIPS, 2003.
"""
function _asinh_target(Y::AbstractMatrix, asinh::Bool)
    asinh || return Y, nothing
    std, Y_std = _fit_std(Y)
    Y_std .= Base.asinh.(Y_std)   # `Base.` needed: the `asinh` kwarg shadows the function here
    return Y_std, std
end

"""
    _apply_target_transform(std, Y, vars) -> Yt

Re-apply an already-fit `std` to `Y`: `vars` rows get `asinh(zscore(·))`, other rows
pass through unchanged. Unlike [`_asinh_target`](@ref), never fits.
"""
function _apply_target_transform(std::ZScoreTransform, Y::AbstractMatrix, vars::Vector{Int})
    Yt = copy(Y)
    Yt[vars, :] .= asinh.(StatsBase.transform(std, Y[vars, :]))
    return Yt
end

"""
    _inverse_sample(std, ζ, idx = eachindex(std.mean))

Exact inverse of the `asinh(zscore(·))` warp for a sampled value `ζ`: `sinh`, then
destandardize. `idx` selects which of `std`'s rows `ζ` corresponds to.
"""
function _inverse_sample(std::ZScoreTransform, ζ, idx = eachindex(std.mean))
    sinh.(ζ) .* std.scale[idx] .+ std.mean[idx]
end
