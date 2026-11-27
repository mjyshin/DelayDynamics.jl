## Weighted interval score ##

const DEFAULT_INTERVALS = (0.1:0.1:0.9..., 0.95, 0.98)

# Quantile levels of the median and both ends of each central interval, ascending
function _wis_levels(intervals)
    c = Float64[intervals...]
    (all(x -> 0 < x < 1, c) && allunique(c)) || throw(ArgumentError(
        "intervals must be distinct coverages in (0, 1), got $intervals"))
    return sort!([(1 .- c) ./ 2; 0.5; (1 .+ c) ./ 2])
end

# Pinball (quantile) loss of the level-`p` quantile `q` at the outcome `y`
_pinball(p, q, y) = ((y < q) - p) * (q - y)

"""
    wis(quantiles, y::Real) -> Real

Weighted interval score of the quantile forecast `quantiles`, a vector of `p => q` pairs
(level `p`, quantile `q`; for example `p .=> q`), for the outcome `y`: twice the mean
pinball loss, the quantile form (Eq. 4 of [1]) of the WIS with weights `α/2` when the levels
are the median and both ends of each central interval.

[1] - J. Bracher, E. L. Ray, T. Gneiting, N. G. Reich. "Evaluating epidemic forecasts in
an interval format". PLoS Computational Biology 17(2): e1008618. 2021.
"""
function wis(quantiles::AbstractVector{<:Pair{<:Real, <:Real}}, y::Real)
    isempty(quantiles) && throw(ArgumentError("quantiles must be non-empty"))
    return _wis(first.(quantiles), last.(quantiles), y)
end

_wis(p, q, y) = 2 * mean(_pinball.(p, q, y))

# Normalize any _Input to a StateSpaceSet (T × Do), warning for raw AbstractMatrix
# (treated as T × Do / row-major).
_wis_to_sss(X::StateSpaceSet) = X
_wis_to_sss(X::RowVecs) = StateSpaceSet(X)
_wis_to_sss(X::ColVecs) = StateSpaceSet(X)
_wis_to_sss(X::AbstractVector{<:AbstractVector}) = StateSpaceSet(X)
function _wis_to_sss(X::AbstractMatrix{<:Real})
    @warn "Passing a raw `AbstractMatrix` for x_true is ambiguous. " *
          "Use `StateSpaceSet(X)` (times × dims) or `ColVecs(X)` (dims × times) " *
          "to suppress this warning."
    return StateSpaceSet(X)
end

"""
    wis(x̂, x_true; intervals=(0.1:0.1:0.9..., 0.95, 0.98), transform=identity) -> StateSpaceSet
    wis(sol::EnsembleDelaySolution, x_true[, var]; intervals=…, transform=identity)

WIS of the ensemble forecast `x̂` at each time and variable, from its median and the
quantiles of the central intervals with coverages `intervals` (`()` scores the median
alone, as the absolute error). `x_true` is any `_Input` in T × Do orientation (preferably a
`StateSpaceSet{Do}` of length T), and can be shorter than the forecast horizon.

`transform` sets the scale of the score: it maps both the forecast and `x_true`
elementwise, for example `log` to score relative rather than absolute errors.

`x̂` is one of:
  - an [`EnsembleDelaySolution`](@ref), scored on `var` (`:y`, the default, in data units,
    or `:z`). Its `y` quantiles come from its recorded predictive where it has one
    (`save_predictive = true`; then `transform` must be monotone), else from its values.
  - `Array(sol; var=:y)` (D × n_t × n_traj array).

Returns a `StateSpaceSet{Do}` of length T (each row: WIS scores for all variables).
"""
function wis(x̂::AbstractArray{<:Real, 3}, x_true::_Input;
        intervals = DEFAULT_INTERVALS, transform = identity)
    p = _wis_levels(intervals)
    Q = Array{float(eltype(x̂))}(undef, size(x̂, 1), size(x̂, 2), length(p))
    for t in axes(x̂, 2), v in axes(x̂, 1)

        Q[v, t, :] .= quantile(transform.(view(x̂, v, t, :)), p)
    end
    return _wis_quantiles(p, Q, x_true, transform)
end

function wis(sol::EnsembleDelaySolution, x_true::_Input, var::Symbol = :y;
        intervals = DEFAULT_INTERVALS, transform = identity)
    var in (:y, :z) || throw(ArgumentError("var must be :y or :z, got :$var"))
    if var === :y && sol.predictive !== nothing
        p = _wis_levels(intervals)
        Q = _map_quantiles(transform, _y_quantiles(sol, p))
        return _wis_quantiles(p, Q, x_true, transform)
    end
    return wis(var === :y ? _ydata(sol) : _zdata(sol), x_true; intervals, transform)
end

# WIS from the quantiles `Q` (variables × times × levels `p`) on the scale of `transform`
function _wis_quantiles(p, Q::AbstractArray{<:Real, 3}, x_true, transform)
    x = _wis_to_sss(x_true)
    Do = length(first(x))
    size(Q, 1) == Do ||
        throw(DimensionMismatch("x̂ dim 1 (D=$(size(Q, 1))) ≠ Do=$Do from x_true"))
    size(Q, 2) >= length(x) ||
        throw(DimensionMismatch("x̂ has $(size(Q, 2)) time steps but x_true has $(length(x))"))
    return StateSpaceSet([_wis(p, view(Q, v, t, :), transform(x[t][v]))
                          for t in eachindex(x), v in 1:Do])
end

"""
    wis(x̂, x_true; intervals=(0.1:0.1:0.9..., 0.95, 0.98), transform=identity)
        -> Vector{Float64}

Single-variable variant. `x̂` is the (n_t, n_traj) slice for one variable (e.g.
`Array(sol)[v, :, :]`), and `x_true` a length-T vector, which can be shorter than n_t.
Returns a length-T `Vector{Float64}`.
"""
function wis(x̂::AbstractMatrix{<:Real}, x_true::AbstractVector{<:Real}; kwargs...)
    ws = wis(reshape(x̂, 1, size(x̂, 1), size(x̂, 2)),
        StateSpaceSet(reshape(collect(x_true), :, 1)); kwargs...)
    return getindex.(vec(ws), 1)
end
