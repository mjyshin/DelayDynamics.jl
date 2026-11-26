## Weighted interval score ##

const DEFAULT_INTERVALS = (0.1:0.1:0.9..., 0.95, 0.98)

# Quantile levels of the median and both ends of each central interval, ascending
function _wis_levels(intervals)
    c = Float64[intervals...]
    (all(x -> 0 < x < 1, c) && allunique(c)) || throw(ArgumentError(
        "intervals must be distinct coverages in (0, 1), got $intervals"))
    return sort!([(1 .- c) ./ 2; 0.5; (1 .+ c) ./ 2])
end

# Pinball (quantile) loss of the level-`τ` quantile `q` at the outcome `y`
_pinball(y, q, τ) = ((y < q) - τ) * (q - y)

"""
    wis(y::Real, q, τ) -> Real

Weighted interval score of the quantiles `q` at the levels `τ` for the outcome `y`: twice
the mean pinball loss, the quantile form (Eq. 4 of [1]) of the WIS with weights `α/2`
when `τ` holds the median and both ends of each central interval.

[1] - J. Bracher, E. L. Ray, T. Gneiting, N. G. Reich. "Evaluating epidemic forecasts in
an interval format". PLoS Computational Biology 17(2): e1008618. 2021.
"""
function wis(y::Real, q::AbstractVector{<:Real}, τ::AbstractVector{<:Real})
    length(q) == length(τ) || throw(DimensionMismatch("q and τ must have equal length"))
    return 2 * mean(_pinball.(y, q, τ))
end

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
    wis(x_true, x̂[, var]; intervals=(0.1:0.1:0.9..., 0.95, 0.98)) -> StateSpaceSet
    wis(x_true, sol::EnsembleDelaySolution[, var]; intervals=…, transform=identity)

WIS of the ensemble forecast `x̂` at each time and variable, from its median and the
quantiles of the central intervals with coverages `intervals` (`()` scores the median
alone, as the absolute error). `x_true` is any `_Input` in T × Do orientation (preferably a
`StateSpaceSet{Do}` of length T), and can be shorter than the forecast horizon.

`x̂` is one of:
  - an [`EnsembleDelaySolution`](@ref), scored on `var` (`:y`, the default, or `:z`) after
    the elementwise `transform` (for example `exp` to score on the scale of the data before
    a log). Its `y` quantiles come from its recorded predictive where it has one
    (`save_predictive = true`; then `transform` must be monotone), else from its values.
  - `Array(sol; var=:y)` (D × n_t × n_traj array), or a transformed copy of it.

Returns a `StateSpaceSet{Do}` of length T (each row: WIS scores for all variables).
"""
function wis(x_true::_Input, x̂::AbstractArray{<:Real, 3}; intervals = DEFAULT_INTERVALS)
    τ = _wis_levels(intervals)
    Q = Array{float(eltype(x̂))}(undef, size(x̂, 1), size(x̂, 2), length(τ))
    for t in axes(x̂, 2), v in axes(x̂, 1)

        Q[v, t, :] .= quantile(view(x̂, v, t, :), τ)
    end
    return _wis_quantiles(x_true, Q, τ)
end

function wis(x_true::_Input, x̂::EnsembleDelaySolution, var::Symbol = :y;
        intervals = DEFAULT_INTERVALS, transform = identity)
    var in (:y, :z) || throw(ArgumentError("var must be :y or :z, got :$var"))
    if var === :y && x̂.predictive !== nothing
        τ = _wis_levels(intervals)
        return _wis_quantiles(x_true, _map_quantiles(transform, _y_quantiles(x̂, τ)), τ)
    end
    A = var === :y ? _ydata(x̂) : _zdata(x̂)
    return wis(x_true, transform === identity ? A : transform.(A); intervals)
end

# WIS from the quantiles `Q` (variables × times × levels `τ`)
function _wis_quantiles(x_true, Q::AbstractArray{<:Real, 3}, τ)
    x = _wis_to_sss(x_true)
    Do = length(first(x))
    size(Q, 1) == Do ||
        throw(DimensionMismatch("x̂ dim 1 (D=$(size(Q, 1))) ≠ Do=$Do from x_true"))
    size(Q, 2) >= length(x) ||
        throw(DimensionMismatch("x̂ has $(size(Q, 2)) time steps but x_true has $(length(x))"))
    return StateSpaceSet([wis(x[t][v], view(Q, v, t, :), τ)
                          for t in eachindex(x), v in 1:Do])
end

"""
    wis(x_true, x̂; intervals=(0.1:0.1:0.9..., 0.95, 0.98)) -> Vector{Float64}

Single-variable variant. `x_true` is a length-T vector. `x̂` is the (n_t, n_traj)
slice for one variable (e.g. `Array(sol)[v, :, :]`).
`x_true` can be shorter than n_t. Returns a length-T `Vector{Float64}`.
"""
function wis(x_true::AbstractVector{<:Real}, x̂::AbstractMatrix{<:Real}; kwargs...)
    ws = wis(StateSpaceSet(reshape(collect(x_true), :, 1)),
        reshape(x̂, 1, size(x̂, 1), size(x̂, 2)); kwargs...)
    return getindex.(vec(ws), 1)
end
