## Scoring rules ##

# `interval_score`, `wis`, `decompose` and `crps` take the arguments of the same functions in
# ScoringRules.jl and give the same values (the tests check this), so that package can replace
# this file. They are written here from [1]; no ScoringRules code is used.
#
# [1] - J. Bracher, E. L. Ray, T. Gneiting, N. G. Reich. "Evaluating epidemic forecasts in
# an interval format". PLoS Computational Biology 17(2): e1008618. 2021.

const DEFAULT_INTERVALS = (0.1:0.1:0.9..., 0.95, 0.98)

# Central intervals as pairs `level => (lower, upper)`
const _IntervalPairs = Union{AbstractVector{<:Pair}, Tuple{Vararg{Pair}}}

function _valid_interval(l, u, level)
    0 < level < 1 || throw(ArgumentError("coverage level $level is outside (0, 1)"))
    l <= u || throw(ArgumentError("interval [$l, $u] has its ends in the wrong order"))
    return nothing
end

"""
    interval_score(lower, upper, y, level) -> Real

Interval score [1] of the central interval `[lower, upper]` with coverage `level` (`0.9` for
a 90% interval) at the outcome `y`: the width, plus `2 / (1 - level)` times the distance of
`y` outside the interval.

[1] - J. Bracher, E. L. Ray, T. Gneiting, N. G. Reich. "Evaluating epidemic forecasts in
an interval format". PLoS Computational Biology 17(2): e1008618. 2021.
"""
function interval_score(lower::Real, upper::Real, y::Real, level::Real)
    sum(decompose(interval_score, lower, upper, y, level))
end

"""
    wis(median, intervals, y) -> Real
    wis(lower, upper, median, y, levels) -> Real
    wis(q_levels, q_forecasts, y) -> Real

Weighted interval score [1] at the outcome `y` of a forecast given as a `median` and central
intervals: as pairs `level => (lower, upper)`, for example
`[0.5 => (4.0, 6.5), 0.8 => (2.0, 8.0)]`, or as ends `[lower[k], upper[k]]` with coverages
`levels[k]`. Or the forecast is given as quantiles `q_forecasts` at the levels `q_levels`
(which must contain 0.5 and, for each other level `p`, also `1 - p`).
The weights are `w₀ = 1/2` on the median and `(1 - level) / 2` on each interval (Eqs. 1–2).
With no intervals the score is the absolute error of the median.

[1] - J. Bracher, E. L. Ray, T. Gneiting, N. G. Reich. "Evaluating epidemic forecasts in
an interval format". PLoS Computational Biology 17(2): e1008618. 2021.
"""
function wis(lower::AbstractVector, upper::AbstractVector, median::Real, y::Real,
        levels::AbstractVector)
    sum(decompose(wis, lower, upper, median, y, levels))
end
function wis(q_levels::AbstractVector, q_forecasts::AbstractVector, y::Real)
    sum(decompose(wis, q_levels, q_forecasts, y))
end
function wis(median::Real, intervals::_IntervalPairs, y::Real)
    sum(decompose(wis, median, intervals, y))
end

"""
    decompose(interval_score, lower, upper, y, level) -> NamedTuple
    decompose(wis, median, intervals, y) -> NamedTuple
    decompose(wis, lower, upper, median, y, levels) -> NamedTuple
    decompose(wis, q_levels, q_forecasts, y) -> NamedTuple

The three parts of the score that [1] (Section 4.1) plots, as
`(; dispersion, overprediction, underprediction)`; they add up to the score. `dispersion`
holds the interval widths (the sharpness), `overprediction` the penalties when `y` is under
an interval or the median, and `underprediction` the penalties when `y` is over one.

[1] - J. Bracher, E. L. Ray, T. Gneiting, N. G. Reich. "Evaluating epidemic forecasts in
an interval format". PLoS Computational Biology 17(2): e1008618. 2021.
"""
function decompose end

function decompose(::typeof(interval_score), lower::Real, upper::Real, y::Real, level::Real)
    _valid_interval(lower, upper, level)
    l, u, y, α = promote(float(lower), float(upper), float(y), float(1 - level))
    return (; dispersion = u - l, overprediction = 2 / α * max(l - y, zero(y)),
        underprediction = 2 / α * max(y - u, zero(y)))
end

# Eq. 1: (w₀|y - m| + Σₖ wₖ ISₖ) / (K + 1/2), with w₀ = 1/2 and wₖ = αₖ/2 (Eq. 2)
function decompose(::typeof(wis), lower::AbstractVector, upper::AbstractVector,
        median::Real, y::Real, levels::AbstractVector)
    K = length(levels)
    length(lower) == length(upper) == K ||
        throw(DimensionMismatch("got $(length(lower)) lower ends, $(length(upper)) upper " *
                                "ends and $K levels"))
    T = float(promote_type(eltype(lower), eltype(upper), typeof(median), typeof(y),
        eltype(levels)))
    m, y = T(median), T(y)
    parts = (dispersion = zero(T), overprediction = max(m - y, zero(T)) / 2,
        underprediction = max(y - m, zero(T)) / 2)
    for k in 1:K
        w = T(1 - levels[k]) / 2
        is_k = decompose(interval_score, T(lower[k]), T(upper[k]), y, levels[k])
        parts = map((a, b) -> a + w * b, parts, is_k)
    end
    return map(v -> v / (K + T(1) / 2), parts)
end

function decompose(::typeof(wis), q_levels::AbstractVector, q_forecasts::AbstractVector,
        y::Real)
    lower, upper, median, levels = _central_intervals(q_levels, q_forecasts)
    return decompose(wis, lower, upper, median, y, levels)
end

function decompose(::typeof(wis), median::Real, intervals::_IntervalPairs, y::Real)
    if isempty(intervals)
        T = float(promote_type(typeof(median), typeof(y)))
        return decompose(wis, T[], T[], median, y, T[])
    end
    all(c -> length(last(c)) == 2, intervals) ||
        throw(ArgumentError("each interval must be `level => (lower, upper)`"))
    levels = [first(c) for c in intervals]
    allunique(levels) || throw(ArgumentError("coverage levels $levels are not unique"))
    lower = [first(last(c)) for c in intervals]
    upper = [last(last(c)) for c in intervals]
    return decompose(wis, lower, upper, median, y, levels)
end

# The median and the central intervals (lower ends, upper ends, coverages) of quantiles whose
# levels come in pairs p, 1 - p around 0.5; the k-th lowest level pairs with the k-th highest
function _central_intervals(p::AbstractVector, q::AbstractVector)
    length(p) == length(q) ||
        throw(DimensionMismatch("got $(length(p)) levels and $(length(q)) quantiles"))
    i = sortperm(p)
    p, q = p[i], q[i]
    n = length(p)
    c = (n + 1) ÷ 2
    ok = isodd(n) && allunique(p) && 0 < first(p) && last(p) < 1 && p[c] == 0.5 &&
         all(k -> p[k] + p[n + 1 - k] ≈ 1, 1:(c - 1))
    ok ||
        throw(ArgumentError("quantile levels $p are not 0.5 plus pairs p, 1 - p in (0, 1)"))
    k = 1:(c - 1)
    return q[k], q[n + 1 .- k], q[c], 1 .- 2 .* p[k]
end

"""
    crps(samples::AbstractVector{<:Real}, y::Real) -> Real

Continuous ranked probability score of the empirical distribution of `samples` at the
outcome `y`: `E|X - y| - E|X - X'| / 2` with `X, X'` drawn from the samples. The WIS
approximates it [1].

[1] - J. Bracher, E. L. Ray, T. Gneiting, N. G. Reich. "Evaluating epidemic forecasts in
an interval format". PLoS Computational Biology 17(2): e1008618. 2021.
"""
function crps(samples::AbstractVector{<:Real}, y::Real)
    isempty(samples) && throw(ArgumentError("no samples to score"))
    (isfinite(y) && all(isfinite, samples)) ||
        throw(ArgumentError("samples and outcome must be finite"))
    x = sort(float.(samples))
    n = length(x)
    # E|X - X'| over all ordered pairs from the sorted samples: (2/n²) Σ (2i - n - 1) x₍ᵢ₎
    spread = 2 * sum((2i - n - 1) * x[i] for i in 1:n) / n^2
    return mean(abs(xi - y) for xi in x) - spread / 2
end

## Calibration ##

"""
    pit(samples::AbstractVector{<:Real}, y::Real; rng=Random.default_rng()) -> Real

Probability integral transform of the outcome `y` under the empirical distribution of
`samples`: the fraction of samples below `y`, plus a uniform random part of the fraction
equal to `y` (`rng` draws it only when there are ties). Over many forecasts, the values of a
calibrated forecast are uniform on `[0, 1]`: a U-shaped histogram shows a forecast that is
too narrow, a hump a forecast that is too wide, and a slope a bias.
"""
function pit(samples::AbstractVector{<:Real}, y::Real;
        rng::Random.AbstractRNG = Random.default_rng())
    isempty(samples) && throw(ArgumentError("no samples to compare with"))
    (isfinite(y) && all(isfinite, samples)) ||
        throw(ArgumentError("samples and outcome must be finite"))
    T = float(promote_type(eltype(samples), typeof(y)))
    below, ties = count(<(y), samples), count(==(y), samples)
    u = ties > 0 ? rand(rng, T) : zero(T)
    return (below + u * ties) / T(length(samples))
end

"""
    coverage(lower::Real, upper::Real, y::Real) -> Bool

Whether the outcome `y` is in the interval `[lower, upper]`. Over many forecasts, a
calibrated central interval with coverage level `c` holds a fraction `c` of the outcomes.
"""
function coverage(lower::Real, upper::Real, y::Real)
    (isnan(lower) || isnan(upper)) && throw(ArgumentError("an interval end is NaN"))
    lower <= upper ||
        throw(ArgumentError("interval [$lower, $upper] has its ends in the wrong order"))
    isnan(y) && throw(ArgumentError("the outcome is NaN"))
    return lower <= y <= upper
end

## Scores of an ensemble forecast ##

# Truth as a StateSpaceSet (times × variables); a raw matrix is read as times × variables
_truth_sss(X::StateSpaceSet) = X
_truth_sss(X::Union{RowVecs, ColVecs, AbstractVector{<:AbstractVector}}) = StateSpaceSet(X)
_truth_sss(x::AbstractVector{<:Real}) = StateSpaceSet(reshape(collect(x), :, 1))
function _truth_sss(X::AbstractMatrix{<:Real})
    @warn "Passing a raw `AbstractMatrix` for the outcomes is ambiguous. " *
          "Use `StateSpaceSet(X)` (times × dims) or `ColVecs(X)` (dims × times) " *
          "to suppress this warning."
    return StateSpaceSet(X)
end

# The outcomes, one per saved time of `sol` and one column per variable
function _truth_for(sol::EnsembleDelaySolution, y_true, D::Int)
    x = _truth_sss(y_true)
    length(x) == length(sol.t) || throw(DimensionMismatch(
        "the outcomes have $(length(x)) times but the forecast has $(length(sol.t)) " *
        "(t = $(sol.t)). The forecast includes its start time; score the forecast steps " *
        "alone: " *
        (length(sol.t) > 1 ? "`sol($(sol.t[2]):$(last(sol.t)))`" :
         "`sol(t1:th)`") * " or a part of it, such as `sol(1:h)`."))
    dimension(x) == D ||
        throw(DimensionMismatch("the outcomes have $(dimension(x)) variables, not $D"))
    return x
end

function _check_var(var::Symbol)
    var in (:y, :z) || throw(ArgumentError("var must be :y or :z, got :$var"))
end

"""
    wis(sol::EnsembleDelaySolution, y_true[, var]; intervals, transform=identity)
        -> StateSpaceSet

WIS of the ensemble forecast `sol` at each of its saved times (rows) and variables (columns),
from its median and central intervals with coverages `intervals` (default
`$(DEFAULT_INTERVALS)`; `()` scores the median alone, as the absolute error). It gives
the pairs `level => (lower, upper)` to [`wis(median, intervals, y)`](@ref wis).

`y_true` holds one outcome per saved time of `sol`: a `StateSpaceSet` (times × variables) or,
for one variable, a vector. `sol` includes its start time, which is known and must not be
scored: pass `sol(1:h)` to score the forecast steps 1 to `h`. A length mismatch throws.

`var` is `:y` (the default, in data units) or `:z`. The `y` quantiles come from the recorded
predictive where `sol` has one (`save_predictive = true`; then `transform` must be monotone),
else from the trajectories. `transform` maps forecast and outcomes elementwise before
scoring, for example `log` to score relative errors.
"""
function wis(sol::EnsembleDelaySolution, y_true, var::Symbol = :y;
        intervals = DEFAULT_INTERVALS, transform = identity)
    _check_var(var)
    c = Float64[intervals...]
    p = sort!([(1 .- c) ./ 2; 0.5; (1 .+ c) ./ 2])
    Q = _forecast_quantiles(sol, var, p, transform)
    x = _truth_for(sol, y_true, size(Q, 1))
    # `p` is sorted: the k-th level from each end bounds the k-th widest interval
    K, levels = length(c), sort(c; rev = true)
    score(q, y) = wis(q[K + 1], [levels[k] => (q[k], q[end + 1 - k]) for k in 1:K], y)
    return StateSpaceSet([score(view(Q, v, t, :), transform(x[t][v]))
                          for t in eachindex(x), v in axes(Q, 1)])
end

# Quantiles (rows × times × levels `p`) of the transformed trajectories, or the transformed
# quantiles of a recorded predictive (a monotone transform maps quantiles to quantiles)
function _forecast_quantiles(sol::EnsembleDelaySolution, var::Symbol, p, transform)
    var === :y && sol.predictive !== nothing &&
        return _map_quantiles(transform, _y_quantiles(sol, p))
    return _sample_quantiles(transform.(var === :y ? _ydata(sol) : _zdata(sol)), p)
end

# Quantiles at the levels `p` of each row and time over the trajectories (rows × times × p)
function _sample_quantiles(A::AbstractArray{T, 3}, p) where {T}
    Q = Array{T}(undef, size(A, 1), size(A, 2), length(p))
    for t in axes(A, 2), v in axes(A, 1)

        Q[v, t, :] .= quantile(view(A, v, t, :), p)
    end
    return Q
end

"""
    crps(sol::EnsembleDelaySolution, y_true[, var]; transform=identity) -> StateSpaceSet

CRPS of the ensemble forecast `sol` at each of its saved times (rows) and variables (columns),
from the empirical distribution of its trajectories. `y_true`, `var` and `transform` are as
for [`wis(sol, y_true)`](@ref wis): pass `sol(1:h)` to score the forecast steps 1 to `h`. A
recorded predictive is not used; the trajectories are draws from it.
"""
function crps(sol::EnsembleDelaySolution, y_true, var::Symbol = :y; transform = identity)
    _check_var(var)
    A = var === :y ? _ydata(sol) : _zdata(sol)
    x = _truth_for(sol, y_true, size(A, 1))
    return StateSpaceSet([crps(transform.(view(A, v, t, :)), transform(x[t][v]))
                          for t in eachindex(x), v in axes(A, 1)])
end

"""
    pit(sol::EnsembleDelaySolution, y_true[, var]; rng=Random.default_rng()) -> StateSpaceSet

PIT of each outcome (rows: saved times; columns: variables) under the empirical distribution
of the trajectories of `sol`; see [`pit(samples, y)`](@ref pit). `y_true` and `var` are as
for [`wis(sol, y_true)`](@ref wis): pass `sol(1:h)` to use the forecast steps 1 to `h`. The
values of one forecast are few; pool them over many forecasts before reading the histogram.
A recorded predictive is not used; the trajectories are draws from it.
"""
function pit(sol::EnsembleDelaySolution, y_true, var::Symbol = :y;
        rng::Random.AbstractRNG = Random.default_rng())
    _check_var(var)
    A = var === :y ? _ydata(sol) : _zdata(sol)
    x = _truth_for(sol, y_true, size(A, 1))
    return StateSpaceSet([pit(view(A, v, t, :), x[t][v]; rng)
                          for t in eachindex(x), v in axes(A, 1)])
end

"""
    coverage(sol::EnsembleDelaySolution, y_true[, var]; intervals) -> Vector{Pair}

For each coverage level `c` in `intervals` (default `$(DEFAULT_INTERVALS)`), the pair
`c => S`, where `S` holds `1.0` where the outcome is in the central interval of `sol` with
coverage `c`, and `0.0` where it is not (rows: saved times; columns: variables). The intervals
come from the same quantiles as for [`wis(sol, y_true)`](@ref wis); `y_true` and `var` are as
there. Pool the values over many forecasts: their mean at level `c` should be near `c`.
"""
function coverage(sol::EnsembleDelaySolution, y_true, var::Symbol = :y;
        intervals = DEFAULT_INTERVALS)
    _check_var(var)
    c = Float64[intervals...]
    all(l -> 0 < l < 1, c) ||
        throw(ArgumentError("coverage levels $c are not all in (0, 1)"))
    allunique(c) || throw(ArgumentError("coverage levels $c are not unique"))
    K = length(c)
    Q = _forecast_quantiles(sol, var, [(1 .- c) ./ 2; (1 .+ c) ./ 2], identity)
    x = _truth_for(sol, y_true, size(Q, 1))
    return [c[k] => StateSpaceSet([Float64(coverage(Q[v, t, k], Q[v, t, K + k], x[t][v]))
                           for t in eachindex(x), v in axes(Q, 1)])
            for k in 1:K]
end
