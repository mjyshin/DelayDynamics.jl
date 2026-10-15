## Seasonal clock features ##

"""
    Seasonal(; period, harmonics=1, increment=1)

An [`Embedding`](@ref) `transform` value that turns a clock row `t` into the known
covariates `cos(2πk t / T)`, `sin(2πk t / T)` for each period `T` in `period` and
`k = 1:harmonics`. `t` must be a uniform clock in the units of `period` (for dates, use
`Dates.value.(dates .- origin)` days). The row is never forecast: each rollout step sets
`t ← t + increment`, and a finite `yt` value for the row resets the clock there. A reset
keeps the features continuous only if it moves `t` by a whole number of periods.
"""
struct Seasonal
    period::Vector{Float64}
    harmonics::Int
    increment::Float64

    function Seasonal(; period::Union{Real, AbstractVector{<:Real}},
            harmonics::Integer = 1, increment::Real = 1)
        periods = period isa Real ? [Float64(period)] : Float64.(collect(period))
        isempty(periods) && throw(ArgumentError("Seasonal needs at least one period"))
        all(T -> isfinite(T) && T > 0, periods) || throw(ArgumentError(
            "every Seasonal period must be finite and positive, got $periods"))
        harmonics ≥ 1 ||
            throw(ArgumentError("Seasonal harmonics must be ≥ 1, got $harmonics"))
        isfinite(increment) && increment > 0 || throw(ArgumentError(
            "Seasonal increment must be finite and positive, got $increment"))
        return new(periods, Int(harmonics), Float64(increment))
    end
end

function Base.:(==)(a::Seasonal, b::Seasonal)
    a.period == b.period && a.harmonics == b.harmonics && a.increment == b.increment
end

"""
    SeasonalFeatures{T}

A fitted [`Seasonal`](@ref): `predict` maps a clock row `t` (`1 × n`) to the rows
`cos(2πkⱼ t / Tⱼ)` for every kept feature `j`, then the matching `sin` rows.
"""
struct SeasonalFeatures{T <: AbstractFloat}
    period::Vector{Float64}
    harmonic::Vector{Int}
    increment::T
end

function Base.:(==)(a::SeasonalFeatures, b::SeasonalFeatures)
    a.period == b.period && a.harmonic == b.harmonic && a.increment == b.increment
end

"""
    _fit_seasonal(::Type{T}, spec::Seasonal, t, row) -> SeasonalFeatures{T}

Build the features of `spec` for the training clock `t` of row `row`. On the clock grid
`t₀ + n·increment`, frequency `f` acts as `f·increment mod 1` (aliasing): drop a feature
whose folded frequency repeats an earlier one, with a `@warn`, and throw for one that is
constant (folded frequency 0) or has `sin ≡ 0` up to sign (folded frequency ½). Warn when
the clock's median step is not `increment`, or the training clock (each value covering one
`increment`) leaves at least one whole step of the longest period unseen.
"""
function _fit_seasonal(
        ::Type{T}, spec::Seasonal, t::AbstractVector, row::Int) where {T <: AbstractFloat}
    tol = sqrt(eps(Float64))
    periods, harmonics, folded = Float64[], Int[], Float64[]
    dropped = Tuple{Float64, Int}[]
    for P in spec.period, k in 1:(spec.harmonics)

        a = mod(k / P * spec.increment, 1.0)
        a = min(a, 1 - a)
        a < tol && throw(ArgumentError(
            "Seasonal on row $row: harmonic $k of period $P is constant on a clock that " *
            "steps by increment = $(spec.increment); remove it"))
        abs(a - 0.5) < tol && throw(ArgumentError(
            "Seasonal on row $row: harmonic $k of period $P alternates sign every step " *
            "(increment = $(spec.increment)), so its sin is zero; remove it"))
        if any(b -> abs(a - b) < tol, folded)
            push!(dropped, (P, k))
        else
            push!(periods, P)
            push!(harmonics, k)
            push!(folded, a)
        end
    end
    isempty(dropped) ||
        @warn "Seasonal on row $row: dropped (period, harmonic) $dropped, whose " *
              "frequency repeats an earlier feature on the increment grid"
    _check_clock(t, spec, row)
    return SeasonalFeatures{T}(periods, harmonics, T(spec.increment))
end

function _check_clock(t::AbstractVector, spec::Seasonal, row::Int)
    steps = filter(isfinite, diff(t))
    if !isempty(steps)
        step = median(steps)
        isapprox(step, spec.increment; rtol = 1e-6) ||
            @warn "Seasonal on row $row: the clock's median step is $step, but " *
                  "increment = $(spec.increment); forecasts advance the clock by " *
                  "increment per step"
    end
    tf = filter(isfinite, t)
    covered = isempty(tf) ? 0.0 : Float64(maximum(tf) - minimum(tf)) + spec.increment
    P = maximum(spec.period)
    P - covered ≥ spec.increment * (1 - 1e-6) &&
        @warn "Seasonal on row $row: the training clock covers $covered of the period $P; " *
              "forecasts at phases it has not seen extrapolate"
    return nothing
end

# `sincospi` of the phase reduced mod `P` in Float64: exact for large `t` in any `T`
function _seasonal_row!(out::AbstractMatrix, m::SeasonalFeatures, t::AbstractVector)
    J = length(m.period)
    for (c, tc) in enumerate(t), j in 1:J

        P = m.period[j]
        s, co = sincospi(2 * m.harmonic[j] * mod(Float64(tc), P) / P)
        out[j, c] = co
        out[J + j, c] = s
    end
    return out
end

function MultivariateStats.predict(m::SeasonalFeatures, X::AbstractMatrix{T}) where {T <:
                                                                                     Real}
    size(X, 1) == 1 || throw(DimensionMismatch(
        "a Seasonal row has one clock entry per column, got $(size(X, 1)) rows"))
    out = Matrix{float(T)}(undef, 2 * length(m.period), size(X, 2))
    return _seasonal_row!(out, m, view(X, 1, :))
end

function MultivariateStats.predict(m::SeasonalFeatures, x::AbstractVector{T}) where {T <:
                                                                                     Real}
    length(x) == 1 || throw(DimensionMismatch(
        "a Seasonal row has one clock entry, got $(length(x))"))
    out = Matrix{float(T)}(undef, 2 * length(m.period), 1)
    return vec(_seasonal_row!(out, m, x))
end

_reducer_outdim(m::SeasonalFeatures) = 2 * length(m.period)

## Seasonal rows of a `transform` spec ##

"""
    _split_seasonal(spec, D) -> (rest, seasonal::Dict{Int, Seasonal})

Split the `Seasonal` rows out of an `Embedding` `transform` spec over `D` rows. `rest` is
the spec of the other rows (`nothing` if none). Throw for a bare `Seasonal`, for a row
named twice, or when no row is left to model.
"""
function _split_seasonal(spec, D::Int)
    spec isa Seasonal && throw(ArgumentError(
        "transform: a Seasonal applies to one clock row; write `row => Seasonal(...)`"))
    seasonal = Dict{Int, Seasonal}()
    _is_seasonal_pair(e) = e isa Pair && e.second isa Seasonal
    if _is_seasonal_pair(spec)
        _add_seasonal!(seasonal, spec, D)
        rest = nothing
    elseif spec isa AbstractVector && any(_is_seasonal_pair, spec)
        foreach(e -> _add_seasonal!(seasonal, e, D), filter(_is_seasonal_pair, spec))
        rest = filter(!_is_seasonal_pair, spec)
        rest = isempty(rest) ? nothing : [rest...]
    else
        return spec, seasonal
    end
    length(seasonal) < D || throw(ArgumentError(
        "transform: every row is a Seasonal clock, so nothing is left to model"))
    if rest !== nothing
        twice = intersect(keys(_rowspec_map(rest, Function, "transform", "function", D)),
            keys(seasonal))
        isempty(twice) ||
            throw(ArgumentError("transform names row $(minimum(twice)) twice"))
    end
    return rest, seasonal
end

function _add_seasonal!(seasonal, p::Pair, D)
    rows = p.first isa Int ? [p.first] : collect(Int, p.first)
    for r in rows
        1 ≤ r ≤ D || throw(ArgumentError("transform rows must be in 1:$D, got $r"))
        haskey(seasonal, r) && throw(ArgumentError("transform names row $r twice"))
        seasonal[r] = p.second
    end
    return seasonal
end

function _has_seasonal(spec)
    spec isa Seasonal || (spec isa Pair && spec.second isa Seasonal) ||
        (spec isa AbstractVector && any(_has_seasonal, spec))
end

# Drop `rows` from a scalar `bound` (applies to every row); throw if a spec names one
function _bound_without(bound, rows, D::Int)
    (bound === nothing || isempty(rows)) && return bound
    if bound isa Real || bound isa Tuple{Real, Real}
        keep = setdiff(1:D, rows)
        return isempty(keep) ? nothing : [keep => bound]
    end
    named = keys(_rowspec_map(bound, Union{Real, Tuple{Real, Real}}, "bound", "bound", D))
    bad = intersect(named, rows)
    isempty(bad) || throw(ArgumentError(
        "bound: row(s) $(sort!(collect(bad))) are Seasonal clocks, which take no bound"))
    return bound
end

# A `propagate`/`decode`/`extend_phase` row selection over `D` rows, without the Seasonal rows
function _rows_without_seasonal(rows, vars_seasonal, D::Int, name::String)
    isempty(vars_seasonal) && return rows
    rows === nothing && return setdiff(1:D, vars_seasonal)
    bad = intersect(rows, vars_seasonal)
    isempty(bad) || throw(ArgumentError(
        "$name: row(s) $bad are Seasonal clocks, which are known, not modelled"))
    return rows
end

function _check_not_seasonal(emb, rows, what::String)
    bad = intersect(rows, _vars_seasonal(emb.encoder))
    isempty(bad) || throw(ArgumentError(
        "the $what include Seasonal clock row(s) $bad of the embedding; refit with " *
        "`Propagator(emb, y)`/`Decoder(emb, y)`, which leave them out"))
    return nothing
end

## Clock coordinates in phase space ##

"""
    _clock_phase_rows(enc) -> Vector{Tuple{Int, UnitRange{Int}, UnitRange{Int}}}

For each Seasonal clock row `v` of `enc`, return `(v, delay_rows, phase_rows)`: its feature
rows after the delay stage and in the phase output `z`.
"""
function _clock_phase_rows(enc::Encoder)
    vars = _vars_seasonal(enc)
    out = Tuple{Int, UnitRange{Int}, UnitRange{Int}}[]
    isempty(vars) && return out
    dr = enc.reducer_delay
    spans = _var_row_spans(dr.vars_reduced_delay, dr.outdims, enc.d)
    for v in vars
        push!(out, (v, spans[v], _passthrough_rows(enc.reducer_phase, spans[v])))
    end
    return out
end

_passthrough_rows(::NoStage, span::UnitRange{Int}) = span
function _passthrough_rows(pr::PhaseReducer, span::UnitRange{Int})
    row = sum(pr.outdims; init = 0)
    for r in pr.pos_passthrough
        if span.start ≥ r.start && span.stop ≤ r.stop
            return (row + span.start - r.start + 1):(row + span.stop - r.start + 1)
        end
        row += length(r)
    end
    throw(ArgumentError("a reduce_phase group pools Seasonal clock features"))
end

function _clock_phase_coords(enc::Encoder)
    reduce(vcat, (collect(p) for (_, _, p) in _clock_phase_rows(enc)); init = Int[])
end

"""
    _clock_phase!(z, enc, t)

Write the phase coordinates of `enc`'s clock rows at clock values `t` (a vector over the
ambient rows; only clock rows are read) into `z`, through the encoder's own stages.
"""
function _clock_phase!(z::AbstractVector, enc::Encoder, t::AbstractVector)
    dr = enc.reducer_delay
    for (v, rows_delay, rows_phase) in _clock_phase_rows(enc)
        f = predict(dr.reducers[searchsortedfirst(dr.vars_reduced_delay, v)], t[v:v])
        f = _zscore_rows(enc.std_delay, f, rows_delay)
        z[rows_phase] .= _zscore_rows(enc.std_phase, f, rows_phase)
    end
    return z
end

_zscore_rows(::NoStage, x, rows) = x
_zscore_rows(s::ZScoreTransform, x, rows) = (x .- s.mean[rows]) ./ s.scale[rows]
