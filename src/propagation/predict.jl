## Gaussian aggregators ##
# Combine the K per-lag predictive Normals into one distribution, dispatching on the
# aggregator strategy type (propagation/specs.jl). `_aggregate_mean`/`_aggregate_variance`
# return raw scalars for the var()/mean() hot path; `_aggregate_normal` builds the actual
# distribution rand() draws from, in terms of those same two helpers. Mixture has no
# `_aggregate_normal`: it samples natively/jointly from each GP instead (see
# `_sample_at_lag`/`_phase_sample_at_lag` below), to keep cross-dimension correlation.
#
# A lag's phase point is never NaN here — a GP is never queried with one (see
# `_collect_valid_normals` below). But DeltaMode's offset is added *after* the GP call, one
# dimension at a time, and that offset can itself be NaN (this dimension's own ambient
# history missing at that lag) independently of every other dimension — so a lag can still
# reach here with a NaN *mean* (never a NaN variance: `Normal + Real` only ever shifts μ).
"""
    _finite_mean(𝒩) -> Vector{Normal}

Drop entries of `𝒩` whose mean is `NaN`.
"""
function _finite_mean(𝒩::AbstractVector{Normal{T}}) where {T <: Real}
    filter(n -> !isnan(mean(n)), 𝒩)
end

function _aggregate_mean(𝒩::AbstractVector{Normal{T}}) where {T <: Real}
    𝒩f = _finite_mean(𝒩)
    isempty(𝒩f) ? T(NaN) : mean(mean.(𝒩f))
end

# Mixture's true mean/variance are mathematically identical to MomentMatching's
# (law-of-total-variance identity for a uniform-weight Gaussian mixture). Hence the
# shared method below.
function _aggregate_variance(
        ::Union{Mixture, MomentMatching}, 𝒩::AbstractVector{Normal{T}}) where {T <: Real}
    𝒩f = _finite_mean(𝒩)
    isempty(𝒩f) && return T(NaN)
    μs = mean.(𝒩f)
    μ̄ = mean(μs)
    mean(var.(𝒩f)) + mean((μs .- μ̄) .^ 2)
end
# Wasserstein-2 barycenter of Gaussians (Agueh & Carlier 2011, closed form):
# μ = mean of component means, σ = mean of component STDs (not variances).
function _aggregate_variance(::Wasserstein, 𝒩::AbstractVector{Normal{T}}) where {T <: Real}
    𝒩f = _finite_mean(𝒩)
    isempty(𝒩f) ? T(NaN) : mean(std.(𝒩f))^2
end

function _moment_matched_gaussian(𝒩::AbstractVector{Normal{T}}) where {T <: Real}
    μ = _aggregate_mean(𝒩)   # NaN iff _finite_mean(𝒩) is empty — one scan, not two
    isnan(μ) && return Normal(T(NaN), T(NaN); check_args = false)
    Normal(μ, sqrt(_aggregate_variance(MomentMatching(), 𝒩)))
end
function _wasserstein_barycenter_gaussian(𝒩::AbstractVector{Normal{T}}) where {T <: Real}
    μ = _aggregate_mean(𝒩)
    isnan(μ) && return Normal(T(NaN), T(NaN); check_args = false)
    Normal(μ, sqrt(_aggregate_variance(Wasserstein(), 𝒩)))
end

_aggregate_normal(::MomentMatching, 𝒩row) = _moment_matched_gaussian(𝒩row)
_aggregate_normal(::Wasserstein, 𝒩row) = _wasserstein_barycenter_gaussian(𝒩row)

# Lags with a NaN-free phase point — the only lags a GP is ever queried at. `Mixture`'s
# native/joint sampling and `_collect_valid_normals` below both filter through this
# before touching a GP, so missing data never reaches one.
_valid_lag_cols(Z::AbstractMatrix) = findall(_finite_cols(Z))

## Predictor: per-lag GP queries ##

# A recording pass (see `_point_dist_cached`) gets placeholders of the right size and type
function _gp_marginals(gp, z::AbstractVector)
    d = _point_dist_cached(gp, z)
    T = eltype(gp)
    d === nothing && return fill(Normal(zero(T), one(T)), HeteroscedasticGPs.outdim(gp))
    return HeteroscedasticGPs._point_marginals(d)
end

# One draw from the single-point distribution (from the point table, if one is active)
function _gp_sample(rng, gp, z)
    d = _point_dist_cached(gp, z)
    d === nothing && return zeros(eltype(gp), HeteroscedasticGPs.outdim(gp))
    return d isa Normal ? [rand(rng, d)] : rand(rng, d)
end

function _fill_normals!(out::Matrix, j::Int, gp, z, pos::Vector{Int})
    normals = _gp_marginals(gp, z)
    @inbounds for (i, p) in enumerate(pos)
        out[p, j] = normals[i]
    end
    return nothing
end

"""
    _normals(pr::Predictor, Z, lags) -> Matrix{Normal}

The `length(pr.vars) × length(lags)` predictive `Normal`s of `pr`, querying the GPs of each
of `lags` at its column of `Z`.
"""
function _normals(pr::Predictor, Z::AbstractMatrix{T}, lags::AbstractVector{<:Integer}) where {T}
    out = Matrix{Normal{T}}(undef, length(pr.vars), length(lags))
    @inbounds for (j, k) in enumerate(lags)
        z = view(Z, :, k)
        isnothing(pr.gps_independent) ||
            _fill_normals!(out, j, pr.gps_independent[k], z, pr.pos_independent)
        isnothing(pr.gps_correlated) ||
            _fill_normals!(out, j, pr.gps_correlated[k], z, pr.pos_correlated)
    end
    return out
end

# One joint draw of `pr`'s rows at lag `k`
function _draw(rng, pr::Predictor, Z::AbstractMatrix{T}, k::Int) where {T}
    out = Vector{T}(undef, length(pr.vars))
    z = view(Z, :, k)
    if !isnothing(pr.gps_independent)
        out[pr.pos_independent] .= _gp_sample(rng, pr.gps_independent[k], z)
    end
    if !isnothing(pr.gps_correlated)
        out[pr.pos_correlated] .= _gp_sample(rng, pr.gps_correlated[k], z)
    end
    return out
end

## Propagator parts ##
#
# A `Propagator` is one part; a `JointPropagator` is its value and delta parts, each on its
# own lags of the joint `dt`. Every finite method below combines the per-lag predictions of
# all parts. `Y` is the data history (`D × K`, or `D × 1` for every lag), in column-major
# form, or `nothing`.

_parts(p::Propagator, Z, Y) = ((p, Z, Y),)
function _parts(p::JointPropagator, Z, Y)
    ((p.value, Z[:, p.lags_value], _lag_cols(Y, p.lags_value)),
        (p.delta, Z[:, p.lags_delta], _lag_cols(Y, p.lags_delta)))
end

_lag_cols(::Nothing, lags) = nothing
_lag_cols(Y::AbstractMatrix, lags) = size(Y, 2) == 1 ? Y : Y[:, lags]

_has_delta(::Propagator{T, M}) where {T, M} = M === DeltaMode
_has_delta(::JointPropagator) = true

# Rows of the input column that hold the phase point
_phase_rows(input, Z::AbstractMatrix) = (_n_extended(input) + 1):size(Z, 1)

# The DeltaMode offset of a part (its output rows × lags), or `nothing` for ValueMode
_offset(::Propagator{T, ValueMode}, Z, Y) where {T} = nothing
_offset(p::Propagator{T, DeltaMode, DataOutput}, Z, Y) where {T} = Y[p.predictor.vars, :]
function _offset(p::Propagator{T, DeltaMode, PhaseOutput}, Z, Y) where {T}
    Z[_phase_rows(p.input, Z)[p.predictor.vars], :]
end

_offset_col(off, k) = view(off, :, size(off, 2) == 1 ? 1 : k)

# Per-lag Normals of a part at its usable lags (a NaN-free input column), shifted by the
# DeltaMode offset. A NaN offset entry is dropped later, per row, by `_finite_mean`.
function _part_normals(p::Propagator, Z, Y)
    valid = _valid_lag_cols(Z)
    𝒩 = _normals(p.predictor, Z, valid)
    off = _offset(p, Z, Y)
    off === nothing && return 𝒩
    return 𝒩 .+ (size(off, 2) == 1 ? off : view(off, :, valid))
end

# All parts' per-lag Normals, side by side (rows: the forecast rows; columns: usable lags)
function _all_normals(prop, Z, Y)
    reduce(hcat, [_part_normals(p, Zp, Yp) for (p, Zp, Yp) in _parts(prop, Z, Y)])
end

# `Mixture`'s draw: one uniformly chosen usable (part, lag), sampled jointly across rows.
# A DeltaMode lag is usable only where its offset is finite too.
function _rand_vec(rng, prop, Z::AbstractMatrix{T}, Y, ::Mixture) where {T}
    parts = _parts(prop, Z, Y)
    offsets = map(((p, Zp, Yp),) -> _offset(p, Zp, Yp), parts)
    candidates = Tuple{Int, Int}[]
    for (i, (p, Zp, _)) in enumerate(parts)
        for k in _valid_lag_cols(Zp)
            off = offsets[i]
            (off === nothing || !any(isnan, _offset_col(off, k))) &&
                push!(candidates, (i, k))
        end
    end
    isempty(candidates) && return fill(T(NaN), length(_vars_propagated(prop)))
    i, k = rand(rng, candidates)
    p, Zp, _ = parts[i]
    samp = _draw(rng, p.predictor, Zp, k)
    offsets[i] === nothing || (samp .+= _offset_col(offsets[i], k))
    return samp
end
function _rand_vec(rng, prop, Z, Y, agg::AbstractGaussianAggregator)
    𝒩 = _all_normals(prop, Z, Y)
    return [rand(rng, _aggregate_normal(agg, view(𝒩, i, :))) for i in axes(𝒩, 1)]
end

## Arguments ##

# Positions of the requested rows `idxs` among the forecast rows `vars`
function _select_positions(prop, idxs::Union{Int, AbstractVector{Int}})
    vars = _vars_propagated(prop)
    query = idxs isa Int ? [idxs] : collect(Int, idxs)
    missed = setdiff(query, vars)
    isempty(missed) || throw(ArgumentError(_unmodelled_msg(_output(prop), missed, vars)))
    return [searchsortedfirst(vars, v) for v in query]
end

function _unmodelled_msg(::DataOutput, missed, vars)
    "data row(s) $missed are not propagated by this propagator (it propagates $vars)"
end
function _unmodelled_msg(::PhaseOutput, missed, vars)
    "phase coordinate(s) $missed are not modelled by this propagator (it models $vars)"
end

# The data history in column-major form; required by a data propagator with a delta part
function _history(prop, ::DataOutput, ::Nothing, fname)
    _has_delta(prop) ?
    throw(ArgumentError(
        "$fname of a DeltaMode or JointMode data propagator requires y, the current data " *
        "history (dims × K)")) : nothing
end
_history(prop, ::DataOutput, y::_Input, fname) = _to_colmajor(y)
_history(prop, ::PhaseOutput, ::Nothing, fname) = nothing
function _history(prop, ::PhaseOutput, y, fname)
    throw(ArgumentError("$fname of a phase propagator takes no y"))
end

function _row_sss(v::AbstractVector{T}) where {T}
    StateSpaceSet(reshape(v, 1, length(v)); warn = false)
end

## Finite propagator statistics ##

const _UntransformedFP{T} = FinitePropagator{T, <:Union{Propagator, JointPropagator}}

"""
    rand([rng,] fp::FinitePropagator, y=nothing; idxs, aggregator=Mixture()) -> StateSpaceSet

One forecast draw of rows `idxs` (default: every forecast row). A data propagator with a
DeltaMode part needs `y`, the current data history (`dims × K`, or one column for every
lag); a phase propagator takes none.
"""
function Base.rand(
        rng::Random.AbstractRNG, fp::_UntransformedFP{T}, y::Union{Nothing, _Input} = nothing;
        idxs::Union{Int, AbstractVector{Int}} = _vars_propagated(fp.propagator),
        aggregator::AbstractAggregator = Mixture()
) where {T}
    prop = fp.propagator
    Y = _history(prop, _output(prop), y, "rand")
    pos = _select_positions(prop, idxs)
    return _row_sss(T.(_rand_vec(rng, prop, fp.Z, Y, aggregator)[pos]))
end
function Base.rand(fp::FinitePropagator, y::Union{Nothing, _Input} = nothing; kwargs...)
    rand(Random.default_rng(), fp, y; kwargs...)
end

function StatsBase.mean_and_var(
        fp::_UntransformedFP{T}, y::Union{Nothing, _Input} = nothing;
        idxs::Union{Int, AbstractVector{Int}} = _vars_propagated(fp.propagator),
        aggregator::AbstractAggregator = Mixture()
) where {T}
    prop = fp.propagator
    Y = _history(prop, _output(prop), y, "mean_and_var")
    pos = _select_positions(prop, idxs)
    𝒩 = _all_normals(prop, fp.Z, Y)
    μ = T[_aggregate_mean(view(𝒩, i, :)) for i in pos]
    σ² = T[_aggregate_variance(aggregator, view(𝒩, i, :)) for i in pos]
    return _row_sss(μ), _row_sss(σ²)
end

function Statistics.mean(
        fp::_UntransformedFP{T}, y::Union{Nothing, _Input} = nothing;
        idxs::Union{Int, AbstractVector{Int}} = _vars_propagated(fp.propagator),
        aggregator::AbstractAggregator = Mixture()
) where {T}
    prop = fp.propagator
    Y = _history(prop, _output(prop), y, "mean")
    pos = _select_positions(prop, idxs)
    𝒩 = _all_normals(prop, fp.Z, Y)
    return _row_sss(T[_aggregate_mean(view(𝒩, i, :)) for i in pos])
end

# Variance is translation-invariant, so the DeltaMode offset (and `y`) does not enter it
function Statistics.var(
        fp::_UntransformedFP{T}, y::Union{Nothing, _Input} = nothing;
        idxs::Union{Int, AbstractVector{Int}} = _vars_propagated(fp.propagator),
        aggregator::AbstractAggregator = Mixture()
) where {T}
    prop = fp.propagator
    pos = _select_positions(prop, idxs)
    𝒩 = reduce(hcat,
        [_normals(p.predictor, Zp, _valid_lag_cols(Zp))
         for (p, Zp, _) in _parts(prop, fp.Z, nothing)])
    return _row_sss(T[_aggregate_variance(aggregator, view(𝒩, i, :)) for i in pos])
end

function Statistics.std(fp::_UntransformedFP, y::Union{Nothing, _Input} = nothing; kwargs...)
    _row_sss(sqrt.(vec(Matrix(var(fp, y; kwargs...)))))
end

function StatsBase.mean_and_std(fp::_UntransformedFP, y::Union{Nothing, _Input} = nothing; kwargs...)
    μ, σ² = mean_and_var(fp, y; kwargs...)
    return μ, _row_sss(sqrt.(vec(Matrix(σ²))))
end
## TransformedPropagator — u-space predictions inverted to raw y units ##
#
# Same rationale as decoding/predict.jl's transformed `FiniteDecoder` section. `rand` inverts
# a single exact sample — a deterministic map: exact, O(1), and the only method the
# forecast/rollout machinery actually calls (see src/dynamics/{dynsys,step}.jl). A warped
# Gaussian's mean/variance has no simple closed form. So, consistent with how this package
# already reports ensemble uncertainty (`EnsembleDelaySolution`'s `mean`/`var`/`std`, which
# are purely empirical), `mean`/`var`/`std` are Monte Carlo over that same exact `rand`
# path, rather than a bespoke moment formula.
#
# Each method delegates to a `FinitePropagator` around the inner (untransformed) propagator,
# so the `y` conventions of every propagator kind carry over.

const _TransformedFDP{T} = FinitePropagator{T, <:TransformedPropagator}

_inner_fp(fp::_TransformedFDP) = FinitePropagator(fp.propagator.propagator, fp.Z)

# Forward-transform the `y` history argument once. This is where the "raw AbstractMatrix
# is ambiguous" warning would fire, if `y` isn't already ColVecs/RowVecs/StateSpaceSet.
# Callers that draw many samples (the Monte Carlo mean/var loop below) must call this
# exactly once and reuse the result, not re-derive it per draw. The result is also wrapped
# in `ColVecs`, not returned as a bare `Matrix`: `yζ` is handed to the *inner*,
# untransformed `rand` below on every single draw, and that inner call does its own
# `_to_colmajor` internally. A bare `Matrix` would silently re-trigger the same ambiguity
# warning on every draw.
_forward_y(fp::_TransformedFDP, ::Nothing) = nothing
function _forward_y(fp::_TransformedFDP, y::_Input)
    ColVecs(_forward(fp.propagator.transform, _to_colmajor(y)))
end

# One exact u-space sample, inverted to raw y units, as a plain Vector (the shared
# primitive `rand`/`mean`/`var` all build on). Takes the *already forward-transformed*
# `yζ` (see `_forward_y`), not raw `y`.
function _prop_rand_vec(
        rng::Random.AbstractRNG, fp::_TransformedFDP,
        yζ, idxs::Union{Int, AbstractVector{Int}},
        aggregator::AbstractAggregator; warn::Bool = true
)
    ζ = rand(rng, _inner_fp(fp), yζ; idxs, aggregator)
    vars_selected = _vars_propagated(fp.propagator)[_select_positions(fp.propagator, idxs)]
    return _inverse!(collect(vec(_to_colmajor(ζ))), fp.propagator.transform, vars_selected; warn)
end

"""
    rand([rng,] fp::FinitePropagator{...,<:TransformedPropagator}, y=nothing;
         idxs=_vars_propagated(fp.propagator), aggregator=Mixture()) -> StateSpaceSet

Sample from the posterior predictive distribution, in native `y` units. `y` (the current
data history) is required for `DeltaMode`/`JointMode` propagators, exactly as for the
untransformed propagator this wraps.
"""
function Base.rand(
        rng::Random.AbstractRNG, fp::_TransformedFDP,
        y::Union{Nothing, _Input} = nothing;
        idxs::Union{Int, AbstractVector{Int}} = _vars_propagated(fp.propagator),
        aggregator::AbstractAggregator = Mixture()
)
    out = _prop_rand_vec(rng, fp, _forward_y(fp, y), idxs, aggregator)
    return StateSpaceSet(reshape(out, 1, length(out)); warn = false)
end

const _TRANSFORMED_PROP_MC_SAMPLES = 1_000

function _prop_mc_mean_var(
        rng::Random.AbstractRNG, fp::_TransformedFDP,
        y::Union{Nothing, _Input}, idxs::Union{Int, AbstractVector{Int}},
        aggregator::AbstractAggregator, n_samples::Int
)
    yζ = _forward_y(fp, y)   # once — not per draw, else this warns/reallocates n_samples times
    # Two-pass over stored draws: a one-pass `E[y²] - E[y]²` cancels catastrophically in
    # Float32 when the variance is small relative to the mean.
    return _with_point_cache() do
        S = stack(_prop_rand_vec(rng, fp, yζ, idxs, aggregator; warn = false)
        for _ in 1:n_samples)
        n_out = count(isnan, S)
        n_out > 0 && _warn_outside_image(n_out)
        μ = vec(mean(S; dims = 2))
        (μ, vec(var(S; dims = 2, mean = μ, corrected = false)))
    end
end

"""
    mean_and_var(fp::FinitePropagator{...,<:TransformedPropagator}, y=nothing;
                 idxs=_vars_propagated(fp.propagator), aggregator=Mixture(), n_samples=1_000,
                 rng=Random.default_rng())

Monte Carlo mean/variance in native `y` units (see the module notes above for why this
is Monte Carlo rather than closed-form). Increase `n_samples` for a tighter estimate.
Pass `rng` for a reproducible draw.
"""
function StatsBase.mean_and_var(
        fp::_TransformedFDP, y::Union{Nothing, _Input} = nothing;
        idxs::Union{Int, AbstractVector{Int}} = _vars_propagated(fp.propagator),
        aggregator::AbstractAggregator = Mixture(),
        n_samples::Int = _TRANSFORMED_PROP_MC_SAMPLES,
        rng::Random.AbstractRNG = Random.default_rng()
)
    μ, σ² = _prop_mc_mean_var(rng, fp, y, idxs, aggregator, n_samples)
    return StateSpaceSet(reshape(μ, 1, length(μ)); warn = false),
    StateSpaceSet(reshape(σ², 1, length(σ²)); warn = false)
end

function StatsBase.mean_and_std(fp::_TransformedFDP, y::Union{Nothing, _Input} = nothing; kwargs...)
    μ, σ² = mean_and_var(fp, y; kwargs...)
    return μ, StateSpaceSet(sqrt.(Matrix(σ²)); warn = false)
end

"""
    mean(fp::FinitePropagator{...,<:TransformedPropagator}, y=nothing; kwargs...)

Monte Carlo mean in native `y` units. Each call draws a fresh `n_samples`-size batch (see
[`mean_and_var`](@ref)). If you also need the variance/std, call
[`mean_and_var`](@ref)/[`mean_and_std`](@ref) instead of `mean` and `var`/`std`
separately — calling both here pays for two independent Monte Carlo batches.
"""
function Statistics.mean(fp::_TransformedFDP, y::Union{Nothing, _Input} = nothing; kwargs...)
    mean_and_var(fp, y; kwargs...)[1]
end
"""
    var(fp::FinitePropagator{...,<:TransformedPropagator}, y=nothing; kwargs...)

Monte Carlo variance in native `y` units. See [`mean`](@ref): prefer
[`mean_and_var`](@ref) if you also need the mean.
"""
function Statistics.var(fp::_TransformedFDP, y::Union{Nothing, _Input} = nothing; kwargs...)
    mean_and_var(fp, y; kwargs...)[2]
end
"""
    std(fp::FinitePropagator{...,<:TransformedPropagator}, y=nothing; kwargs...)

Monte Carlo standard deviation in native `y` units. See [`mean`](@ref): prefer
[`mean_and_std`](@ref) if you also need the mean.
"""
function Statistics.std(fp::_TransformedFDP, y::Union{Nothing, _Input} = nothing; kwargs...)
    mean_and_std(fp, y; kwargs...)[2]
end
