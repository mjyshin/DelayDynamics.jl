## Gaussian aggregators ##
# Combine the per-lag predictive Normals of one row. `Mixture` has no `_aggregate_normal`:
# it draws jointly from one lag's GPs instead (`_rand_vec`). A Normal can carry a NaN mean
# (a NaN DeltaMode offset), never a NaN variance.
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

# A uniform Gaussian mixture has MomentMatching's mean and variance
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

# Lags with a NaN-free input column: the only lags a GP is queried at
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

The `length(pr.idxs_predicted) × length(lags)` predictive `Normal`s of `pr`, querying the GPs of each
of `lags` at its column of `Z`.
"""
function _normals(pr::Predictor, Z::AbstractMatrix{T}, lags::AbstractVector{<:Integer}) where {T}
    out = Matrix{Normal{T}}(undef, length(pr.idxs_predicted), length(lags))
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
    out = Vector{T}(undef, length(pr.idxs_predicted))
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
# A `JointPropagator`'s parts are its value and delta propagators, each on its own lags of
# `dt`. `Y` is the column-major data history (`D × K`, or `D × 1`), or `nothing`.

_parts(p::ModePropagator, Z, Y) = ((p, Z, Y),)
function _parts(p::JointPropagator, Z, Y)
    ((p.value, view(Z, :, p.lags_value), _lag_cols(Y, p.lags_value)),
        (p.delta, view(Z, :, p.lags_delta), _lag_cols(Y, p.lags_delta)))
end

_lag_cols(::Nothing, lags) = nothing
_lag_cols(Y::AbstractMatrix, lags) = size(Y, 2) == 1 ? Y : view(Y, :, lags)

_has_delta(::ModePropagator{T, M}) where {T, M} = M === DeltaMode
_has_delta(::JointPropagator) = true

# Rows of the input column that hold the phase point
_phase_rows(input, Z::AbstractMatrix) = (_n_extended(input) + 1):size(Z, 1)

# The DeltaMode offset of a part (its output rows × lags), or `nothing` for ValueMode
_offset(::ModePropagator{T, ValueMode}, Z, Y) where {T} = nothing
function _offset(p::ModePropagator{T, DeltaMode, DataOutput}, Z, Y) where {T}
    Y[p.predictor.idxs_predicted, :]
end
function _offset(p::ModePropagator{T, DeltaMode, PhaseOutput}, Z, Y) where {T}
    Z[_phase_rows(p.input, Z)[p.predictor.idxs_predicted], :]
end

_offset_col(off, k) = view(off, :, size(off, 2) == 1 ? 1 : k)

# Per-lag Normals of a part at its usable lags, shifted by the DeltaMode offset
function _part_normals(p::ModePropagator, Z, Y)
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

# `Mixture`'s candidates: the usable (part, lag) pairs with a finite offset
function _mixture_candidates(parts, offsets)
    candidates = Tuple{Int, Int}[]
    for (i, (p, Zp, _)) in enumerate(parts)
        for k in _valid_lag_cols(Zp)
            off = offsets[i]
            (off === nothing || !any(isnan, _offset_col(off, k))) &&
                push!(candidates, (i, k))
        end
    end
    return candidates
end

# `Mixture`'s draw: one uniformly chosen candidate
function _rand_vec(rng, prop, Z::AbstractMatrix{T}, Y, ::Mixture) where {T}
    parts = _parts(prop, Z, Y)
    offsets = map(((p, Zp, Yp),) -> _offset(p, Zp, Yp), parts)
    candidates = _mixture_candidates(parts, offsets)
    isempty(candidates) && return fill(T(NaN), length(idxs_predicted(prop)))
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

# The one-step predictive that `_rand_vec` draws from, as forecast rows × components: the
# Normals of the `Mixture` candidates (an equal-weight mixture), or one aggregate Normal
function _predictive_normals(prop, Z::AbstractMatrix{T}, Y, ::Mixture) where {T}
    parts = _parts(prop, Z, Y)
    offsets = map(((p, Zp, Yp),) -> _offset(p, Zp, Yp), parts)
    candidates = _mixture_candidates(parts, offsets)
    isempty(candidates) && return Matrix{Normal{T}}(undef, length(idxs_predicted(prop)), 0)
    return reduce(hcat,
        [begin
             p, Zp, _ = parts[i]
             𝒩 = _normals(p.predictor, Zp, [k])
             offsets[i] === nothing ? 𝒩 : 𝒩 .+ _offset_col(offsets[i], k)
         end
         for (i, k) in candidates])
end
function _predictive_normals(prop, Z, Y, agg::AbstractGaussianAggregator)
    𝒩 = _all_normals(prop, Z, Y)
    return reshape([_aggregate_normal(agg, view(𝒩, i, :)) for i in axes(𝒩, 1)], :, 1)
end

# Number of components `_predictive_normals` can return
_n_components(prop, ::AbstractGaussianAggregator) = 1
_n_components(prop::ModePropagator, ::Mixture) = length(_dt(prop))
function _n_components(prop::JointPropagator, ::Mixture)
    length(prop.lags_value) + length(prop.lags_delta)
end

## Arguments ##

# Positions of the requested rows `idxs` among the forecast rows
function _select_positions(prop, idxs::Union{Int, AbstractVector{Int}})
    predicted = idxs_predicted(prop)
    query = idxs isa Int ? [idxs] : collect(Int, idxs)
    missed = setdiff(query, predicted)
    isempty(missed) ||
        throw(ArgumentError(_unmodelled_msg(_output(prop), missed, predicted)))
    return [searchsortedfirst(predicted, v) for v in query]
end

function _unmodelled_msg(::DataOutput, missed, idxs)
    "data row(s) $missed are not propagated by this propagator (it propagates $idxs)"
end
function _unmodelled_msg(::PhaseOutput, missed, idxs)
    "phase coordinate(s) $missed are not modelled by this propagator (it models $idxs)"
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

const _UntransformedFP{T} = FinitePropagator{T, <:Union{ModePropagator, JointPropagator}}

"""
    rand([rng,] fp::FinitePropagator, y=nothing; idxs, aggregator=fp.aggregator) -> StateSpaceSet

One forecast draw of rows `idxs` (default: every forecast row), in the order of `idxs`. A
data propagator with a DeltaMode part needs `y`, the current data history (`dims × K`, or one column for every
lag); a phase propagator takes none.
"""
function Base.rand(
        rng::Random.AbstractRNG, fp::_UntransformedFP, y::Union{Nothing, _Input} = nothing;
        idxs::Union{Int, AbstractVector{Int}} = idxs_predicted(fp.propagator),
        aggregator::AbstractAggregator = fp.aggregator
)
    _row_sss(_rand_point(rng, fp, y; idxs, aggregator))
end
function Base.rand(fp::FinitePropagator, y::Union{Nothing, _Input} = nothing; kwargs...)
    rand(Random.default_rng(), fp, y; kwargs...)
end

# The draw as a `Vector{T}`: the rollout step uses it directly, since a `StateSpaceSet`'s
# dimension is a type parameter known only at run time here
function _rand_point(
        rng::Random.AbstractRNG, fp::_UntransformedFP{T}, y::Union{Nothing, _Input} = nothing;
        idxs::Union{Int, AbstractVector{Int}} = idxs_predicted(fp.propagator),
        aggregator::AbstractAggregator = fp.aggregator
) where {T}
    prop = fp.propagator
    Y = _history(prop, _output(prop), y, "rand")
    pos = _select_positions(prop, idxs)
    return T.(_rand_vec(rng, prop, fp.Z, Y, aggregator)[pos])
end

function StatsBase.mean_and_var(
        fp::_UntransformedFP{T}, y::Union{Nothing, _Input} = nothing;
        idxs::Union{Int, AbstractVector{Int}} = idxs_predicted(fp.propagator),
        aggregator::AbstractAggregator = fp.aggregator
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
        idxs::Union{Int, AbstractVector{Int}} = idxs_predicted(fp.propagator),
        aggregator::AbstractAggregator = fp.aggregator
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
        idxs::Union{Int, AbstractVector{Int}} = idxs_predicted(fp.propagator),
        aggregator::AbstractAggregator = fp.aggregator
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
# `rand` inverts one exact u-space draw; `mean`/`var`/`std` are Monte Carlo over `rand`.

const _TransformedFDP{T} = FinitePropagator{T, <:TransformedPropagator}

function _inner_fp(fp::_TransformedFDP)
    FinitePropagator(fp.propagator.propagator, fp.Z, fp.aggregator)
end

# The `y` history in u, once per call; `ColVecs`, so the inner `rand` does not warn per draw
_forward_y(fp::_TransformedFDP, ::Nothing) = nothing
function _forward_y(fp::_TransformedFDP, y::_Input)
    ColVecs(_forward(fp.propagator.transform, _to_colmajor(y)))
end

# One exact u-space sample, inverted to raw y units; `yζ` is already in u (`_forward_y`)
function _prop_rand_vec(
        rng::Random.AbstractRNG, fp::_TransformedFDP,
        yζ, idxs::Union{Int, AbstractVector{Int}},
        aggregator::AbstractAggregator; warn::Bool = true
)
    ζ = _rand_point(rng, _inner_fp(fp), yζ; idxs, aggregator)
    idxs_selected = idxs_predicted(fp.propagator)[_select_positions(fp.propagator, idxs)]
    return _inverse!(ζ, fp.propagator.transform, idxs_selected; warn)
end

"""
    rand([rng,] fp::FinitePropagator{...,<:TransformedPropagator}, y=nothing;
         idxs=idxs_predicted(fp.propagator), aggregator=fp.aggregator) -> StateSpaceSet

Sample from the posterior predictive distribution, in native `y` units. `y` (the current
data history) is required for `DeltaMode`/`JointMode` propagators, exactly as for the
untransformed propagator this wraps.
"""
function Base.rand(
        rng::Random.AbstractRNG, fp::_TransformedFDP,
        y::Union{Nothing, _Input} = nothing;
        idxs::Union{Int, AbstractVector{Int}} = idxs_predicted(fp.propagator),
        aggregator::AbstractAggregator = fp.aggregator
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
                 idxs=idxs_predicted(fp.propagator), aggregator=fp.aggregator, n_samples=1_000,
                 rng=Random.default_rng())

Monte Carlo mean/variance in native `y` units: a warped Gaussian has no closed-form
moments. Increase `n_samples` for a tighter estimate.
Pass `rng` for a reproducible draw.
"""
function StatsBase.mean_and_var(
        fp::_TransformedFDP, y::Union{Nothing, _Input} = nothing;
        idxs::Union{Int, AbstractVector{Int}} = idxs_predicted(fp.propagator),
        aggregator::AbstractAggregator = fp.aggregator,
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
