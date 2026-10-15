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

## PropMode helpers ##

_propmode(::DataDeltaPropagator) = DeltaMode
_propmode(::DataValuePropagator) = ValueMode
_propmode(::ExtendedDataDeltaPropagator) = DeltaMode
_propmode(::ExtendedDataValuePropagator) = ValueMode
_propmode(::PhaseDeltaPropagator) = DeltaMode
_propmode(::PhaseValuePropagator) = ValueMode

## Normal matrix builder (for mean/var moment-matching) ##
#
# _gp_marginals: uniform single-point Normal extractor.
#   SO: gp(z) → Normal; wrap in [Normal] for uniform downstream handling.
#   MO: gp(z) → FiniteMOGP (P×1); marginals(…) → Vector{Normal}.
#
# _fill_normals!: places D_gp Normals into the right rows of a D×j out matrix.
# _collect_normals: builds the D×length(lags) Normal matrix from a propagator, querying
# a GP only at `lags` (indices into `Z`/`prop.dt`) — `lags` defaults to all of them, but
# every caller that can see a NaN lag passes the pre-filtered subset from
# `_collect_valid_normals` below instead, so a GP is never queried with missing data.

# A recording pass (see `_point_dist_cached`) gets placeholders of the right size and type
function _gp_marginals(gp, z::AbstractVector)
    d = _point_dist_cached(gp, z)
    T = eltype(gp)
    d === nothing && return fill(Normal(zero(T), one(T)), HeteroscedasticGPs.outdim(gp))
    return HeteroscedasticGPs._point_marginals(d)
end

function _fill_normals!(
        out::Matrix, j::Int, gp, z::AbstractVector,
        vars_gp::AbstractVector{Int}, vars_out::AbstractVector{Int}
)
    normals = _gp_marginals(gp, z)
    @inbounds for (i, v) in enumerate(vars_gp)
        ii = searchsortedfirst(vars_out, v)
        out[ii, j] = normals[i]
    end
    return nothing
end

"""
    _collect_normals(prop, Z, lags = axes(Z, 2)) -> Matrix{Normal}

Build the `D × length(lags)` `Normal` matrix from `prop`, querying a GP at each of
`lags` (indices into `Z`/`prop.dt`).
"""
function _collect_normals(
        prop::Union{DataDeltaPropagator, DataValuePropagator},
        Z::AbstractMatrix{T}, lags::AbstractVector{<:Integer} = axes(Z, 2)
) where {T}
    D = length(prop.vars_propagated)
    out = Matrix{Normal{T}}(undef, D, length(lags))
    @inbounds for (j, k) in enumerate(lags)
        z = view(Z, :, k)
        if !isnothing(prop.gps_independent)
            _fill_normals!(
                out, j, prop.gps_independent[k], z, prop.vars_independent, prop.vars_propagated)
        end
        if !isnothing(prop.gps_correlated)
            _fill_normals!(
                out, j, prop.gps_correlated[k], z, prop.vars_correlated, prop.vars_propagated)
        end
    end
    return out
end

function _collect_normals(
        prop::Union{PhaseDeltaPropagator, PhaseValuePropagator},
        Z::AbstractMatrix{T}, lags::AbstractVector{<:Integer} = axes(Z, 2)
) where {T}
    vars_out = sort(union(prop.vars_independent, prop.vars_correlated))
    D = length(vars_out)
    out = Matrix{Normal{T}}(undef, D, length(lags))
    @inbounds for (j, k) in enumerate(lags)
        z = view(Z, :, k)
        if !isnothing(prop.gps_independent)
            _fill_normals!(
                out, j, prop.gps_independent[k], z, prop.vars_independent, vars_out)
        end
        if !isnothing(prop.gps_correlated)
            _fill_normals!(
                out, j, prop.gps_correlated[k], z, prop.vars_correlated, vars_out)
        end
    end
    return out
end

function _collect_normals(
        prop::Union{ExtendedDataDeltaPropagator, ExtendedDataValuePropagator},
        Z, lags::AbstractVector{<:Integer} = axes(Z, 2)
)
    _collect_normals(prop.propagator, Z, lags)
end

"""
    _collect_valid_normals(prop, Z, offset = nothing) -> Matrix{Normal}

Builds the per-lag `Normal` matrix like [`_collect_normals`](@ref), but only for lags
whose phase point `Z[:, k]` is NaN-free — a GP is never queried at a NaN lag. When
`offset` (DeltaMode's `y`-history) is given, the surviving lags are shifted by it
directly; `offset`'s own NaN entries are handled later, per-dimension, by
[`_finite_mean`](@ref) — see the comment above that function for why.
"""
function _collect_valid_normals(
        prop, Z::AbstractMatrix, offset::Union{Nothing, AbstractMatrix} = nothing
)
    valid = _valid_lag_cols(Z)
    𝒩 = _collect_normals(prop, Z, valid)
    isnothing(offset) && return 𝒩
    off = size(offset, 2) == 1 ? offset : view(offset, :, valid)
    return 𝒩 .+ off
end

## Joint GP sampler (for rand with Mixture aggregator) ##
#
# Sampling via marginal Normals loses cross-dimension correlation for PCA GPs.
# For Mixture, sample jointly from each GP using its native rand.

# One draw from the single-point distribution (from the point table, if one is active)
function _gp_sample(rng, gp, z)
    d = _point_dist_cached(gp, z)
    d === nothing && return zeros(eltype(gp), HeteroscedasticGPs.outdim(gp))
    return d isa Normal ? [rand(rng, d)] : rand(rng, d)
end

# Restrict `lags` to those with a finite DeltaMode `y`-offset — `Mixture`'s native
# sampling must not draw a lag whose additive offset is itself NaN.
function _finite_y_lags(lags, Y::AbstractMatrix, vars::Vector{Int})
    filter(lags) do k
        y_k = size(Y, 2) == 1 ? 1 : k
        !any(isnan, view(Y, vars, y_k))
    end
end

function _sample_at_lag(rng, prop, Z::AbstractMatrix, k::Int)
    D = length(prop.vars_propagated)
    z = view(Z, :, k)
    T = eltype(Z)
    y_out = Vector{T}(undef, D)
    if !isnothing(prop.gps_independent)
        samp = _gp_sample(rng, prop.gps_independent[k], z)
        @inbounds for (j, v) in enumerate(prop.vars_independent)
            y_out[searchsortedfirst(prop.vars_propagated, v)] = samp[j]
        end
    end
    if !isnothing(prop.gps_correlated)
        samp = _gp_sample(rng, prop.gps_correlated[k], z)
        @inbounds for (j, v) in enumerate(prop.vars_correlated)
            y_out[searchsortedfirst(prop.vars_propagated, v)] = samp[j]
        end
    end
    return y_out
end

function _phase_sample_at_lag(rng, prop, Z::AbstractMatrix, k::Int)
    vars_out = sort(union(prop.vars_independent, prop.vars_correlated))
    P = length(vars_out)
    z = view(Z, :, k)
    T = eltype(Z)
    z_out = Vector{T}(undef, P)
    if !isnothing(prop.gps_independent)
        samp = _gp_sample(rng, prop.gps_independent[k], z)
        @inbounds for (j, v) in enumerate(prop.vars_independent)
            z_out[searchsortedfirst(vars_out, v)] = samp[j]
        end
    end
    if !isnothing(prop.gps_correlated)
        samp = _gp_sample(rng, prop.gps_correlated[k], z)
        @inbounds for (j, v) in enumerate(prop.vars_correlated)
            z_out[searchsortedfirst(vars_out, v)] = samp[j]
        end
    end
    return z_out
end

## Variable selection helper ##

function _select_vars(vars_out::Vector{Int}, idxs::Union{Int, AbstractVector{Int}})
    vars_query = idxs isa Int ? [idxs] : idxs
    missed = setdiff(vars_query, vars_out)
    isempty(missed) || throw(ArgumentError(
        "data row(s) $missed are not propagated by this propagator (it propagates $vars_out)"))
    vars_selected = intersect(vars_out, vars_query)
    pos_selected = [findfirst(==(v), vars_out) for v in vars_selected]
    return vars_selected, pos_selected
end

## FiniteDataPropagator — single-mode data variants ##

const _DataProp{T, P, D, K} = Union{
    DataDeltaPropagator{T, P, D, K},
    DataValuePropagator{T, P, D, K},
    ExtendedDataDeltaPropagator{T, P, D, K},
    ExtendedDataValuePropagator{T, P, D, K}
}

function _rand_single(rng, prop, Z, M, y, D, ::Mixture)
    valid = _valid_lag_cols(Z)
    Y = nothing
    if M === DeltaMode
        Y = _to_colmajor(y)
        valid = _finite_y_lags(valid, Y, prop.vars_propagated)
    end
    T = eltype(Z)
    isempty(valid) && return fill(T(NaN), D)
    k = rand(rng, valid)
    samp = _sample_at_lag(rng, prop, Z, k)
    if M === DeltaMode
        y_k = size(Y, 2) == 1 ? 1 : k
        samp .+= Y[prop.vars_propagated, y_k]
    end
    return samp
end
function _rand_single(rng, prop, Z, M, y, D, agg::AbstractGaussianAggregator)
    offset = M === DeltaMode ? _to_colmajor(y)[prop.vars_propagated, :] : nothing
    𝒩 = _collect_valid_normals(prop, Z, offset)
    return [rand(rng, _aggregate_normal(agg, view(𝒩, i, :))) for i in 1:D]
end

function Base.rand(
        rng::Random.AbstractRNG,
        fp::FiniteDataPropagator{T, P, D, K, <:_DataProp{T, P, D, K}},
        y::Union{Nothing, _Input} = nothing;
        idxs::Union{Int, AbstractVector{Int}} = fp.propagator.vars_propagated,
        aggregator::AbstractAggregator = Mixture()
) where {T, P, D, K}
    M = _propmode(fp.propagator)
    M === DeltaMode && isnothing(y) &&
        throw(
            ArgumentError("DeltaMode rand requires y (the current data history, dims × K)")
        )
    prop = fp.propagator isa
           Union{ExtendedDataDeltaPropagator, ExtendedDataValuePropagator} ?
           fp.propagator.propagator : fp.propagator

    y_out = _rand_single(rng, prop, fp.Z, M, y, D, aggregator)
    vars_selected, pos_selected = _select_vars(prop.vars_propagated, idxs)
    out = y_out[pos_selected]
    return StateSpaceSet(reshape(T.(out), 1, length(vars_selected)); warn = false)
end

function Base.rand(
        fp::FiniteDataPropagator{<:Any, <:Any, <:Any, <:Any, <:_DataProp},
        y::Union{Nothing, _Input} = nothing; kwargs...
)
    rand(Random.default_rng(), fp, y; kwargs...)
end

function Statistics.mean(
        fp::FiniteDataPropagator{T, P, D, K, <:_DataProp{T, P, D, K}},
        y::Union{Nothing, _Input} = nothing;
        idxs::Union{Int, AbstractVector{Int}} = fp.propagator.vars_propagated,
        aggregator::AbstractAggregator = Mixture()
) where {T, P, D, K}
    M = _propmode(fp.propagator)
    prop = fp.propagator isa
           Union{ExtendedDataDeltaPropagator, ExtendedDataValuePropagator} ?
           fp.propagator.propagator : fp.propagator
    offset = if M === DeltaMode
        isnothing(y) && throw(
            ArgumentError("DeltaMode mean requires y (the current data history)")
        )
        _to_colmajor(y)[prop.vars_propagated, :]
    end
    𝒩 = _collect_valid_normals(fp.propagator, fp.Z, offset)
    vars_selected, pos_selected = _select_vars(prop.vars_propagated, idxs)
    # mean formula is aggregator-invariant. kwarg kept for API symmetry with var/rand
    out = [_aggregate_mean(view(𝒩, ii, :)) for ii in pos_selected]
    return StateSpaceSet(reshape(T.(out), 1, length(vars_selected)); warn = false)
end

# Takes no `y`: DeltaMode's `y`-offset is a deterministic shift, and variance is
# translation-invariant, so it doesn't affect the spread. See `FiniteDataPropagator`'s
# admonition for the resulting interaction with a NaN in `y`.
function Statistics.var(
        fp::FiniteDataPropagator{T, P, D, K, <:_DataProp{T, P, D, K}};
        idxs::Union{Int, AbstractVector{Int}} = fp.propagator.vars_propagated,
        aggregator::AbstractAggregator = Mixture()
) where {T, P, D, K}
    prop = fp.propagator isa
           Union{ExtendedDataDeltaPropagator, ExtendedDataValuePropagator} ?
           fp.propagator.propagator : fp.propagator
    𝒩 = _collect_valid_normals(fp.propagator, fp.Z)
    vars_selected, pos_selected = _select_vars(prop.vars_propagated, idxs)
    out = Vector{T}(undef, length(vars_selected))
    @inbounds for (i, ii) in enumerate(pos_selected)
        out[i] = _aggregate_variance(aggregator, view(𝒩, ii, :))
    end
    return StateSpaceSet(reshape(out, 1, length(vars_selected)); warn = false)
end

function Statistics.std(
        fp::FiniteDataPropagator{T, P, D, K, <:_DataProp{T, P, D, K}};
        idxs::Union{Int, AbstractVector{Int}} = fp.propagator.vars_propagated,
        aggregator::AbstractAggregator = Mixture()
) where {T, P, D, K}
    StateSpaceSet(sqrt.(Matrix(var(fp; idxs, aggregator))); warn = false)
end

function StatsBase.mean_and_var(
        fp::FiniteDataPropagator{T, P, D, K, <:_DataProp{T, P, D, K}},
        y::Union{Nothing, _Input} = nothing;
        idxs::Union{Int, AbstractVector{Int}} = fp.propagator.vars_propagated,
        aggregator::AbstractAggregator = Mixture()
) where {T, P, D, K}
    M = _propmode(fp.propagator)
    prop = fp.propagator isa
           Union{ExtendedDataDeltaPropagator, ExtendedDataValuePropagator} ?
           fp.propagator.propagator : fp.propagator
    offset = if M === DeltaMode
        isnothing(y) && throw(ArgumentError("DeltaMode mean_and_var requires y"))
        _to_colmajor(y)[prop.vars_propagated, :]
    end
    𝒩 = _collect_valid_normals(fp.propagator, fp.Z, offset)
    vars_selected, pos_selected = _select_vars(prop.vars_propagated, idxs)
    μv = Vector{T}(undef, length(vars_selected))
    σ²v = Vector{T}(undef, length(vars_selected))
    @inbounds for (i, ii) in enumerate(pos_selected)
        row = view(𝒩, ii, :)
        μv[i] = _aggregate_mean(row)
        σ²v[i] = _aggregate_variance(aggregator, row)
    end
    return StateSpaceSet(reshape(μv, 1, length(vars_selected)); warn = false),
    StateSpaceSet(reshape(σ²v, 1, length(vars_selected)); warn = false)
end

function StatsBase.mean_and_std(
        fp::FiniteDataPropagator{T, P, D, K, <:_DataProp{T, P, D, K}},
        y::Union{Nothing, _Input} = nothing;
        idxs::Union{Int, AbstractVector{Int}} = fp.propagator.vars_propagated,
        aggregator::AbstractAggregator = Mixture()
) where {T, P, D, K}
    μ, σ² = mean_and_var(fp, y; idxs, aggregator)
    return μ, StateSpaceSet(sqrt.(Matrix(σ²)); warn = false)
end

## FiniteDataPropagator — JointDataPropagator ##

# Shared by JointDataPropagator and JointExtendedDataPropagator's rand/mean/var (identical
# logic on all of them: prop.delta/prop.value/prop.vars_propagated have the same field names, whether
# `prop` is a plain JointDataPropagator or an ExtendedData* one).

# mean, one selected variable at a time: combine that variable's delta- and value-mode
# Normals (whichever of the two propagate it) via the aggregator-invariant mean formula.
function _joint_mean_vec(
        prop, Z::AbstractMatrix, Ym::AbstractMatrix, vars_selected, T::Type)
    dt_delta = prop.dt .∈ Ref(prop.delta.dt)
    dt_value = prop.dt .∈ Ref(prop.value.dt)
    𝒩_delta = _collect_valid_normals(
        prop.delta, Z[:, dt_delta], Ym[prop.delta.vars_propagated, dt_delta])
    𝒩_value = _collect_valid_normals(prop.value, Z[:, dt_value])
    out = Vector{T}(undef, length(vars_selected))
    @inbounds for (k, v) in enumerate(vars_selected)
        d_idx = findfirst(==(v), prop.delta.vars_propagated)
        v_idx = findfirst(==(v), prop.value.vars_propagated)
        𝒩 = vcat(
            isnothing(d_idx) ? Normal{T}[] : vec(𝒩_delta[d_idx, :]),
            isnothing(v_idx) ? Normal{T}[] : vec(𝒩_value[v_idx, :])
        )
        out[k] = _aggregate_mean(𝒩)
    end
    return out
end

# var, same combining shape as `_joint_mean_vec` but no `y`/offset (variance is
# translation-invariant, so DeltaMode's offset doesn't affect it).
function _joint_var_vec(prop, Z::AbstractMatrix, vars_selected, T::Type, aggregator)
    dt_delta = prop.dt .∈ Ref(prop.delta.dt)
    dt_value = prop.dt .∈ Ref(prop.value.dt)
    𝒩_delta = _collect_valid_normals(prop.delta, Z[:, dt_delta])
    𝒩_value = _collect_valid_normals(prop.value, Z[:, dt_value])
    out = Vector{T}(undef, length(vars_selected))
    @inbounds for (k, v) in enumerate(vars_selected)
        d_idx = findfirst(==(v), prop.delta.vars_propagated)
        v_idx = findfirst(==(v), prop.value.vars_propagated)
        𝒩 = vcat(
            isnothing(d_idx) ? Normal{T}[] : vec(𝒩_delta[d_idx, :]),
            isnothing(v_idx) ? Normal{T}[] : vec(𝒩_value[v_idx, :])
        )
        out[k] = _aggregate_variance(aggregator, 𝒩)
    end
    return out
end

function _rand_joint(rng, prop, Z, dt_delta, dt_value, Ym, vars_selected, T, ::Mixture)
    zs_value = view(Z, :, dt_value)
    zs_delta = view(Z, :, dt_delta)
    Kv = sum(dt_value)
    valid_v = _valid_lag_cols(zs_value)
    valid_d = _finite_y_lags(_valid_lag_cols(zs_delta), Ym, prop.delta.vars_propagated)
    candidates = vcat(valid_v, Kv .+ valid_d)
    isempty(candidates) && return fill(T(NaN), length(vars_selected))
    idx = rand(rng, candidates)
    if idx ≤ Kv
        samp = _sample_at_lag(rng, prop.value, zs_value, idx)
    else
        k = idx - Kv
        samp = _sample_at_lag(rng, prop.delta, zs_delta, k)
        y_k = size(Ym, 2) == 1 ? 1 : k
        samp .+= Ym[prop.delta.vars_propagated, y_k]
    end
    out = Vector{T}(undef, length(vars_selected))
    @inbounds for (i, v) in enumerate(vars_selected)
        ii = findfirst(==(v), prop.vars_propagated)
        out[i] = isnothing(ii) ? zero(T) : samp[ii]
    end
    return out
end
function _rand_joint(
        rng, prop, Z, dt_delta, dt_value, Ym, vars_selected, T, agg::AbstractGaussianAggregator)
    𝒩_delta = _collect_valid_normals(
        prop.delta, Z[:, dt_delta], Ym[prop.delta.vars_propagated, dt_delta])
    𝒩_value = _collect_valid_normals(prop.value, Z[:, dt_value])
    out = Vector{T}(undef, length(vars_selected))
    @inbounds for (k, v) in enumerate(vars_selected)
        d_idx = findfirst(==(v), prop.delta.vars_propagated)
        v_idx = findfirst(==(v), prop.value.vars_propagated)
        𝒩 = vcat(
            isnothing(d_idx) ? Normal{T}[] : vec(𝒩_delta[d_idx, :]),
            isnothing(v_idx) ? Normal{T}[] : vec(𝒩_value[v_idx, :])
        )
        out[k] = rand(rng, _aggregate_normal(agg, 𝒩))
    end
    return out
end

function Base.rand(
        rng::Random.AbstractRNG,
        fp::FiniteDataPropagator{T, P, D, K, <:JointDataPropagator{T, P, D, K}},
        Y::Union{Nothing, _Input} = nothing;
        idxs::Union{Int, AbstractVector{Int}} = fp.propagator.vars_propagated,
        aggregator::AbstractAggregator = Mixture()
) where {T, P, D, K}
    isnothing(Y) && throw(ArgumentError("JointDataPropagator rand requires Y"))
    prop = fp.propagator
    vars_selected = intersect(prop.vars_propagated, idxs isa Int ? [idxs] : idxs)
    Ym = _to_colmajor(Y)
    dt_delta = prop.dt .∈ Ref(prop.delta.dt)
    dt_value = prop.dt .∈ Ref(prop.value.dt)
    out = _rand_joint(rng, prop, fp.Z, dt_delta, dt_value, Ym, vars_selected, T, aggregator)
    return StateSpaceSet(reshape(out, 1, length(vars_selected)); warn = false)
end

function Base.rand(
        fp::FiniteDataPropagator{<:Any, <:Any, <:Any, <:Any, <:JointDataPropagator},
        Y::Union{Nothing, _Input} = nothing; kwargs...
)
    rand(Random.default_rng(), fp, Y; kwargs...)
end

function Statistics.mean(
        fp::FiniteDataPropagator{T, P, D, K, <:JointDataPropagator{T, P, D, K}},
        Y::_Input;
        idxs::Union{Int, AbstractVector{Int}} = fp.propagator.vars_propagated,
        aggregator::AbstractAggregator = Mixture()
) where {T, P, D, K}
    prop = fp.propagator
    vars_selected = intersect(prop.vars_propagated, idxs isa Int ? [idxs] : idxs)
    out = _joint_mean_vec(prop, fp.Z, _to_colmajor(Y), vars_selected, T)
    return StateSpaceSet(reshape(out, 1, length(vars_selected)); warn = false)
end

# Takes no `y`, same reasoning as the single-mode `var` above.
function Statistics.var(
        fp::FiniteDataPropagator{T, P, D, K, <:JointDataPropagator{T, P, D, K}};
        idxs::Union{Int, AbstractVector{Int}} = fp.propagator.vars_propagated,
        aggregator::AbstractAggregator = Mixture()
) where {T, P, D, K}
    prop = fp.propagator
    vars_selected = intersect(prop.vars_propagated, idxs isa Int ? [idxs] : idxs)
    out = _joint_var_vec(prop, fp.Z, vars_selected, T, aggregator)
    return StateSpaceSet(reshape(out, 1, length(vars_selected)); warn = false)
end

## FiniteDataPropagator — JointExtendedDataPropagator ##
#
# ExtendedData* wrappers delegate gps_independent/gps_correlated/vars_* via getproperty to their
# inner DataDelta/ValuePropagator. So _sample_at_lag and _collect_normals work on the
# ExtendedData sub-propagators without special-casing.

function Base.rand(
        rng::Random.AbstractRNG,
        fp::FiniteDataPropagator{T, P, D, K, <:JointExtendedDataPropagator{T, P, D, K}},
        Y::Union{Nothing, _Input} = nothing;
        idxs::Union{Int, AbstractVector{Int}} = fp.propagator.vars_propagated,
        aggregator::AbstractAggregator = Mixture()
) where {T, P, D, K}
    isnothing(Y) && throw(ArgumentError("JointExtendedDataPropagator rand requires Y"))
    prop = fp.propagator
    vars_selected = intersect(prop.vars_propagated, idxs isa Int ? [idxs] : idxs)
    Ym = _to_colmajor(Y)
    dt_delta = prop.dt .∈ Ref(prop.delta.dt)
    dt_value = prop.dt .∈ Ref(prop.value.dt)
    out = _rand_joint(rng, prop, fp.Z, dt_delta, dt_value, Ym, vars_selected, T, aggregator)
    return StateSpaceSet(reshape(out, 1, length(vars_selected)); warn = false)
end

function Base.rand(
        fp::FiniteDataPropagator{<:Any, <:Any, <:Any, <:Any, <:JointExtendedDataPropagator},
        Y::Union{Nothing, _Input} = nothing; kwargs...
)
    rand(Random.default_rng(), fp, Y; kwargs...)
end

function Statistics.mean(
        fp::FiniteDataPropagator{T, P, D, K, <:JointExtendedDataPropagator{T, P, D, K}},
        Y::_Input;
        idxs::Union{Int, AbstractVector{Int}} = fp.propagator.vars_propagated,
        aggregator::AbstractAggregator = Mixture()
) where {T, P, D, K}
    prop = fp.propagator
    vars_selected = intersect(prop.vars_propagated, idxs isa Int ? [idxs] : idxs)
    out = _joint_mean_vec(prop, fp.Z, _to_colmajor(Y), vars_selected, T)
    return StateSpaceSet(reshape(out, 1, length(vars_selected)); warn = false)
end

function Statistics.var(
        fp::FiniteDataPropagator{T, P, D, K, <:JointExtendedDataPropagator{T, P, D, K}};
        idxs::Union{Int, AbstractVector{Int}} = fp.propagator.vars_propagated,
        aggregator::AbstractAggregator = Mixture()
) where {T, P, D, K}
    prop = fp.propagator
    vars_selected = intersect(prop.vars_propagated, idxs isa Int ? [idxs] : idxs)
    out = _joint_var_vec(prop, fp.Z, vars_selected, T, aggregator)
    return StateSpaceSet(reshape(out, 1, length(vars_selected)); warn = false)
end

## FinitePhasePropagator — single-mode phase variants ##

const _PhaseProp{T, P, K} = Union{
    PhaseDeltaPropagator{T, P, K}, PhaseValuePropagator{T, P, K}}

# The phase coordinates `prop` models (all of `1:P` unless some are known, e.g. clocks)
_phase_vars_out(prop::_PhaseProp) = sort(union(prop.vars_independent, prop.vars_correlated))
_phase_vars_out(prop::JointPhasePropagator) = _phase_vars_out(prop.value)

function _phase_positions(vars_out, idxs)
    map(idxs isa Int ? (idxs:idxs) : idxs) do v
        i = findfirst(==(v), vars_out)
        i === nothing && throw(ArgumentError(
            "phase coordinate $v is not modelled by this propagator (it models $vars_out)"))
        i
    end
end

function _rand_phase_single(rng, prop, Z, vars_out, M, ::Mixture)
    valid = _valid_lag_cols(Z)
    T = eltype(Z)
    isempty(valid) && return fill(T(NaN), length(vars_out))
    k = rand(rng, valid)
    samp = _phase_sample_at_lag(rng, prop, Z, k)
    if M === DeltaMode
        samp .+= Z[vars_out, k]
    end
    return samp
end
function _rand_phase_single(rng, prop, Z, vars_out, M, agg::AbstractGaussianAggregator)
    offset = M === DeltaMode ? Z[vars_out, :] : nothing
    𝒩 = _collect_valid_normals(prop, Z, offset)
    P = length(vars_out)
    return [rand(rng, _aggregate_normal(agg, view(𝒩, i, :))) for i in 1:P]
end

function Base.rand(
        rng::Random.AbstractRNG,
        fp::FinitePhasePropagator{T, P, K, <:_PhaseProp{T, P, K}};
        idxs::Union{Int, AbstractVector{Int}} = _phase_vars_out(fp.propagator),
        aggregator::AbstractAggregator = Mixture()
) where {T, P, K}
    M = _propmode(fp.propagator)
    vars_out = sort(union(fp.propagator.vars_independent, fp.propagator.vars_correlated))

    z_out = _rand_phase_single(rng, fp.propagator, fp.Z, vars_out, M, aggregator)
    vars_selected = idxs isa Int ? (idxs:idxs) : idxs
    pos_selected = _phase_positions(vars_out, vars_selected)
    out = z_out[pos_selected]
    return StateSpaceSet(reshape(T.(out), 1, length(vars_selected)); warn = false)
end

function Base.rand(
        fp::FinitePhasePropagator{<:Any, <:Any, <:Any, <:_PhaseProp};
        kwargs...
)
    rand(Random.default_rng(), fp; kwargs...)
end

function Statistics.mean(
        fp::FinitePhasePropagator{T, P, K, <:_PhaseProp{T, P, K}};
        idxs::Union{Int, AbstractVector{Int}} = _phase_vars_out(fp.propagator),
        aggregator::AbstractAggregator = Mixture()
) where {T, P, K}
    M = _propmode(fp.propagator)
    vars_out = sort(union(fp.propagator.vars_independent, fp.propagator.vars_correlated))
    offset = M === DeltaMode ? fp.Z[vars_out, :] : nothing
    𝒩 = _collect_valid_normals(fp.propagator, fp.Z, offset)
    vars_selected = idxs isa Int ? (idxs:idxs) : idxs
    pos_selected = _phase_positions(vars_out, vars_selected)
    out = [_aggregate_mean(view(𝒩, ii, :)) for ii in pos_selected]
    return StateSpaceSet(reshape(T.(out), 1, length(vars_selected)); warn = false)
end

function Statistics.var(
        fp::FinitePhasePropagator{T, P, K, <:_PhaseProp{T, P, K}};
        idxs::Union{Int, AbstractVector{Int}} = _phase_vars_out(fp.propagator),
        aggregator::AbstractAggregator = Mixture()
) where {T, P, K}
    vars_out = sort(union(fp.propagator.vars_independent, fp.propagator.vars_correlated))
    𝒩 = _collect_valid_normals(fp.propagator, fp.Z)
    vars_selected = idxs isa Int ? (idxs:idxs) : idxs
    pos_selected = _phase_positions(vars_out, vars_selected)
    out = Vector{T}(undef, length(vars_selected))
    @inbounds for (i, ii) in enumerate(pos_selected)
        out[i] = _aggregate_variance(aggregator, view(𝒩, ii, :))
    end
    return StateSpaceSet(reshape(out, 1, length(vars_selected)); warn = false)
end

function Statistics.std(
        fp::FinitePhasePropagator{T, P, K, <:_PhaseProp{T, P, K}};
        idxs::Union{Int, AbstractVector{Int}} = _phase_vars_out(fp.propagator),
        aggregator::AbstractAggregator = Mixture()
) where {T, P, K}
    StateSpaceSet(sqrt.(Matrix(var(fp; idxs, aggregator))); warn = false)
end

function StatsBase.mean_and_var(
        fp::FinitePhasePropagator{T, P, K, <:_PhaseProp{T, P, K}};
        idxs::Union{Int, AbstractVector{Int}} = _phase_vars_out(fp.propagator),
        aggregator::AbstractAggregator = Mixture()
) where {T, P, K}
    M = _propmode(fp.propagator)
    vars_out = sort(union(fp.propagator.vars_independent, fp.propagator.vars_correlated))
    offset = M === DeltaMode ? fp.Z[vars_out, :] : nothing
    𝒩 = _collect_valid_normals(fp.propagator, fp.Z, offset)
    vars_selected = idxs isa Int ? (idxs:idxs) : idxs
    pos_selected = _phase_positions(vars_out, vars_selected)
    μv = Vector{T}(undef, length(vars_selected))
    σ²v = Vector{T}(undef, length(vars_selected))
    @inbounds for (i, ii) in enumerate(pos_selected)
        row = view(𝒩, ii, :)
        μv[i] = _aggregate_mean(row)
        σ²v[i] = _aggregate_variance(aggregator, row)
    end
    return StateSpaceSet(reshape(μv, 1, length(vars_selected)); warn = false),
    StateSpaceSet(reshape(σ²v, 1, length(vars_selected)); warn = false)
end

function StatsBase.mean_and_std(
        fp::FinitePhasePropagator{T, P, K, <:_PhaseProp{T, P, K}};
        idxs::Union{Int, AbstractVector{Int}} = _phase_vars_out(fp.propagator),
        aggregator::AbstractAggregator = Mixture()
) where {T, P, K}
    μ, σ² = mean_and_var(fp; idxs, aggregator)
    return μ, StateSpaceSet(sqrt.(Matrix(σ²)); warn = false)
end

## FinitePhasePropagator — JointPhasePropagator ##

function _rand_joint_phase(
        rng, prop, Z, dt_delta, dt_value, vars_out_delta, vars_out_value, T, P, ::Mixture)
    zs_value = view(Z, :, dt_value)
    zs_delta = view(Z, :, dt_delta)
    Kv = sum(dt_value)
    candidates = vcat(_valid_lag_cols(zs_value), Kv .+ _valid_lag_cols(zs_delta))
    isempty(candidates) && return fill(T(NaN), length(vars_out_value))
    idx = rand(rng, candidates)
    if idx ≤ Kv
        return _phase_sample_at_lag(rng, prop.value, zs_value, idx)
    else
        k = idx - Kv
        samp = _phase_sample_at_lag(rng, prop.delta, zs_delta, k)
        samp .+= zs_delta[vars_out_delta, k]
        return samp
    end
end
function _rand_joint_phase(rng, prop, Z, dt_delta, dt_value, vars_out_delta,
        vars_out_value, T, P, agg::AbstractGaussianAggregator)
    𝒩_delta = _collect_valid_normals(
        prop.delta, Z[:, dt_delta], Z[vars_out_delta, dt_delta])
    𝒩_value = _collect_valid_normals(prop.value, Z[:, dt_value])
    out = Vector{T}(undef, length(vars_out_value))
    @inbounds for (k, v) in enumerate(vars_out_value)
        d_idx = findfirst(==(v), vars_out_delta)
        v_idx = findfirst(==(v), vars_out_value)
        𝒩 = vcat(
            isnothing(d_idx) ? Normal{T}[] : vec(𝒩_delta[d_idx, :]),
            isnothing(v_idx) ? Normal{T}[] : vec(𝒩_value[v_idx, :])
        )
        out[k] = rand(rng, _aggregate_normal(agg, 𝒩))
    end
    return out
end

function Base.rand(
        rng::Random.AbstractRNG,
        fp::FinitePhasePropagator{T, P, K, <:JointPhasePropagator{T, P, K}};
        idxs::Union{Int, AbstractVector{Int}} = _phase_vars_out(fp.propagator),
        aggregator::AbstractAggregator = Mixture()
) where {T, P, K}
    prop = fp.propagator
    vars_out_delta = sort(union(prop.delta.vars_independent, prop.delta.vars_correlated))
    vars_out_value = sort(union(prop.value.vars_independent, prop.value.vars_correlated))
    dt_delta = prop.dt .∈ Ref(prop.delta.dt)
    dt_value = prop.dt .∈ Ref(prop.value.dt)
    vars_selected = idxs isa Int ? (idxs:idxs) : idxs

    z_out = _rand_joint_phase(
        rng, prop, fp.Z, dt_delta, dt_value, vars_out_delta, vars_out_value, T, P, aggregator)
    pos_selected = _phase_positions(vars_out_value, vars_selected)
    return StateSpaceSet(reshape(T.(z_out[pos_selected]), 1, length(vars_selected)); warn = false)
end

function Base.rand(
        fp::FinitePhasePropagator{<:Any, <:Any, <:Any, <:JointPhasePropagator};
        kwargs...
)
    rand(Random.default_rng(), fp; kwargs...)
end

function Statistics.mean(
        fp::FinitePhasePropagator{T, P, K, <:JointPhasePropagator{T, P, K}};
        idxs::Union{Int, AbstractVector{Int}} = _phase_vars_out(fp.propagator),
        aggregator::AbstractAggregator = Mixture()
) where {T, P, K}
    prop = fp.propagator
    vars_out_delta = sort(union(prop.delta.vars_independent, prop.delta.vars_correlated))
    vars_out_value = sort(union(prop.value.vars_independent, prop.value.vars_correlated))
    dt_delta = prop.dt .∈ Ref(prop.delta.dt)
    dt_value = prop.dt .∈ Ref(prop.value.dt)
    𝒩_delta = _collect_valid_normals(
        prop.delta, fp.Z[:, dt_delta], fp.Z[vars_out_delta, dt_delta])
    𝒩_value = _collect_valid_normals(prop.value, fp.Z[:, dt_value])
    vars_selected = idxs isa Int ? (idxs:idxs) : idxs
    _phase_positions(vars_out_value, vars_selected)   # throw for an unmodelled coordinate
    out = Vector{T}(undef, length(vars_selected))
    @inbounds for (k, v) in enumerate(vars_selected)
        d_idx = findfirst(==(v), vars_out_delta)
        v_idx = findfirst(==(v), vars_out_value)
        𝒩 = vcat(
            isnothing(d_idx) ? Normal{T}[] : vec(𝒩_delta[d_idx, :]),
            isnothing(v_idx) ? Normal{T}[] : vec(𝒩_value[v_idx, :])
        )
        out[k] = _aggregate_mean(𝒩)
    end
    return StateSpaceSet(reshape(T.(out), 1, length(vars_selected)); warn = false)
end

function Statistics.var(
        fp::FinitePhasePropagator{T, P, K, <:JointPhasePropagator{T, P, K}};
        idxs::Union{Int, AbstractVector{Int}} = _phase_vars_out(fp.propagator),
        aggregator::AbstractAggregator = Mixture()
) where {T, P, K}
    prop = fp.propagator
    vars_out_delta = sort(union(prop.delta.vars_independent, prop.delta.vars_correlated))
    vars_out_value = sort(union(prop.value.vars_independent, prop.value.vars_correlated))
    dt_delta = prop.dt .∈ Ref(prop.delta.dt)
    dt_value = prop.dt .∈ Ref(prop.value.dt)
    𝒩_delta = _collect_valid_normals(prop.delta, fp.Z[:, dt_delta])
    𝒩_value = _collect_valid_normals(prop.value, fp.Z[:, dt_value])
    vars_selected = idxs isa Int ? (idxs:idxs) : idxs
    _phase_positions(vars_out_value, vars_selected)   # throw for an unmodelled coordinate
    out = Vector{T}(undef, length(vars_selected))
    @inbounds for (k, v) in enumerate(vars_selected)
        d_idx = findfirst(==(v), vars_out_delta)
        v_idx = findfirst(==(v), vars_out_value)
        𝒩 = vcat(
            isnothing(d_idx) ? Normal{T}[] : vec(𝒩_delta[d_idx, :]),
            isnothing(v_idx) ? Normal{T}[] : vec(𝒩_value[v_idx, :])
        )
        out[k] = _aggregate_variance(aggregator, 𝒩)
    end
    return StateSpaceSet(reshape(out, 1, length(vars_selected)); warn = false)
end

## Missing std / mean_and_var / mean_and_std for Joint variants ##

function Statistics.std(
        fp::FiniteDataPropagator{T, P, D, K, <:JointDataPropagator{T, P, D, K}};
        idxs::Union{Int, AbstractVector{Int}} = fp.propagator.vars_propagated,
        aggregator::AbstractAggregator = Mixture()
) where {T, P, D, K}
    StateSpaceSet(sqrt.(Matrix(var(fp; idxs, aggregator))); warn = false)
end

function StatsBase.mean_and_var(
        fp::FiniteDataPropagator{T, P, D, K, <:JointDataPropagator{T, P, D, K}},
        Y::_Input;
        idxs::Union{Int, AbstractVector{Int}} = fp.propagator.vars_propagated,
        aggregator::AbstractAggregator = Mixture()
) where {T, P, D, K}
    return mean(fp, Y; idxs, aggregator), var(fp; idxs, aggregator)
end

function StatsBase.mean_and_std(
        fp::FiniteDataPropagator{T, P, D, K, <:JointDataPropagator{T, P, D, K}},
        Y::_Input;
        idxs::Union{Int, AbstractVector{Int}} = fp.propagator.vars_propagated,
        aggregator::AbstractAggregator = Mixture()
) where {T, P, D, K}
    μ, σ² = mean_and_var(fp, Y; idxs, aggregator)
    return μ, StateSpaceSet(sqrt.(Matrix(σ²)); warn = false)
end

function Statistics.std(
        fp::FiniteDataPropagator{T, P, D, K, <:JointExtendedDataPropagator{T, P, D, K}};
        idxs::Union{Int, AbstractVector{Int}} = fp.propagator.vars_propagated,
        aggregator::AbstractAggregator = Mixture()
) where {T, P, D, K}
    StateSpaceSet(sqrt.(Matrix(var(fp; idxs, aggregator))); warn = false)
end

function StatsBase.mean_and_var(
        fp::FiniteDataPropagator{T, P, D, K, <:JointExtendedDataPropagator{T, P, D, K}},
        Y::_Input;
        idxs::Union{Int, AbstractVector{Int}} = fp.propagator.vars_propagated,
        aggregator::AbstractAggregator = Mixture()
) where {T, P, D, K}
    return mean(fp, Y; idxs, aggregator), var(fp; idxs, aggregator)
end

function StatsBase.mean_and_std(
        fp::FiniteDataPropagator{T, P, D, K, <:JointExtendedDataPropagator{T, P, D, K}},
        Y::_Input;
        idxs::Union{Int, AbstractVector{Int}} = fp.propagator.vars_propagated,
        aggregator::AbstractAggregator = Mixture()
) where {T, P, D, K}
    μ, σ² = mean_and_var(fp, Y; idxs, aggregator)
    return μ, StateSpaceSet(sqrt.(Matrix(σ²)); warn = false)
end

function Statistics.std(
        fp::FinitePhasePropagator{T, P, K, <:JointPhasePropagator{T, P, K}};
        idxs::Union{Int, AbstractVector{Int}} = _phase_vars_out(fp.propagator),
        aggregator::AbstractAggregator = Mixture()
) where {T, P, K}
    StateSpaceSet(sqrt.(Matrix(var(fp; idxs, aggregator))); warn = false)
end

function StatsBase.mean_and_var(
        fp::FinitePhasePropagator{T, P, K, <:JointPhasePropagator{T, P, K}};
        idxs::Union{Int, AbstractVector{Int}} = _phase_vars_out(fp.propagator),
        aggregator::AbstractAggregator = Mixture()
) where {T, P, K}
    return mean(fp; idxs, aggregator), var(fp; idxs, aggregator)
end

function StatsBase.mean_and_std(
        fp::FinitePhasePropagator{T, P, K, <:JointPhasePropagator{T, P, K}};
        idxs::Union{Int, AbstractVector{Int}} = _phase_vars_out(fp.propagator),
        aggregator::AbstractAggregator = Mixture()
) where {T, P, K}
    μ, σ² = mean_and_var(fp; idxs, aggregator)
    return μ, StateSpaceSet(sqrt.(Matrix(σ²)); warn = false)
end

## TransformedDataPropagator / FiniteDataPropagator — u-space predictions inverted to
## raw y units ##
#
# Same rationale as decoding/predict.jl's transformed `FiniteDecoder` section. `rand` inverts
# a single exact sample — a deterministic map: exact, O(1), and the only method the
# forecast/rollout machinery actually calls (see src/dynamics/{dynsys,step}.jl). A warped
# Gaussian's mean/variance has no simple closed form. So, consistent with how this package
# already reports ensemble uncertainty (`EnsembleDelaySolution`'s `mean`/`var`/`std`, which
# are purely empirical), `mean`/`var`/`std` are Monte Carlo over that same exact `rand`
# path, rather than a bespoke moment formula.
#
# `TransformedDataPropagator` is generic over its inner propagator (delta/value/joint,
# extended or not). So rebuilding a `FiniteDataPropagator` around the *inner*
# (untransformed) propagator, and delegating to it, reuses whichever of the three existing
# dispatch groups above (`_DataProp` / `JointDataPropagator` / `JointExtendedDataPropagator`)
# actually applies, with zero duplication. This includes their `y`-required-vs-optional
# `rand` conventions for `DeltaMode`/`JointMode`, which are inherited for free.

const _TransformedFDP{T, P, D, K} = FiniteDataPropagator{
    T, P, D, K, <:TransformedDataPropagator{T, P, D, K}}

_inner_fp(fp::_TransformedFDP) = FiniteDataPropagator(fp.propagator.propagator, fp.Z)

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
    vars_selected, _ = _select_vars(fp.propagator.vars_propagated, idxs)
    return _inverse!(collect(vec(_to_colmajor(ζ))), fp.propagator.transform, vars_selected; warn)
end

"""
    rand([rng,] fp::FiniteDataPropagator{...,<:TransformedDataPropagator}, y=nothing;
         idxs=fp.propagator.vars_propagated, aggregator=Mixture()) -> StateSpaceSet

Sample from the posterior predictive distribution, in native `y` units. `y` (the current
data history) is required for `DeltaMode`/`JointMode` propagators, exactly as for the
untransformed propagator this wraps.
"""
function Base.rand(
        rng::Random.AbstractRNG, fp::_TransformedFDP,
        y::Union{Nothing, _Input} = nothing;
        idxs::Union{Int, AbstractVector{Int}} = fp.propagator.vars_propagated,
        aggregator::AbstractAggregator = Mixture()
)
    out = _prop_rand_vec(rng, fp, _forward_y(fp, y), idxs, aggregator)
    return StateSpaceSet(reshape(out, 1, length(out)); warn = false)
end
function Base.rand(fp::_TransformedFDP, y::Union{Nothing, _Input} = nothing; kwargs...)
    rand(Random.default_rng(), fp, y; kwargs...)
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
    mean_and_var(fp::FiniteDataPropagator{...,<:TransformedDataPropagator}, y=nothing;
                 idxs=fp.propagator.vars_propagated, aggregator=Mixture(), n_samples=1_000,
                 rng=Random.default_rng())

Monte Carlo mean/variance in native `y` units (see the module notes above for why this
is Monte Carlo rather than closed-form). Increase `n_samples` for a tighter estimate.
Pass `rng` for a reproducible draw.
"""
function StatsBase.mean_and_var(
        fp::_TransformedFDP, y::Union{Nothing, _Input} = nothing;
        idxs::Union{Int, AbstractVector{Int}} = fp.propagator.vars_propagated,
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
    mean(fp::FiniteDataPropagator{...,<:TransformedDataPropagator}, y=nothing; kwargs...)

Monte Carlo mean in native `y` units. Each call draws a fresh `n_samples`-size batch (see
[`mean_and_var`](@ref)). If you also need the variance/std, call
[`mean_and_var`](@ref)/[`mean_and_std`](@ref) instead of `mean` and `var`/`std`
separately — calling both here pays for two independent Monte Carlo batches.
"""
function Statistics.mean(fp::_TransformedFDP, y::Union{Nothing, _Input} = nothing; kwargs...)
    mean_and_var(fp, y; kwargs...)[1]
end
"""
    var(fp::FiniteDataPropagator{...,<:TransformedDataPropagator}, y=nothing; kwargs...)

Monte Carlo variance in native `y` units. See [`mean`](@ref): prefer
[`mean_and_var`](@ref) if you also need the mean.
"""
function Statistics.var(fp::_TransformedFDP, y::Union{Nothing, _Input} = nothing; kwargs...)
    mean_and_var(fp, y; kwargs...)[2]
end
"""
    std(fp::FiniteDataPropagator{...,<:TransformedDataPropagator}, y=nothing; kwargs...)

Monte Carlo standard deviation in native `y` units. See [`mean`](@ref): prefer
[`mean_and_std`](@ref) if you also need the mean.
"""
function Statistics.std(fp::_TransformedFDP, y::Union{Nothing, _Input} = nothing; kwargs...)
    mean_and_std(fp, y; kwargs...)[2]
end
