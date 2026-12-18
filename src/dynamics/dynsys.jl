## DelayDynamicalSystem ##
# A stateful set of independent realizations of one `Dynamics` (like DynamicalSystemsBase's
# `ParallelDynamicalSystem`): one rolling-buffer `ComponentArray` and one rng per trajectory.

## IC resampling specs ##

# Determines how per-trajectory ICs are (re)built in _build_u_vec / reinit!.

struct NoICSpec end   # deterministic IC — all u0 copies are identical

struct DataICSpec{F, M <: AbstractMatrix{F}, Z <: AbstractMatrix{F}}
    Y0_hist::M          # last n_hist cols of Y0 needed to re-run the encoder
    z0_raw::Z           # P × dt_max matrix (NaN = use fresh per-trajectory encode)
end

struct PhaseICSpec{F}
    y0::Vector{F}   # y0 in transformed units `u` (NaN = resample from decoder per trajectory)
end

"""
    DelayDynamicalSystem

Mutable system carrying one or more independent stochastic realizations of a
[`Dynamics`](@ref). Built directly via [`DynamicalSystem`](@ref), or promoted from a
`SciMLBase.DiscreteProblem` via the same function.

# Fields
- `f`        — the immutable model spec (named `f` following SciML convention)
- `u0`       — canonical IC state (ComponentArray; reference used by `initial_state`)
- `u::Vector`    — current rolling buffers, one per active sample
- `u_next::Vector` — scratch buffers for `step!`'s next tick, same shape as `u`, one
                   per active sample. `step!` reuses these buffers: it swaps `u` and
                   `u_next` by reference each tick. This avoids an `O(trajectories)`
                   heap allocation on every discrete step.
- `p::Vector`    — per-sample step parameters (caches, aggregator, yt overlay)
- `rng`          — RNG used for stochastic draws
- `t::Int`       — step counter (resets to 0 on `reinit!`)
- `_ic`          — IC resampling spec (`NoICSpec`, `DataICSpec`, or `PhaseICSpec`).
                   When NaN dims are present, each trajectory gets an independent IC
                   draw.
- `ensemble`  — `EnsembleSerial()` (default) or `EnsembleThreads()`: whether `step!`
                   spreads its batched GP predictions over Julia threads. Results do not
                   depend on it, nor on the number of threads.
- `sampler`   — the QuasiMonteCarlo.jl sampler that `trajectory` draws from by default:
                   a randomized quasi-Monte Carlo set, or `RandomSample()` (i.i.d.); see
                   [`DynamicalSystem`](@ref).
"""
mutable struct DelayDynamicalSystem{D <: Dynamics, U, P, I}
    f::D
    u0::U
    u::Vector{U}
    u_next::Vector{U}
    p::Vector{P}
    rng::Random.AbstractRNG
    t::Int
    _ic::I
    ensemble::SciMLBase.EnsembleAlgorithm
    sampler::SamplingAlgorithm
end

# Only shared-memory ensemble algorithms make sense for one in-process system
function _check_ensemble(alg::SciMLBase.EnsembleAlgorithm)
    alg isa Union{EnsembleSerial, EnsembleThreads} || throw(ArgumentError(
        "ensemble must be EnsembleSerial() or EnsembleThreads(), got $alg"))
    return alg
end

# Number of currently-active samples
Base.length(sys::DelayDynamicalSystem) = length(sys.u)

## z0 normalization ##

_z0_to_colmajor(z0::AbstractVector) = reshape(z0, :, 1)
_z0_to_colmajor(z0::AbstractMatrix) = z0
_z0_to_colmajor(z0::StateSpaceSet) = _to_colmajor(z0)

"""
    _normalize_z0(dyn::Dynamics, z0) -> Matrix

Normalize a `z0` override input to a `P × dt_max` matrix.

`z0 === nothing` means "no override". The function returns an all-`NaN` matrix in
this case, so every entry defers to the encoder.

Otherwise, `z0` must be a `StateSpaceSet`, matrix, or vector. It must have exactly
`P` rows and **at least `dt_max` columns** (the function uses the last `dt_max`
columns). A single point is only accepted when `dt_max == 1`. It no longer
broadcasts across multiple lags: repeating one point across a real multi-lag history
would silently fabricate a stationary IC that the caller may not want.
"""
function _normalize_z0(dyn::Dynamics{F}, z0) where {F}
    P = outdim(dyn.embedding.encoder)
    dt_max = maximum(_dt(dyn.propagator))
    z0 === nothing && return fill(F(NaN), P, dt_max)
    Z = Matrix{F}(_z0_to_colmajor(z0))
    size(Z, 1) == P || throw(
        DimensionMismatch(
        "z0 has $(size(Z, 1)) rows, expected phase dim P=$P"
    )
    )
    n = size(Z, 2)
    n ≥ dt_max || throw(
        DimensionMismatch(
        "z0 has $n time points, need ≥ dt_max=$dt_max — pass a full window (or `nothing` to " *
        "defer entirely to the encoder); a single point no longer broadcasts across lags"
    )
    )
    return Matrix{F}(view(Z, :, (n - dt_max + 1):n))
end

## Constructor (direct) ##

"""
    _z0_is_primary(dyn::Dynamics, filter_phase::Bool) -> Bool

`true` iff `z0` (not `y0`) is the primary/required IC source for this `dyn`/`filter_phase`
combination. `filter_phase` only ever means something for phase-space `Dynamics`.
"""
_z0_is_primary(dyn::Dynamics, filter_phase::Bool) = dyn isa _PhaseDynamics && !filter_phase

"""
    _dynamics_initial_state(dyn::Dynamics, y0, z0, filter_phase, rng) -> (u0, ic)

Shared IC-building logic for [`DynamicalSystem`](@ref) and [`DiscreteProblem`](@ref).
It covers every `Dynamics` type. Exactly one of `y0`/`z0` is required.
[`_z0_is_primary`](@ref) decides which one:
- `z0` primary (phase-space `Dynamics` with `filter_phase=false`): `z0` (a phase-space window
  or vector) is required. `y0` is an optional override of the reported `y`: the decoded
  rows and any [`Seasonal`](@ref) clock rows, or every ambient row. `NaN` entries in
  `y0` are resampled from the decoder, independently per trajectory. If `y0` is not
  given at all, the function decodes `z0`'s last column instead. A clock row must be
  given: the rollout advances it from there.
- `y0` primary (everything else): `y0` (a real ambient-data window) is required. The
  propagator conditions on real ambient data. For phase-space `Dynamics` with
  `filter_phase=true`, it also re-encodes the data every step. `z0` is an optional
  `NaN`-sentinel override of the encoder-derived phase — see [`_normalize_z0`](@ref).

`rng` seeds this canonical `u0`'s own decoder resampling (`NaN` entries in `y0`, `z0`
primary branch only). It is drawn from once, directly — this is a single shared
snapshot (`initial_state(sys)`), not a per-trajectory draw; per-trajectory IC draws
happen later, in `_build_u_vec`, from `rng`-derived children.
"""
function _dynamics_initial_state(
        dyn::Dynamics, y0, z0, filter_phase::Bool, rng::Random.AbstractRNG)
    F = eltype(dyn)
    if _z0_is_primary(dyn, filter_phase)
        z0 === nothing && throw(ArgumentError(
            "z0 (a phase-space window or vector) is required when filter_phase=false — " *
            "unfiltered phase sampling recurses purely in phase space; y0 is optional and " *
            "only used for the reported y."
        ))
        Z0 = Matrix{F}(_to_colmajor(z0))
        idxs = _idxs_reported(dyn)
        # `y0` holds the reported rows `idxs` (or every ambient row); map them to `u`
        y0_raw = y0 === nothing ? fill(F(NaN), length(idxs)) : _normalize_phase_y0(y0, F)
        Di = indim(dyn.embedding.encoder)
        length(y0_raw) in (Di, length(idxs)) || throw(DimensionMismatch(
            "y0 has $(length(y0_raw)) entries, expected the reported rows $idxs or all " *
            "$Di ambient rows"))
        length(y0_raw) == Di && Di != length(idxs) && (y0_raw = y0_raw[idxs])
        clocks = filter(i -> isnan(y0_raw[searchsortedfirst(idxs, i)]),
            _idxs_seasonal(dyn.embedding.encoder))
        isempty(clocks) || throw(ArgumentError(
            "filter_phase=false: y0 must give the Seasonal clock row(s) $clocks, where the " *
            "rollout starts the clock"))
        _clock_window!(Z0, dyn.embedding.encoder, y0_raw, idxs)
        _check_bound(y0_raw, _transform(dyn), idxs, "y0")
        y0_u = _forward_rows(_transform(dyn), y0_raw, idxs)
        y0_init = _resolve_phase_y0(dyn, Z0, y0_u, rng)
        u0 = build_initial_state(dyn, Z0, y0_init)

        ic = any(isnan, y0_u) ? PhaseICSpec(y0_u) : NoICSpec()
        return u0, ic
    else
        y0 === nothing && throw(ArgumentError(
            "y0 (a real ambient-data window) is required" *
            (dyn isa _PhaseDynamics ? " when filter_phase=true" : "") *
            " — the propagator conditions on real ambient data, so it needs a real history " *
            "to start from."
        ))
        Y0 = Matrix{F}(_to_colmajor(y0))
        clocks = filter(i -> isnan(Y0[i, end]), _idxs_seasonal(dyn.embedding.encoder))
        isempty(clocks) || throw(ArgumentError(
            "the Seasonal clock row(s) $clocks are missing in y0's last column; the " *
            "rollout starts the clock there"))
        _check_bound(Y0, _transform(dyn), axes(Y0, 1), "y0")
        Y0 = _forward(_transform(dyn), Y0)   # raw y → u
        u0 = build_initial_state(dyn, Y0)
        z0_mat = _normalize_z0(dyn, z0)
        _apply_z0!(dyn, u0, z0_mat)

        # NaN surviving in Z_buf here is a genuine data gap, not the z0 "not overridden"
        # sentinel (already resolved above). https://github.com/mjyshin/DelayDynamics.jl/issues/11
        any(isnan, u0.Z_buf) &&
            @warn "The initial phase history has a NaN lag — part of " *
                  "y0's required window could not be fully encoded (a data gap). The " *
                  "propagator still combines whichever lags are complete; the rollout " *
                  "throws once an output has no usable lag left. See `DynamicalSystem`'s docstring."

        ic = if any(isnan, z0_mat)
            enc = dyn.embedding.encoder
            n_hist = delay_window(enc.d, enc.τ) - 1 + maximum(_dt(dyn.propagator))
            Y0_hist = Matrix{F}(view(Y0, :, (size(Y0, 2) - n_hist + 1):size(Y0, 2)))
            DataICSpec(Y0_hist, z0_mat)
        else
            NoICSpec()
        end
        return u0, ic
    end
end

"""
    DynamicalSystem(dyn::Dynamics, y0=nothing; z0=nothing, filter_phase=true,
                    trajectories=1, aggregator=Mixture(), yt=nothing, rng=Random.default_rng(),
                    ensemble=EnsembleSerial(),
                    sampler=SobolSample(R = OwenScramble(base = 2, pad = 32)))

Build a stateful [`DelayDynamicalSystem`](@ref) from an immutable model spec
plus IC data. Exactly one of `y0`/`z0` is required — which one depends on
the model and `filter_phase`; see [`_dynamics_initial_state`](@ref) for the
full contract.

# Keyword Arguments

  - `trajectories`: the number of trajectories.
  - `aggregator`: how the propagator combines its candidate forecasts (`Mixture()`).
  - `rng`: the seed of every draw: ICs, steps and the randomization of `sampler`. Pass
    the same seeded `rng` to replay a rollout.
  - `ensemble`: `EnsembleThreads()` spreads each step's batched GP predictions over Julia
    threads; results do not depend on it. Start Julia with threads (`julia -t N`), and
    consider `BLAS.set_num_threads(1)` so BLAS threads do not compete with them.
  - `sampler`: how `trajectory` draws its random numbers, a QuasiMonteCarlo.jl sampler.
    The default, Owen-scrambled Sobol points (randomized quasi-Monte Carlo), gives
    trajectory `k` the coordinates of point `k` in draw order, so fewer trajectories reach
    a given accuracy than with i.i.d. draws; a power-of-2 number of trajectories gives the
    best accuracy. The point set has at most 2^18 entries, points × coordinates (about
    250 MB, 0.25 s), or one coordinate when there are more points, and at most 21201
    coordinates for Sobol, so a large ensemble takes it for its first draws only.
    `RandomSample()` draws i.i.d. from `rng`. A randomization left at its default rng is
    seeded from `rng`. Raw-bit draws, and draws past the point, come from
    the trajectory's own rng. `step!` without `trajectory` draws i.i.d. See also
    `save_predictive` in [`trajectory`](@ref).
  - `yt`, `z0`, `filter_phase`: see below.

Both are fixed at construction time here. `filter_phase` determines the
per-trajectory state shape; `aggregator` does not, so it can differ between
two systems built from one `Dynamics`.

`yt` (`dims × steps`, column `t` = step `t`) gives known future ambient data. Its non-`NaN`
entries replace the sampled values at that step, and `NaN` marks an unobserved value. A row
that the propagator (or decoder, for phase-space `Dynamics`) does not sample takes its value from
`yt` only, so `yt` must give a finite value for that row at every step taken; else the
constructor, `trajectory`, or `step!` throws. `filter_phase = false` takes no `yt`.

Non-`NaN` entries in `z0` override the encoder output. `NaN` entries (the default) use
a fresh encoder call per trajectory, so each trajectory gets an independent IC draw.
This matters when the encoder is stochastic — for example, a [`UMAPReducer`](@ref)'s
own `predict` runs a short stochastic optimization.

!!! warning
    A gap in `y0` (from `missing`/`NaN` in the underlying data) that leaves the initial
    phase history with a NaN lag emits one `@warn`, not an error — the propagator still
    combines whichever lags are complete. But `trajectory`/`step!` throws
    `ArgumentError` the first time *any* output has no usable lag left for a step (its
    history missing, with no `yt` override to rescue it), naming that output — checked
    per output rather than only when every output is simultaneously stuck, since a
    non-default `aggregator` can leave one output's rolling buffer permanently NaN while
    others recover. A `NaN` written into the buffer does not clear on its own, so this is
    reported as soon as it happens rather than silently propagated.
"""
function DynamicalSystemsBase.DynamicalSystem(
        dyn::Dynamics,
        y0 = nothing;
        z0 = nothing,
        filter_phase::Bool = true,
        trajectories::Int = 1,
        aggregator::AbstractAggregator = Mixture(),
        yt = nothing,
        rng::Random.AbstractRNG = Random.default_rng(),
        ensemble::SciMLBase.EnsembleAlgorithm = EnsembleSerial(),
        sampler::SamplingAlgorithm = _default_sampler()
)
    yt_prepared = _prepare_yt(dyn, yt, filter_phase)
    u0, ic = _dynamics_initial_state(dyn, y0, z0, filter_phase, rng)
    return _build_system(dyn, u0, ic, trajectories, aggregator, yt_prepared, rng,
        filter_phase, ensemble, sampler)
end

# A flat `y0` is one observed data point, so it accepts `Missing` (coalesced to `NaN`)
function DynamicalSystemsBase.DynamicalSystem(
        dyn::Dynamics, y0::AbstractVector{<:Union{Missing, Real}}; kwargs...
)
    DynamicalSystemsBase.DynamicalSystem(dyn, reshape(_coalesce_nan(y0), :, 1); kwargs...)
end

# `y0` of an unfiltered phase-space rollout as one vector (the last point of a multi-point
# input); a `NaN` entry is resampled from the decoder (`_resolve_phase_y0`)
function _normalize_phase_y0(y0, ::Type{F}) where {F}
    y0 isa Real && return F[y0]
    y0 isa AbstractVector{<:Union{Missing, Real}} && return Vector{F}(_coalesce_nan(y0))
    return vec(Matrix{F}(_to_colmajor(y0))[:, end])
end

function _build_system(dyn, u0, ic, trajectories, agg, yt, rng, filter_phase::Bool = true,
        ensemble::SciMLBase.EnsembleAlgorithm = EnsembleSerial(),
        sampler::SamplingAlgorithm = _default_sampler())
    trajectories ≥ 1 || throw(ArgumentError("trajectories must be ≥ 1, got $trajectories"))
    # Separate seed families for IC resampling and step draws (see `_spawn_rng`)
    ic_root_seed = rand(rng, UInt64)
    step_root_seed = rand(rng, UInt64)
    u_vec = _build_u_vec(ic, u0, dyn, trajectories, ic_root_seed)
    u_next_vec = [copy(u) for u in u_vec]
    p_vec = [make_step_params(dyn; aggregator = agg, Yt = yt, filter_phase = filter_phase,
                 root_seed = step_root_seed, index = k)
             for k in 1:trajectories]
    return DelayDynamicalSystem(dyn, u0, u_vec, u_next_vec, p_vec, rng, 0, ic,
        _check_ensemble(ensemble), _check_sampler(sampler))
end

# Per-trajectory ICs; only the `PhaseICSpec` method draws from `ic_root_seed`

_build_u_vec(::NoICSpec, u0, ::Any, n, ::UInt64) = [copy(u0) for _ in 1:n]

function _build_u_vec(ic::DataICSpec, ::Any, dyn::Dynamics, n, ::UInt64)
    return [begin
                u_k = build_initial_state(dyn, ic.Y0_hist)  # independent encoder call per trajectory
                _apply_z0!(dyn, u_k, ic.z0_raw)              # pin any non-NaN dims
                u_k
            end
            for _ in 1:n]
end

function _build_u_vec(ic::PhaseICSpec, u0, dyn::_PhaseDynamics, n, ic_root_seed::UInt64)
    return [begin
                u_k = copy(u0)
                # independent decoder sample, trajectory k's own rng (see `_spawn_rng`)
                y0_k = _resolve_phase_y0(dyn, u0.Z_buf, ic.y0, _spawn_rng(ic_root_seed, k))
                u_k.y_last .= y0_k
                _extend_last!(u_k, dyn, _input(dyn.propagator))
                u_k
            end
            for k in 1:n]
end

# Overwrite the clock coordinates of the phase window `Z0` from y0's clock, stepped back by
# its increment per column, so the rollout's clock and its phase start together
function _clock_window!(Z0::AbstractMatrix, enc::Encoder, y0, idxs)
    incs = _clock_increments(enc)
    isempty(incs) && return Z0
    n = size(Z0, 2)
    clock = fill(eltype(Z0)(NaN), indim(enc))
    for j in 1:n
        for (i, inc) in incs
            clock[i] = y0[searchsortedfirst(idxs, i)] - (n - j) * inc
        end
        _clock_phase!(view(Z0, :, j), enc, clock)
    end
    return Z0
end

# Phase y0 resolver

function _resolve_phase_y0(dyn::_PhaseDynamics, Z, y0, rng::Random.AbstractRNG)
    F = eltype(dyn)
    if any(isnan, y0)
        resample = findall(isnan, y0)
        P = outdim(dyn.embedding.encoder)
        z_last = Vector{F}(view(Z, (size(Z, 1) - P + 1):size(Z, 1), size(Z, 2)))
        fd = _untransformed(dyn.decoder)(z_last)   # a sample in u, as `y_last` holds
        y_sample = _rand_point(rng, fd; idxs = _idxs_reported(dyn)[resample])
        y0_resolved = Vector{F}(y0)
        y0_resolved[resample] .= y_sample
        return y0_resolved
    else
        return Vector{F}(y0)
    end
end

# Override the phase rows of u0.Z_buf (its last P rows) with z0 (P × dt_max), skipping
# NaN entries
function _apply_z0!(dyn::Dynamics{F}, u0, z0::AbstractMatrix{F}) where {F}
    P = outdim(dyn.embedding.encoder)
    size(z0, 1) == P || throw(
        DimensionMismatch(
        "z0 has $(size(z0, 1)) rows, expected phase dim P=$P"
    )
    )
    n_z0 = size(z0, 2)
    size(u0.Z_buf, 2) == n_z0 || throw(
        DimensionMismatch(
        "z0 has $n_z0 columns but Z_buf has $(size(u0.Z_buf, 2)) columns"
    )
    )
    z_rows = @view u0.Z_buf[(end - P + 1):end, :]
    for j in 1:n_z0, i in 1:P

        isnan(z0[i, j]) && continue
        z_rows[i, j] = z0[i, j]
    end
    return
end

## Stepping ##

"""
    step!(sys::DelayDynamicalSystem) -> sys

Advance every currently-active sample by one discrete tick.
"""
_apply_step!(du, u, p, t, ::_DataDynamics) = data_step!(du, u, p, t)
_apply_step!(du, u, p, t, ::_PhaseDynamics) = phase_step!(du, u, p, t)

# Batched over trajectories: a recording pass (on rng copies) collects every `(gp, z)`,
# `_fill_point_table!` predicts them in one call per GP, and the real pass draws from the
# table. Phase space records twice, since the decoder input is the propagator's draw.
# Bitwise equal to unbatched stepping; see test/propagation/test_point_cache.jl.
function step!(sys::DelayDynamicalSystem)
    late = _step_batched!(sys)
    late == 0 || @debug "$late GP predictions were not batched in this step" late
    return sys
end

# One batched step; returns the number of predictions the real pass had to compute itself
# (0 unless the record/replay invariant above is broken)
function _step_batched!(sys::DelayDynamicalSystem)
    t_next = sys.t + 1
    threaded = sys.ensemble isa EnsembleThreads && Threads.nthreads() > 1
    late = _with_point_cache() do
        table = _point_table()
        table.recording = true
        while true
            table.skipped = false
            _foreach_trajectory(sys, table, threaded) do k
                p_rec = _with_rng(sys.p[k], copy(sys.p[k].rng))
                _apply_step!(sys.u_next[k], sys.u[k], p_rec, t_next, sys.f)
            end
            isempty(table.pending) && break
            _fill_point_table!(table; threaded)
            table.skipped || break
        end
        table.recording = false
        _foreach_trajectory(sys, table, threaded) do k
            _apply_step!(sys.u_next[k], sys.u[k], sys.p[k], t_next, sys.f)
        end
    end
    sys.u, sys.u_next = sys.u_next, sys.u
    sys.t = t_next
    return late
end

# Run `f(k)` for every trajectory under `table` (threaded: per-task tables sharing
# `table.dists` read-only); returns the late misses. Results do not depend on thread count.
function _foreach_trajectory(f, sys::DelayDynamicalSystem, table::_PointTable, threaded::Bool)
    if !threaded
        for k in eachindex(sys.u)
            table.missed = false
            f(k)
        end
        return table.late_misses
    end
    chunks = collect(Iterators.partition(eachindex(sys.u),
        cld(length(sys.u), Threads.nthreads())))
    tabs = [_PointTable(table.dists; recording = table.recording, frozen = true)
            for _ in chunks]
    errs = Vector{Any}(nothing, length(sys.u))
    @sync for (c, ks) in enumerate(chunks)
        Threads.@spawn task_local_storage(_POINT_CACHE_KEY, tabs[c]) do
            for k in ks
                tabs[c].missed = false
                try
                    f(k)
                catch e
                    errs[k] = (e, catch_backtrace())
                end
            end
        end
    end
    for tab in tabs
        for (gp, zs) in tab.pending
            append!(get!(() -> Vector{Vector{Float64}}(), table.pending, gp), zs)
        end
        table.skipped |= tab.skipped
    end
    _rethrow_first(errs)
    return sum(tab.late_misses for tab in tabs)
end

function _with_rng(p::DelayStepParams, rng)
    DelayStepParams(
        p.dynamics, p.aggregator, p.Yt, p.filter_phase, p.cache, p.root_seed, rng, p.clock,
        p.ic)
end

"""
    step!(sys::DelayDynamicalSystem, n::Integer) -> sys
"""
function step!(sys::DelayDynamicalSystem, n::Integer)
    n ≥ 0 || throw(ArgumentError("n must be non-negative, got $n"))
    for _ in 1:n
        step!(sys)
    end
    return sys
end

## reinit! / get_state ##

"""
    reinit!(sys::DelayDynamicalSystem; trajectories=length(sys), rng=sys.rng) -> sys

Reset all active trajectories to the IC. Optionally change `trajectories` and
reseed the RNG.

Every call re-derives fresh per-trajectory RNGs from `rng` (both for IC resampling and
for step draws) — even when `rng` is left at its default `sys.rng`, so calling
`reinit!`/`trajectory` again on the same `sys` gives a new realization, not a replay.
Pass an explicit `rng` (e.g. the same `MersenneTwister(seed)` used before) to replay
deterministically instead.
"""
function reinit!(
        sys::DelayDynamicalSystem;
        trajectories::Int = length(sys),
        rng::Random.AbstractRNG = sys.rng
)
    trajectories ≥ 1 || throw(ArgumentError("trajectories must be ≥ 1, got $trajectories"))
    ic_root_seed = rand(rng, UInt64)
    step_root_seed = rand(rng, UInt64)
    sys.u = _build_u_vec(sys._ic, sys.u0, sys.f, trajectories, ic_root_seed)
    sys.u_next = [copy(u) for u in sys.u]
    sys.p = [make_step_params_like(sys.p[1], k; root_seed = step_root_seed)
             for k in 1:trajectories]
    sys.rng = rng
    sys.t = 0
    return sys
end

## DynamicalSystem common-interface API ##

"""
    current_state(sys::DelayDynamicalSystem) -> NamedTuple

Returns a `NamedTuple` `(y, z)` whose entries are `Vector{Vector{T}}`
laid out across trajectories. Indexing matches the [`EnsembleDelaySolution`](@ref)
convention:

    state = current_state(sys)
    state.z[k]    # trajectory k's current phase point (Vector{T})
    state.y[k]    # trajectory k's current data point  (Vector{T})

If you don't call `step!(sys)` after `trajectory(sys, h; trajectories=N)`, then
`current_state(sys).z[k]` matches the last saved phase of trajectory `k` in the
returned `EnsembleDelaySolution` object.

Construction is O(trajectories): one collect per trajectory. It does not iterate
quadratically over the full state ensemble.
"""
function current_state(sys::DelayDynamicalSystem)
    n = length(sys)
    y_vec = Vector{Vector{eltype_of(sys.f)}}(undef, n)
    z_vec = Vector{Vector{eltype_of(sys.f)}}(undef, n)
    @inbounds for k in 1:n
        snap = _state_snapshot(sys.f, sys.u[k])
        y_vec[k] = snap.y
        z_vec[k] = snap.z
    end
    return (y = y_vec, z = z_vec)
end

"""
    current_state(sys::DelayDynamicalSystem, k::Int) -> NamedTuple

Per-trajectory snapshot for trajectory `k`. Returns `(y::Vector{T},
z::Vector{T})`.
"""
function current_state(sys::DelayDynamicalSystem, k::Int)
    1 ≤ k ≤ length(sys) || throw(BoundsError(sys, k))
    return _state_snapshot(sys.f, sys.u[k])
end

"""
    current_time(sys::DelayDynamicalSystem) -> Int

Step counter. Resets to `0` on `reinit!`.
"""
current_time(sys::DelayDynamicalSystem) = sys.t

"""
    initial_state(sys::DelayDynamicalSystem)

The IC `u0` (a `ComponentArray`). Common across all trajectories. It is the internal state,
so its data rows are in transformed units `u` (see `Embedding`'s `transform`); use
[`current_state`](@ref) for raw units.
"""
initial_state(sys::DelayDynamicalSystem) = sys.u0

"""
    initial_time(sys::DelayDynamicalSystem) -> Int = 0
"""
initial_time(::DelayDynamicalSystem) = 0

"""
    isdiscretetime(::DelayDynamicalSystem) -> true
"""
isdiscretetime(::DelayDynamicalSystem) = true

# Internal: float eltype of the system
eltype_of(dyn::Dynamics) = eltype(dyn)

function _state_snapshot(dyn::_DataDynamics, u)
    Di, P = indim(dyn.embedding.encoder), outdim(dyn.embedding.encoder)
    return (
        y = _inverse!(collect(u.Y_buf[:, end]), _transform(dyn), 1:Di),
        z = collect(u.Z_buf[(end - P + 1):end, end])
    )
end
# `u` holds `Y_buf` (filtered) or `y_last` (unfiltered), fixed by `filter_phase`
function _state_snapshot(dyn::_PhaseDynamics, u)
    P = outdim(dyn.embedding.encoder)
    if hasproperty(u, :Y_buf)
        y = _inverse!(collect(u.Y_buf[:, end]), _transform(dyn), 1:size(u.Y_buf, 1))
        return (y = y, z = collect(u.Z_buf[(end - P + 1):end, end]))
    else
        y = _inverse!(collect(u.y_last), _transform(dyn), _idxs_reported(dyn))
        return (y = y, z = collect(u.Z_buf[(end - P + 1):end, end]))
    end
end

## trajectory() ##

"""
    trajectory(sys::DelayDynamicalSystem, horizon::Integer; trajectories=length(sys),
               saveat=0:horizon, ensemble=sys.ensemble, sampler=sys.sampler,
               save_predictive=false)
        -> EnsembleDelaySolution

Roll out `horizon` discrete steps starting from the IC. If `trajectories` differs
from `length(sys)`, the function first reinitializes the system to that many
independent realizations.

The returned [`EnsembleDelaySolution`](@ref) includes time index `0` (the IC) by
default. So it has `horizon + 1` time points per trajectory.

This call **mutates** `sys`. After it returns, the system holds the state at time
`horizon` for every trajectory — `step!` always runs the full `horizon` ticks regardless
of `saveat`. So `current_state(sys).z[k]` matches `sol.u[k].z[end]` only when `saveat`'s
last element is `horizon` (true for the default `saveat=0:horizon`).

# Keyword Arguments

  - `trajectories`, `saveat`: the number of trajectories and the saved steps.
  - `ensemble`: `EnsembleSerial()` or `EnsembleThreads()`; it replaces `sys.ensemble` (see
    [`DelayDynamicalSystem`](@ref)). Results do not depend on it.
  - `sampler`: how this call draws its random numbers (see [`DynamicalSystem`](@ref)). A
    quasi-Monte Carlo sampler draws a fresh randomized point set each call, after a pilot
    rollout of up to 8 trajectories that counts the draws per trajectory.
  - `save_predictive`: `true` saves each trajectory's one-step predictive at each saved
    time after `0`, so that `quantile`, `median`, `wis` and `plot` take the bands of `y`
    from the mixture of these predictives (conditional Monte Carlo) instead of from the
    drawn values. See below.

`save_predictive = true` saves the Normals that each trajectory draws its forecast rows of
`y` from: the `Mixture` candidates, one aggregate Normal, or the decoder's Normal in phase
space. The mixture of these over trajectories needs fewer trajectories than the values for
a given accuracy, and is exact at the first step when all trajectories start from one state
(no `NaN` in `y0` and a deterministic encoder). It combines with a quasi-Monte Carlo
`sampler`. `mean`, `var` and the `z` rows still use the values. A row that `yt` sets at a
step keeps its value there. Costs: each step predicts every `Mixture` candidate, not only
the one drawn; the memory is components × rows × saved times × trajectories, twice; and
each quantile of a time and row costs time in proportion to trajectories × components.
"""
function trajectory(
        sys::DelayDynamicalSystem,
        horizon::Integer;
        trajectories::Int = length(sys),
        saveat = 0:horizon,
        ensemble::SciMLBase.EnsembleAlgorithm = sys.ensemble,
        sampler::SamplingAlgorithm = sys.sampler,
        save_predictive::Bool = false
)
    horizon ≥ 0 || throw(ArgumentError("horizon must be non-negative, got $horizon"))
    sys.ensemble = _check_ensemble(ensemble)
    _check_yt_horizon(first(sys.p), horizon)
    _check_saveat(saveat, horizon)
    reinit!(sys; trajectories = trajectories)
    _apply_sampler!(sys, _check_sampler(sampler), horizon)
    save_predictive && _enable_predictive!(sys)
    return _rollout!(sys, horizon, saveat)
end

## sampler ##

# `sampler` values: a randomized QuasiMonteCarlo.jl sampler, or `RandomSample()` (i.i.d.
# draws from the system's rng)
_default_sampler() = SobolSample(R = OwenScramble(base = 2, pad = 32))
function _check_sampler(sampler::SamplingAlgorithm)
    _randomized(sampler) || throw(ArgumentError("sampler must be randomized, e.g. " *
                        "`SobolSample(R = OwenScramble(base = 2, pad = 32))`"))
    return sampler
end
function _check_sampler(sampler::RandomSample)
    sampler.rng isa Random.TaskLocalRNG || throw(ArgumentError(
        "RandomSample() draws from the system's `rng`; seed that `rng` instead"))
    return sampler
end

_randomized(::QuasiMonteCarlo.RandomSamplingAlgorithm) = true
function _randomized(s::QuasiMonteCarlo.DeterministicSamplingAlgorithm)
    hasproperty(s, :R) && !(s.R isa NoRand)
end

_apply_sampler!(sys::DelayDynamicalSystem, ::RandomSample, horizon::Integer) = sys

# Trajectory `k` draws from column `k` of a fresh randomized point set
function _apply_sampler!(
        sys::DelayDynamicalSystem, sampler::SamplingAlgorithm, horizon::Integer)
    n = length(sys)
    n == 1 && return sys    # one point of a randomized set has the law of i.i.d. draws
    m = _n_points(sampler, n)
    d = min(_sampler_dimension(sys, horizon), _max_dimension(sampler, m))
    d == 0 && return sys
    U = sample(m, d, _seeded(sampler, sys.rng))
    sys.p = [_with_rng(sys.p[k], _QMCStream(U[:, k], sys.p[k].rng)) for k in 1:n]
    return sys
end

# A power-of-2 count makes the m-point Sobol set a net (an aligned block of the sequence);
# trajectories use its first `n` columns, which stay unbiased because each point is uniform
_n_points(::SobolSample, n::Integer) = nextpow(2, n)
_n_points(::SamplingAlgorithm, n::Integer) = n

# Owen scrambling allocates up to about 1 KB per point and coordinate (pad = 32), and Sobol.jl has
# 21201 dimensions; draws past the cap come from each trajectory's own rng, so the law stays
# exact and only the later draws lose the point set
const _MAX_POINT_ENTRIES = 2^18
_max_dimension(::SamplingAlgorithm, m::Integer) = max(1, _MAX_POINT_ENTRIES ÷ m)
_max_dimension(::SobolSample, m::Integer) = min(21201, max(1, _MAX_POINT_ENTRIES ÷ m))

# A randomization left at QuasiMonteCarlo's default rng (`TaskLocalRNG`) takes a seed from
# `rng`, so `rng` alone replays a rollout. The points depend on the QuasiMonteCarlo version
# (0.5 changed `OwenScramble`), hence the compat floor 0.5
function _seeded(s::Union{SamplingAlgorithm, RandomizationMethod}, rng::Random.AbstractRNG)
    hasproperty(s, :R) && return setproperties(s; R = _seeded(s.R, rng))
    hasproperty(s, :rng) && s.rng isa Random.TaskLocalRNG &&
        return setproperties(s; rng = Random.Xoshiro(rand(rng, UInt64)))
    return s
end

# Uniforms one trajectory draws over `horizon` steps: the most that any of `n` pilot
# trajectories, copies of the first ones, draws
function _sampler_dimension(sys::DelayDynamicalSystem, horizon::Integer; n::Int = 8)
    ks = 1:min(n, length(sys))
    p = [_with_rng(sys.p[k], _QMCStream(Float64[], copy(sys.p[k].rng))) for k in ks]
    pilot = DelayDynamicalSystem(sys.f, sys.u0, [copy(sys.u[k]) for k in ks],
        [copy(sys.u_next[k]) for k in ks], p, sys.rng, sys.t, sys._ic, EnsembleSerial(),
        RandomSample())
    step!(pilot, horizon)
    return maximum(q.rng.pos for q in pilot.p)
end

function _check_saveat(saveat::AbstractVector{<:Integer}, horizon::Integer)
    isempty(saveat) && throw(ArgumentError("saveat must not be empty"))
    all(t -> 0 ≤ t ≤ horizon, saveat) ||
        throw(ArgumentError("saveat must lie in 0:$horizon, got $(extrema(saveat))"))
    (issorted(saveat) && allunique(saveat)) ||
        throw(ArgumentError("saveat must be strictly increasing (sorted, no duplicates)"))
    return nothing
end

# `saveat` is preserved as-passed (kept as `AbstractRange{Int}` when possible).
function _rollout!(
        sys::DelayDynamicalSystem,
        horizon::Integer,
        saveat::AbstractVector{<:Integer}
)
    return _rollout!(sys, sys.f, horizon, _normalize_saveat(saveat))
end

_normalize_saveat(r::AbstractRange{Int}) = r
_normalize_saveat(v::AbstractVector{<:Integer}) = collect(Int, v)

function _rollout!(
        sys::DelayDynamicalSystem,
        dynamics::_DataDynamics{F},
        horizon::Integer,
        saveat::AbstractVector{Int}
) where {F}
    Di, P = indim(dynamics.embedding.encoder), outdim(dynamics.embedding.encoder)
    n_traj = length(sys)
    n_save = length(saveat)
    saveset = Set(saveat)

    # 3D arrays: (D, n_t, n_traj) — dims × time × trajectory (D varies fastest)
    y_arr = Array{F, 3}(undef, Di, n_save, n_traj)
    z_arr = Array{F, 3}(undef, P, n_save, n_traj)

    save_idx = 0
    if 0 ∈ saveset
        save_idx += 1
        @inbounds for k in 1:n_traj
            y_arr[:, save_idx, k] .= sys.u[k].Y_buf[:, end]
            z_arr[:, save_idx, k] .= sys.u[k].Z_buf[(end - P + 1):end, end]
        end
    end

    pred = _predictive_arrays(sys, n_save)
    for t in 1:horizon
        step!(sys)
        if t ∈ saveset
            save_idx += 1
            @inbounds for k in 1:n_traj
                y_arr[:, save_idx, k] .= sys.u[k].Y_buf[:, end]
                z_arr[:, save_idx, k] .= sys.u[k].Z_buf[(end - P + 1):end, end]
            end
            _save_predictive!(pred, sys, save_idx)
        end
    end

    _inverse!(y_arr, _transform(dynamics), 1:Di)   # u → raw y, once per rollout
    return EnsembleDelaySolution(y_arr, z_arr, saveat, collect(1:Di), 0.0, true,
        _predictive(pred, sys, collect(1:Di)))
end

# `sys.u[k]` holds `Y_buf` (filtered) or `y_last` (unfiltered), fixed by `filter_phase`
function _rollout!(
        sys::DelayDynamicalSystem,
        dynamics::_PhaseDynamics{F},
        horizon::Integer,
        saveat::AbstractVector{Int}
) where {F}
    Di, P = indim(dynamics.embedding.encoder), outdim(dynamics.embedding.encoder)
    n_traj = length(sys)
    n_save = length(saveat)
    saveset = Set(saveat)
    filtered = hasproperty(sys.u[1], :Y_buf)

    idxs = filtered ? collect(1:Di) : _idxs_reported(dynamics)
    y_arr = Array{F, 3}(undef, length(idxs), n_save, n_traj)
    z_arr = Array{F, 3}(undef, P, n_save, n_traj)

    save_idx = 0
    if 0 ∈ saveset
        save_idx += 1
        @inbounds for k in 1:n_traj
            y_arr[:, save_idx, k] .= filtered ? sys.u[k].Y_buf[:, end] : sys.u[k].y_last
            z_arr[:, save_idx, k] .= sys.u[k].Z_buf[(end - P + 1):end, end]
        end
    end

    pred = _predictive_arrays(sys, n_save)
    for t in 1:horizon
        step!(sys)
        if t ∈ saveset
            save_idx += 1
            @inbounds for k in 1:n_traj
                y_arr[:, save_idx, k] .= filtered ? sys.u[k].Y_buf[:, end] : sys.u[k].y_last
                z_arr[:, save_idx, k] .= sys.u[k].Z_buf[(end - P + 1):end, end]
            end
            _save_predictive!(pred, sys, save_idx)
        end
    end

    _inverse!(y_arr, _transform(dynamics), idxs)   # u → raw y, once per rollout
    return EnsembleDelaySolution(y_arr, z_arr, saveat, idxs, 0.0, true,
        _predictive(pred, sys, idxs))
end

## Predictive recording ##

# The data rows a step records a predictive for, and the most components it records
function _predictive_layout(dyn::_DataDynamics, aggregator)
    prop = _untransformed(dyn.propagator)
    return idxs_predicted(prop), _n_components(prop, aggregator)
end
_predictive_layout(dyn::_PhaseDynamics, aggregator) = (idxs_predicted(dyn.decoder), 1)

function _enable_predictive!(sys::DelayDynamicalSystem)
    rows, C = _predictive_layout(sys.f, sys.p[1].aggregator)
    F = eltype_of(sys.f)
    for p in sys.p
        p.cache.predictive = (fill(F(NaN), length(rows), C), fill(F(NaN), length(rows), C))
    end
    return sys
end

# Components × rows × saved times × trajectories, for the means and the sds
function _predictive_arrays(sys::DelayDynamicalSystem, n_save::Int)
    buf = sys.p[1].cache.predictive
    buf === nothing && return nothing
    R, C = size(buf[1])
    return ntuple(_ -> fill(eltype(buf[1])(NaN), C, R, n_save, length(sys)), 2)
end

_save_predictive!(::Nothing, ::DelayDynamicalSystem, ::Int) = nothing
function _save_predictive!(arrays, sys::DelayDynamicalSystem, j::Int)
    for (k, p) in enumerate(sys.p), (A, B) in zip(arrays, p.cache.predictive)

        A[:, :, j, k] .= permutedims(B)
    end
end

# `y_rows`: the data rows of the solution's `y`
_predictive(::Nothing, ::DelayDynamicalSystem, ::Vector{Int}) = nothing
function _predictive(arrays, sys::DelayDynamicalSystem, y_rows::Vector{Int})
    rows = first(_predictive_layout(sys.f, sys.p[1].aggregator))
    _Predictive(arrays..., [findfirst(==(r), y_rows) for r in rows], collect(rows),
        _transform(sys.f))
end
