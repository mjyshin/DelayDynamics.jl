## Rollout engine and DelayDynamicalSystem ##
# `_DelayEnsemble` steps independent realizations of one `DelayMap` together, one
# rolling-buffer `ComponentArray` and one rng per trajectory. `DelayDynamicalSystem` wraps
# one of one trajectory for the DynamicalSystems interface.

## IC resampling specs ##

# Determines how per-trajectory ICs are (re)built in _build_u_vec / _reinit!.

struct NoICSpec end   # deterministic IC — all u0 copies are identical

struct DataICSpec{F, M <: AbstractMatrix{F}}
    Y0_hist::M          # last n_hist cols of Y0, re-encoded per trajectory
end

struct PhaseICSpec{F}
    y0::Vector{F}   # y0 in transformed units `u` (NaN = resample from decoder per trajectory)
end

"""
    _DelayEnsemble

The rollout engine: independent stochastic realizations of a [`DelayMap`](@ref), stepped
together so that each step batches its GP predictions. [`DelayDynamicalSystem`](@ref)
holds one of one trajectory; `solve(::EnsembleProblem)` builds one of many.

# Fields
- `f`        — the trained `DelayMap`
- `u0`       — canonical IC state (ComponentArray)
- `u::Vector`    — current rolling buffers, one per trajectory
- `u_next::Vector` — scratch buffers for the next tick; `_step!` swaps `u` and `u_next`
- `p::Vector`    — per-trajectory step parameters (caches, yt overlay, rng)
- `rng`          — RNG of the IC and step seeds
- `t::Int`       — steps since the IC (0 after `_reinit!`)
- `t0::Int`      — absolute time of the IC; step `k` runs at time `t0 + k`
- `_ic`          — IC resampling spec (`NoICSpec`, `DataICSpec`, or `PhaseICSpec`)
- `ensemble`     — `EnsembleSerial()` or `EnsembleThreads()` for the batched predictions
- `sampler`      — the QuasiMonteCarlo.jl sampler of `_trajectory!`
"""
mutable struct _DelayEnsemble{D <: DelayMap, U, P}
    f::D
    u0::U
    u::Vector{U}
    u_next::Vector{U}
    p::Vector{P}
    rng::Random.AbstractRNG
    t::Int
    t0::Int
    _ic::Any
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
Base.length(sys::_DelayEnsemble) = length(sys.u)

## Constructor (direct) ##

"""
    _z0_is_primary(dyn::DelayMap, filter_phase::Bool) -> Bool

`true` iff `z0` (not `y0`) is the primary/required IC source for this `dyn`/`filter_phase`
combination. `filter_phase` only ever means something for phase-space `DelayMap`.
"""
_z0_is_primary(dyn::DelayMap, filter_phase::Bool) = dyn isa _PhaseMap && !filter_phase

"""
    _dynamics_initial_state(dyn::DelayMap, y0, z0, filter_phase, rng) -> (u0, ic)

Shared IC-building logic for [`DynamicalSystem`](@ref) and [`DiscreteProblem`](@ref).
It covers every `DelayMap` type. Exactly one of `y0`/`z0` is required.
[`_z0_is_primary`](@ref) decides which one:
- `z0` primary (phase-space `DelayMap` with `filter_phase=false`): `z0` (a phase-space window
  or vector) is required. `y0` is an optional override of the reported `y`: the decoded
  rows and any [`Seasonal`](@ref) clock rows, or every ambient row. `NaN` entries in
  `y0` are resampled from the decoder, independently per trajectory. If `y0` is not
  given at all, the function decodes `z0`'s last column instead. A clock row must be
  given: the rollout advances it from there.
- `y0` primary (everything else): `y0` (a real ambient-data window) is required. The
  propagator conditions on real ambient data. For phase-space `DelayMap` with
  `filter_phase=true`, it also re-encodes the data every step. `z0` is an optional
  phase start only with `filter_phase = false`.

`rng` seeds this canonical `u0`'s own decoder resampling (`NaN` entries in `y0`, `z0`
primary branch only). It is drawn from once, directly — this is a single shared
snapshot (the engine's `u0`), not a per-trajectory draw; per-trajectory IC draws
happen later, in `_build_u_vec`, from `rng`-derived children.
"""
function _dynamics_initial_state(
        dyn::DelayMap, y0, z0, filter_phase::Bool, rng::Random.AbstractRNG)
    F = eltype(dyn)
    if _z0_is_primary(dyn, filter_phase)
        z0 === nothing && throw(ArgumentError(
            "z0 (a phase-space window or vector) is required when filter_phase=false — " *
            "unfiltered phase sampling recurses purely in phase space; y0 is optional and " *
            "only used for the reported y."
        ))
        # A Vector is one phase point; else a window of them (dims × time)
        Z0 = Matrix{F}(z0 isa AbstractVector{<:Real} ? reshape(z0, :, 1) : _to_colmajor(z0))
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
        z0 === nothing || throw(ArgumentError(
            "z0 starts only a filter_phase = false phase-space system; this one starts " *
            "from y0, a data history"))
        _check_data_history(y0, "y0")
        y0 === nothing && throw(ArgumentError(
            "y0 (a real ambient-data window) is required" *
            (dyn isa _PhaseMap ? " when filter_phase=true" : "") *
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

        # A NaN in Z_buf is a data gap. https://github.com/mjyshin/DelayDynamics.jl/issues/11
        any(isnan, u0.Z_buf) &&
            @warn "The initial phase history has a NaN lag — part of " *
                  "y0's required window could not be fully encoded (a data gap). The " *
                  "propagator still combines whichever lags are complete; the rollout " *
                  "throws once an output has no usable lag left. See `DynamicalSystem`'s docstring."

        # Each trajectory re-encodes the history: a stochastic encoder gives each its own IC
        enc = dyn.embedding.encoder
        n_hist = delay_window(enc.d, enc.τ) - 1 + maximum(_dt(dyn.propagator))
        Y0_hist = Matrix{F}(view(Y0, :, (size(Y0, 2) - n_hist + 1):size(Y0, 2)))
        return u0, DataICSpec(Y0_hist)
    end
end

"""
    DynamicalSystem(rule::DelayMap, y0=nothing; z0=nothing, filter_phase=true, yt=nothing,
                    t0=0, rng=Random.default_rng()) -> DelayDynamicalSystem

One stochastic trajectory of a trained `rule`, as a [`DelayDynamicalSystem`](@ref). It
starts at absolute time `t0`.

- A data-space `rule`, or a phase-space one with `filter_phase = true` (each step decodes,
  then re-encodes), starts from `y0`, a data history (a `Matrix` or `StateSpaceSet`,
  dims × time).
- `filter_phase = false` steps in phase space only. It starts from `z0`, a phase point or
  a window of them; `y0` then optionally gives the reported rows of `y` (one point; `NaN`
  entries are drawn from the decoder).

`rng` seeds every draw. Pass the same seeded `rng` to replay a trajectory.

`yt` (`dims × time`, column `t` = absolute time `t`) gives known data. Its non-`NaN`
entries replace the sampled values at that time, and `NaN` marks an unobserved value. A
row that the propagator (or the decoder, in phase space) does not sample takes its value
from `yt` only, so `yt` must give a finite value for that row at every step taken; else
the constructor, `trajectory` or `step!` throws. With `filter_phase = false`, `yt` only
resets [`Seasonal`](@ref) clock rows. The propagator's `aggregator` setting combines its
per-lag forecasts.

!!! warning
    A gap in `y0` (from `missing`/`NaN` in the data) that leaves the initial phase history
    with a NaN lag gives one `@warn`, not an error: the propagator combines the lags that
    are complete. But a step throws `ArgumentError` the first time an output has no usable
    lag left (its history missing, with no `yt` value to replace it), and names that
    output. A `NaN` written into the buffer does not clear, so this is reported at once.
"""
function DynamicalSystemsBase.DynamicalSystem(
        dyn::DelayMap,
        y0 = nothing;
        z0 = nothing,
        filter_phase::Bool = true,
        yt = nothing,
        t0::Integer = 0,
        rng::Random.AbstractRNG = Random.default_rng()
)
    _check_trained(dyn, "DynamicalSystem")
    _check_t0(t0)
    yt_prepared = _prepare_yt(dyn, yt, filter_phase, t0)
    u0, ic = _dynamics_initial_state(dyn, y0, z0, filter_phase, rng)
    return DelayDynamicalSystem(_build_system(dyn, u0, ic, 1, yt_prepared, rng,
        filter_phase, EnsembleSerial(), _default_sampler(), t0))
end

# `y0` of an unfiltered phase-space rollout as one vector (the last point of a multi-point
# input); a `NaN` entry is resampled from the decoder (`_resolve_phase_y0`)
function _normalize_phase_y0(y0, ::Type{F}) where {F}
    y0 isa Real && return F[y0]
    y0 isa AbstractVector{<:Union{Missing, Real}} && return Vector{F}(_coalesce_nan(y0))
    return vec(Matrix{F}(_to_colmajor(y0))[:, end])
end

function _build_system(dyn, u0, ic, trajectories, yt, rng, filter_phase::Bool,
        ensemble::SciMLBase.EnsembleAlgorithm, sampler::SamplingAlgorithm, t0::Integer)
    trajectories ≥ 1 || throw(ArgumentError("trajectories must be ≥ 1, got $trajectories"))
    # Separate seed families for IC resampling and step draws (see `_spawn_rng`)
    ic_root_seed = rand(rng, UInt64)
    step_root_seed = rand(rng, UInt64)
    u_vec = _build_u_vec(ic, u0, dyn, trajectories, ic_root_seed)
    u_next_vec = [copy(u) for u in u_vec]
    p_vec = [make_step_params(dyn; Yt = yt, filter_phase = filter_phase,
                 root_seed = step_root_seed, index = k)
             for k in 1:trajectories]
    return _DelayEnsemble(dyn, u0, u_vec, u_next_vec, p_vec, rng, 0, t0, ic,
        _check_ensemble(ensemble), _check_sampler(sampler))
end

# Per-trajectory ICs; only the `PhaseICSpec` method draws from `ic_root_seed`

_build_u_vec(::NoICSpec, u0, ::Any, n, ::UInt64) = [copy(u0) for _ in 1:n]

function _build_u_vec(ic::DataICSpec, ::Any, dyn::DelayMap, n, ::UInt64)
    return [begin
                build_initial_state(dyn, ic.Y0_hist)  # independent encoder call per trajectory
            end
            for _ in 1:n]
end

function _build_u_vec(ic::PhaseICSpec, u0, dyn::_PhaseMap, n, ic_root_seed::UInt64)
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

function _resolve_phase_y0(dyn::_PhaseMap, Z, y0, rng::Random.AbstractRNG)
    F = eltype(dyn)
    if any(isnan, y0)
        resample = findall(isnan, y0)
        P = outdim(dyn.embedding.encoder)
        z_last = Vector{F}(view(Z, (size(Z, 1) - P + 1):size(Z, 1), size(Z, 2)))
        fd = dyn.decoder(z_last)   # a sample in u, as `y_last` holds
        y_sample = _rand_point(rng, fd; idxs = _idxs_reported(dyn)[resample])
        y0_resolved = Vector{F}(y0)
        y0_resolved[resample] .= y_sample
        return y0_resolved
    else
        return Vector{F}(y0)
    end
end

## Stepping ##

# One step of every trajectory at absolute time `t`
function _apply_step!(du, u, p, t, dyn::DelayMap)
    return _step_function(dyn, p.filter_phase)(du, u, p, t)
end

# Batched over trajectories: a recording pass (on rng copies) collects every `(gp, z)`,
# `_fill_point_table!` predicts them in one call per GP, and the real pass draws from the
# table. Phase space records twice, since the decoder input is the propagator's draw.
# Bitwise equal to unbatched stepping; see test/propagation/test_point_cache.jl.
function _step!(sys::_DelayEnsemble)
    late = _step_batched!(sys)
    late == 0 || @debug "$late GP predictions were not batched in this step" late
    return sys
end

# One batched step; returns the number of predictions the real pass had to compute itself
# (0 unless the record/replay invariant above is broken)
function _step_batched!(sys::_DelayEnsemble)
    t_next = sys.t + 1
    threaded = sys.ensemble isa EnsembleThreads && Threads.nthreads() > 1
    late = _with_point_cache() do
        table = _point_table()
        table.recording = true
        while true
            table.skipped = false
            _foreach_trajectory(sys, table, threaded) do k
                p_rec = _with_rng(sys.p[k], copy(sys.p[k].rng))
                _apply_step!(sys.u_next[k], sys.u[k], p_rec, sys.t0 + t_next, sys.f)
            end
            isempty(table.pending) && break
            _fill_point_table!(table; threaded)
            table.skipped || break
        end
        table.recording = false
        _foreach_trajectory(sys, table, threaded) do k
            _apply_step!(sys.u_next[k], sys.u[k], sys.p[k], sys.t0 + t_next, sys.f)
        end
    end
    sys.u, sys.u_next = sys.u_next, sys.u
    sys.t = t_next
    return late
end

# Run `f(k)` for every trajectory under `table` (threaded: per-task tables sharing
# `table.dists` read-only); returns the late misses. Results do not depend on thread count.
function _foreach_trajectory(f, sys::_DelayEnsemble, table::_PointTable, threaded::Bool)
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
        p.dynamics, p.Yt, p.filter_phase, p.cache, p.root_seed, rng, p.clock,
        p.ic)
end

function _step!(sys::_DelayEnsemble, n::Integer)
    n ≥ 0 || throw(ArgumentError("n must be non-negative, got $n"))
    for _ in 1:n
        _step!(sys)
    end
    return sys
end

# Reset every trajectory to the IC, with `trajectories` of them. Every call derives fresh
# per-trajectory rngs from `rng` (IC resampling and step draws), so a repeated call gives a
# new realization unless `rng` is reseeded.
function _reinit!(sys::_DelayEnsemble; trajectories::Int = length(sys),
        rng::Random.AbstractRNG = sys.rng)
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

# The phase point of state `u`
function _current_z(dyn::DelayMap, u)
    P = outdim(dyn.embedding.encoder)
    return collect(u.Z_buf[(end - P + 1):end, end])
end

# Roll out `horizon` steps from the IC; `saveat` counts steps from the IC
function _trajectory!(sys::_DelayEnsemble, horizon::Integer;
        trajectories::Int = length(sys), saveat = 0:horizon,
        ensemble::SciMLBase.EnsembleAlgorithm = sys.ensemble,
        sampler::SamplingAlgorithm = sys.sampler, save_predictive::Bool = false)
    horizon ≥ 0 || throw(ArgumentError("horizon must be non-negative, got $horizon"))
    sys.ensemble = _check_ensemble(ensemble)
    _check_yt_horizon(first(sys.p), sys.t0, horizon)
    _check_saveat(saveat, horizon)
    _reinit!(sys; trajectories)
    _apply_sampler!(sys, _check_sampler(sampler), horizon)
    save_predictive && _enable_predictive!(sys)
    return _rollout!(sys, horizon, saveat)
end

## DelayDynamicalSystem ##

"""
    DelayDynamicalSystem <: DiscreteTimeDynamicalSystem

One stochastic trajectory of a trained [`DelayMap`](@ref), for the DynamicalSystems.jl
interface. Build it with [`DynamicalSystem`](@ref)`(rule, y0; …)` or
`DynamicalSystem(prob)`.

- `current_state(ds)` is the phase point `z` (a `Vector`), and `dimension(ds)` is its
  length. The full state also holds the delay window and the `z` lags, so `z` alone does
  not restart the system (`set_state!` throws).
- `trajectory(ds, T)` returns `(Z, t)`: a `StateSpaceSet` of `z` and the absolute times.
  The forecasts of `y` and ensembles come from `solve` (see [`DelaySolution`](@ref)).
- `step!`, `reinit!`, `current_time`, `initial_time` and `initial_state` follow
  DynamicalSystemsBase. `dynamic_rule(ds)` is the `DelayMap`; `current_parameters(ds)`
  is `nothing`. `isdeterministic(ds)` is `false`.

A `DelayDynamicalSystem` is not thread-safe. `deepcopy(ds)` copies its rng, so the copy
draws the same values.

# Pitfalls of analysis in `z`

The `z` trajectory is a sample path of a stochastic process. Analyses of sample paths
apply: recurrence quantification, entropies and other complexity measures, densities,
autocorrelations, return and first-passage times, all with a noise floor. Analyses that
need a deterministic Markov state do not apply: Lyapunov exponents, fixed points,
periodic orbits, continuation, basins of attraction, and correlation dimensions at small
scales (the noise fills all `P` dimensions there).

- `z` alone is not Markov in data space and with `filter_phase = true`: the hidden state
  is the data window and the `z` lags. With `filter_phase = false`, `z` is Markov only
  with one lag (`dt = 1`), no extended input rows and no [`Seasonal`](@ref) clocks.
- [`Seasonal`](@ref) clock coordinates are part of `z`, so the `z` process depends on time.
  Leave them out with `save_idxs`.
- A reduction (such as `PCAReducer`) that is not one-to-one on the data gives false
  recurrences and false neighbours in `z`.
- The noise can cause effects that the noise-free map does not have, such as
  transitions between regions.
"""
struct DelayDynamicalSystem{E <: _DelayEnsemble} <: DiscreteTimeDynamicalSystem
    engine::E
end

_filter_phase(ds::DelayDynamicalSystem) = first(ds.engine.p).filter_phase

"""
    step!(ds::DelayDynamicalSystem[, n]) -> ds

Advance `ds` by one step, or by `n` steps.
"""
step!(ds::DelayDynamicalSystem) = (_step!(ds.engine); ds)
step!(ds::DelayDynamicalSystem, n::Integer) = (_step!(ds.engine, n); ds)
step!(ds::DelayDynamicalSystem, n::Integer, ::Bool) = step!(ds, n)

"""
    reinit!(ds::DelayDynamicalSystem[, u]; t0=initial_time(ds), rng=ds's rng) -> ds

Restart `ds` at absolute time `t0`. Without `u` (or with `nothing`), from its initial
condition. Else `u` is a new start: a data history `y0` (a `Matrix` or `StateSpaceSet`) for
a data-space or filtered system; a phase start `z0` (a `Vector`, or a window of `z`) for
`filter_phase = false`. An unfiltered system with [`Seasonal`](@ref) clocks cannot restart
from `z0` alone, since the clock rows of `y0` start the clock: build a new system instead. Every call draws fresh seeds from `rng`, so a repeated call gives
a new realization; pass a seeded `rng` to replay one.
"""
function reinit!(ds::DelayDynamicalSystem, ::Nothing = nothing;
        t0::Integer = initial_time(ds), rng::Random.AbstractRNG = ds.engine.rng)
    ds.engine.t0 = _check_t0(t0)
    _reinit!(ds.engine; trajectories = 1, rng)
    return ds
end
function reinit!(ds::DelayDynamicalSystem,
        u::Union{AbstractVecOrMat, StateSpaceSet, ColVecs, RowVecs};
        t0::Integer = initial_time(ds), rng::Random.AbstractRNG = ds.engine.rng)
    eng = ds.engine
    filter_phase = _filter_phase(ds)
    if _z0_is_primary(eng.f, filter_phase)
        y0, z0 = nothing, u
    else
        _check_data_history(u, "reinit!(ds, y0)")
        y0, z0 = u, nothing
    end
    eng.u0, eng._ic = _dynamics_initial_state(eng.f, y0, z0, filter_phase, rng)
    return reinit!(ds; t0, rng)
end

# Time starts at 0: column `t` of `yt` is time `t`
function _check_t0(t0::Integer)
    t0 ≥ 0 || throw(ArgumentError("the start time t0 must be ≥ 0, got $t0"))
    return Int(t0)
end

# A data start is a history: a `Vector` is a phase point
function _check_data_history(y0, what::String)
    y0 isa AbstractVector{<:Union{Missing, Real}} && throw(ArgumentError(
        "$what takes a data history (a Matrix or StateSpaceSet, dims × time); a Vector " *
        "is a phase point z, which starts only a filter_phase = false system"))
    return nothing
end

"""
    current_state(ds::DelayDynamicalSystem) -> Vector

The current phase point `z`.
"""
current_state(ds::DelayDynamicalSystem) = _current_z(ds.engine.f, ds.engine.u[1])

"""
    initial_state(ds::DelayDynamicalSystem) -> Vector

The phase point `z` of the initial condition.
"""
initial_state(ds::DelayDynamicalSystem) = _current_z(ds.engine.f, ds.engine.u0)

current_time(ds::DelayDynamicalSystem) = ds.engine.t0 + ds.engine.t
initial_time(ds::DelayDynamicalSystem) = ds.engine.t0
isdiscretetime(::DelayDynamicalSystem) = true
isdeterministic(::DelayDynamicalSystem) = false
SciMLBase.isinplace(::DelayDynamicalSystem) = true
dynamic_rule(ds::DelayDynamicalSystem) = ds.engine.f
current_parameters(::DelayDynamicalSystem) = nothing
initial_parameters(::DelayDynamicalSystem) = nothing

set_state!(::DelayDynamicalSystem, ::AbstractVector) = _throw_set_state()
set_state!(::DelayDynamicalSystem, ::AbstractDict) = _throw_set_state()
function _throw_set_state()
    throw(ArgumentError("a DelayDynamicalSystem's state is the delay window and the z " *
                        "lags, not z alone: use reinit!(ds, y0) (or reinit!(ds, z0) " *
                        "with filter_phase = false)"))
end

function ParallelDynamicalSystem(::DelayDynamicalSystem, states)
    throw(ArgumentError("a DelayDynamicalSystem is stochastic: for many trajectories, " *
                        "solve(EnsembleProblem(DiscreteProblem(rule, y0, tspan)); trajectories)"))
end

"""
    trajectory(ds::DelayDynamicalSystem, T[, u0]; Δt=1, Ttr=0, save_idxs=nothing,
               t0=initial_time(ds)) -> (Z::StateSpaceSet, t)

Restart `ds` (from `u0` if given, see [`reinit!`](@ref)), step `T` times after `Ttr`
transient steps, and return the phase points `z` every `Δt` steps with their absolute
times `t = (t0 + Ttr):Δt:(t0 + Ttr + T)`. Unlike DynamicalSystemsBase's default, the start
is the initial condition, not the current state: `z` alone does not restart the system.
`save_idxs` selects coordinates of `z`. A `u0` or `t0` given here stays the initial
condition of `ds`, as `reinit!` leaves it. For forecasts of `y`, and for many trajectories,
use `solve`.
"""
function trajectory(ds::DelayDynamicalSystem, T::Integer, u0 = nothing;
        Δt::Integer = 1, Ttr::Integer = 0, save_idxs = nothing,
        t0::Integer = initial_time(ds))
    T ≥ 0 && Ttr ≥ 0 && Δt ≥ 1 || throw(ArgumentError(
        "need T ≥ 0, Ttr ≥ 0 and Δt ≥ 1, got T = $T, Ttr = $Ttr, Δt = $Δt"))
    _check_yt_horizon(first(ds.engine.p), t0, Ttr + T)
    reinit!(ds, u0; t0)
    step!(ds, Ttr)
    ts = (t0 + Ttr):Δt:(t0 + Ttr + T)
    pick(z) = save_idxs === nothing ? z : z[save_idxs]
    Z = [pick(current_state(ds))]
    for _ in 2:length(ts)
        step!(ds, Δt)
        push!(Z, pick(current_state(ds)))
    end
    return StateSpaceSet(Z), ts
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

_apply_sampler!(sys::_DelayEnsemble, ::RandomSample, horizon::Integer) = sys

# Trajectory `k` draws from column `k` of a fresh randomized point set
function _apply_sampler!(
        sys::_DelayEnsemble, sampler::SamplingAlgorithm, horizon::Integer)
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
function _sampler_dimension(sys::_DelayEnsemble, horizon::Integer; n::Int = 8)
    ks = 1:min(n, length(sys))
    p = [_with_rng(sys.p[k], _QMCStream(Float64[], copy(sys.p[k].rng))) for k in ks]
    pilot = _DelayEnsemble(sys.f, sys.u0, [copy(sys.u[k]) for k in ks],
        [copy(sys.u_next[k]) for k in ks], p, sys.rng, sys.t, sys.t0, sys._ic, EnsembleSerial(),
        RandomSample())
    _step!(pilot, horizon)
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
        sys::_DelayEnsemble,
        horizon::Integer,
        saveat::AbstractVector{<:Integer}
)
    return _rollout!(sys, sys.f, horizon, _normalize_saveat(saveat))
end

_normalize_saveat(r::AbstractRange{Int}) = r
_normalize_saveat(v::AbstractVector{<:Integer}) = collect(Int, v)

function _rollout!(
        sys::_DelayEnsemble,
        dynamics::_DataMap{F},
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
        _step!(sys)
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
        sys::_DelayEnsemble,
        dynamics::_PhaseMap{F},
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
        _step!(sys)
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
function _predictive_layout(dyn::_DataMap)
    prop = dyn.propagator.core
    return idxs_predicted(prop), _n_components(prop, _aggregator(dyn))
end
function _predictive_layout(dyn::_PhaseMap)
    dyn.decoder isa Decoder && dyn.decoder.predictor isa ExactPredictor &&
        throw(ArgumentError(
            "save_predictive = true needs a GP decoder: this one is exact, so its predictive " *
            "has no width, and all the spread is in the trajectories; use " *
            "save_predictive = false"))
    return idxs_predicted(dyn.decoder), 1
end

function _enable_predictive!(sys::_DelayEnsemble)
    rows, C = _predictive_layout(sys.f)
    F = eltype(sys.f)
    for p in sys.p
        p.cache.predictive = (fill(F(NaN), length(rows), C), fill(F(NaN), length(rows), C))
    end
    return sys
end

# Components × rows × saved times × trajectories, for the means and the sds
function _predictive_arrays(sys::_DelayEnsemble, n_save::Int)
    buf = sys.p[1].cache.predictive
    buf === nothing && return nothing
    R, C = size(buf[1])
    return ntuple(_ -> fill(eltype(buf[1])(NaN), C, R, n_save, length(sys)), 2)
end

_save_predictive!(::Nothing, ::_DelayEnsemble, ::Int) = nothing
function _save_predictive!(arrays, sys::_DelayEnsemble, j::Int)
    for (k, p) in enumerate(sys.p), (A, B) in zip(arrays, p.cache.predictive)

        A[:, :, j, k] .= permutedims(B)
    end
end

# `y_rows`: the data rows of the solution's `y`
_predictive(::Nothing, ::_DelayEnsemble, ::Vector{Int}) = nothing
function _predictive(arrays, sys::_DelayEnsemble, y_rows::Vector{Int})
    rows = first(_predictive_layout(sys.f))
    _Predictive(arrays..., [findfirst(==(r), y_rows) for r in rows], collect(rows),
        _transform(sys.f))
end
