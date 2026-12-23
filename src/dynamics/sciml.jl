## SciML interop ##
# `prob.p` is a `DelayStepParams`. The step reads the aggregator from the propagator, so a
# generic `solve(prob, alg)` (e.g. `FunctionMap()` after `using OrdinaryDiffEq`) steps with it.

## Step params ##

"""
    DelayCache{T}

Per-trajectory mutable scratch buffers — one fresh allocation per trajectory so
`EnsembleThreads()` doesn't race.
"""
mutable struct DelayCache{T <: AbstractFloat}
    enc_cache::EncoderCache{T}
    z_step::Vector{T}
    # The step's predictive means and sds (reported rows × components, `NaN` past this
    # step's components) when an ensemble `solve(…; save_predictive = true)` records them
    predictive::Union{Nothing, NTuple{2, Matrix{T}}}
end
DelayCache{T}(enc_cache, z_step) where {T} = DelayCache{T}(enc_cache, z_step, nothing)

"""
    DelayStepParams{D, M, C, R, K, I}

Parameters passed to the SciML step function. `dynamics`, `Yt`, and
`filter_phase` are shared (same reference/value) across all trajectories. `cache` and
`rng` are freshly allocated per trajectory to avoid thread races: `cache` holds scratch
buffers, `rng` is this trajectory's own independent RNG (see [`_spawn_rng`](@ref)).
`root_seed` is shared — it is the seed every trajectory's `rng` was derived from, kept
around so a later trajectory can be spawned (`make_step_params_like`) consistently with
the ones already built.

`ic` is the per-trajectory IC resampling spec from `DiscreteProblem`, so this package's
ensemble `solve` resamples each trajectory's IC as `DynamicalSystem(dyn, y0)` does.

`filter_phase` only affects phase-space [`DelayMap`](@ref)'s step function. It is fixed at
`DiscreteProblem`/`DynamicalSystem` construction time, since it sets the state shape. The
aggregator is the propagator's (`dynamics.propagator.aggregator`).
"""
struct DelayStepParams{
    D <: DelayMap, M <: Union{Nothing, AbstractMatrix}, C <: DelayCache,
    R <: Random.AbstractRNG, K <: AbstractVector, I}
    dynamics::D
    Yt::M
    filter_phase::Bool
    cache::C
    root_seed::UInt64
    rng::R
    clock::K
    ic::I
end

# One rng type for the i.i.d. and the `sampler` streams keeps `DelayDynamicalSystem.p`
# concretely typed
const _RolloutRNG = Union{Random.Xoshiro, _QMCStream}
function DelayStepParams(dynamics::D, Yt::M, filter_phase::Bool, cache::C,
        root_seed::UInt64, rng::_RolloutRNG, clock::K,
        ic::I) where {
        D <: DelayMap, M <: Union{Nothing, AbstractMatrix}, C <: DelayCache,
        K <: AbstractVector, I}
    DelayStepParams{D, M, C, _RolloutRNG, K, I}(
        dynamics, Yt, filter_phase, cache, root_seed, rng, clock, ic)
end

# The aggregator the step uses: the propagator's
_aggregator(p::DelayStepParams) = _aggregator(p.dynamics)

"""
    make_step_params(dyn; Yt=nothing, filter_phase=true, root_seed, index=1,
                     ic=NoICSpec()) -> DelayStepParams

`root_seed`/`index` are required (no default) — every caller must consciously supply a
seed, rather than silently sharing one RNG across trajectories. `index` picks this
trajectory's RNG out of the `root_seed`-derived family via [`_spawn_rng`](@ref).
`Yt` is stored as given: pass the output of [`_prepare_yt`](@ref).
"""
function make_step_params(
        dyn::DelayMap; Yt::Union{Nothing, AbstractMatrix} = nothing,
        filter_phase::Bool = true, root_seed::UInt64, index::Integer = 1, ic = NoICSpec()
)
    return DelayStepParams(
        dyn, Yt, filter_phase, _make_cache(dyn),
        root_seed, _spawn_rng(root_seed, index), _clock_increments(dyn.embedding.encoder), ic)
end

## yt validation ##

# Rows of the unfiltered phase-space state `y_last`: decoded rows and Seasonal clocks
function _idxs_reported(dyn::_PhaseMap)
    clocks = _idxs_seasonal(dyn.embedding.encoder)
    isempty(clocks) ? idxs_predicted(dyn.decoder) :
    sort(union(idxs_predicted(dyn.decoder), clocks))
end

# Rows of `dyn`'s ambient buffer that its step does not sample (they come from `yt`)
function _idxs_exogenous(dyn::DelayMap)
    setdiff(1:indim(dyn.embedding.encoder), idxs_predicted(dyn),
        _idxs_seasonal(dyn.embedding.encoder))
end

"""
    _prepare_yt(dyn, yt, filter_phase, t0) -> Union{Nothing, Matrix}

Normalize `yt` (raw units) to a `dims × time` matrix in transformed units `u`. Throw if
it has the wrong row count, an infinite entry, or a `NaN` in a row `dyn` does not sample,
or if such rows exist and `yt === nothing`. The unfiltered phase-space rollout takes
`yt` only to reset [`Seasonal`](@ref) clock rows.
"""
function _prepare_yt(dyn::DelayMap, yt, filter_phase::Bool, t0::Integer)
    Di = indim(dyn.embedding.encoder)
    if _z0_is_primary(dyn, filter_phase)
        clocks = _idxs_seasonal(dyn.embedding.encoder)
        yt === nothing && return nothing
        isempty(clocks) && throw(ArgumentError(
            "`yt` is not used when filter_phase=false: the unfiltered phase-space rollout " *
            "has no ambient-data buffer to overlay"))
        Yt = _normalize_yt(yt, eltype(dyn))
        size(Yt, 1) == Di || throw(DimensionMismatch(
            "yt has $(size(Yt, 1)) rows, expected indim(enc) = $Di"))
        other = setdiff(1:Di, clocks)
        all(isnan, view(Yt, other, :)) || throw(ArgumentError(
            "with filter_phase=false, `yt` only resets the Seasonal clock row(s) $clocks; " *
            "give NaN in every other row"))
        any(isinf, Yt) && throw(ArgumentError("yt has an infinite entry"))
        return Yt
    end
    exog = _idxs_exogenous(dyn)
    if yt === nothing
        isempty(exog) || throw(ArgumentError("no `yt` given, but " * _exogenous_msg(exog)))
        return nothing
    end
    Yt = _normalize_yt(yt, eltype(dyn))
    size(Yt, 1) == Di || throw(DimensionMismatch(
        "yt has $(size(Yt, 1)) rows, expected indim(enc) = $Di"))
    any(isinf, Yt) && throw(ArgumentError(
        "yt has an infinite entry; mark an unobserved value with `NaN` or `missing`"))
    # Column `t` is absolute time `t`; a rollout from `t0` reads the columns after it
    for i in exog
        j = findfirst(isnan, view(Yt, i, (t0 + 1):size(Yt, 2)))
        j === nothing || throw(ArgumentError(
            "yt is NaN at row $i, time $(t0 + j), but " * _exogenous_msg(exog)))
    end
    _check_bound(Yt, _transform(dyn), 1:Di, "yt")
    return _forward(_transform(dyn), Yt)   # raw y → u, as the rollout buffers hold
end

# Throw if `yt` cannot serve a rollout of `horizon` steps after absolute time `t0`: column `t`
# of `yt` is absolute time `t`
function _check_yt_horizon(p::DelayStepParams, t0::Integer, horizon::Integer)
    p.Yt === nothing && return nothing
    t_end = t0 + horizon
    horizon ≥ 1 && size(p.Yt, 2) < t0 + 1 &&
        throw(ArgumentError(
            "yt has $(size(p.Yt, 2)) columns, but the rollout runs at times $(t0 + 1):$t_end; " *
            "column t of yt is absolute time t"))
    exog = _idxs_exogenous(p.dynamics)
    (isempty(exog) || size(p.Yt, 2) ≥ t_end) && return nothing
    throw(DimensionMismatch(
        "yt has $(size(p.Yt, 2)) columns, but the rollout runs to time $t_end and " *
        _exogenous_msg(exog)))
end

"""
    make_step_params_like(p, index; root_seed=p.root_seed) -> DelayStepParams

New `DelayStepParams` with the same `dynamics`, `Yt`, and `filter_phase` as
`p`, but a fresh `cache` and a fresh `rng` (trajectory `index`, derived from
`root_seed` via [`_spawn_rng`](@ref)). Used when spawning additional trajectories.

Pass `root_seed` explicitly to start a new independent family (e.g. `reinit!`
re-deriving trajectories from a freshly-drawn seed); omit it to spawn another
trajectory from the *same* family `p` already belongs to (e.g. the `EnsembleProblem`
`prob_func`, where every trajectory must trace back to one `DiscreteProblem`'s seed).
"""
function make_step_params_like(p::DelayStepParams, index::Integer; root_seed::UInt64 = p.root_seed)
    DelayStepParams(
        p.dynamics, p.Yt, p.filter_phase, _make_cache(p.dynamics),
        root_seed, _spawn_rng(root_seed, index), p.clock, p.ic)
end

# Unfiltered `phase_step!` does not use `p.cache`
function _make_cache(dyn::DelayMap)
    F = eltype(dyn)
    z_len = _n_extended(_input(dyn.propagator)) + outdim(dyn.embedding.encoder)
    return DelayCache{F}(make_step_cache(dyn.embedding.encoder), Vector{F}(undef, z_len))
end

## DiscreteProblem ##

"""
    DiscreteProblem(dyn::DelayMap, y0, tspan; z0=nothing, filter_phase=true, yt=nothing,
                     rng=Random.default_rng())

Build a standard `SciMLBase.DiscreteProblem` for one trajectory of the delay
dynamics. Exactly one of `y0`/`z0` is required — which one depends on the
model and `filter_phase`; see [`_dynamics_initial_state`](@ref) for the full
contract. If `z0` is the one required, pass `y0=nothing` explicitly, e.g.
`DiscreteProblem(dyn, nothing, (0, 5); z0=z0_window)`.

`yt` follows the contract in [`DynamicalSystem`](@ref)'s docstring.

`filter_phase` is fixed here, at construction time, since it changes the
required state shape. The aggregator is the propagator's setting.

`rng` seeds the IC's own draws and `p.root_seed`. `DynamicalSystem(prob)` and
`solve(prob; rng)` draw the rollout from their own `rng` instead, so this `rng` sets the
rollout only when the raw `EnsembleProblem(prob_disc)` goes to SciML's own ensemble
solvers — see [`DelayStepParams`](@ref).

The returned object is a plain `SciMLBase.DiscreteProblem`. Wrap it with
`EnsembleProblem(prob_disc)` to run ensembles, or promote it to
`DynamicalSystem(prob_disc)` for the DynamicalSystems-style API.
"""
function SciMLBase.DiscreteProblem(
        dyn::DelayMap,
        y0,
        tspan::Tuple{<:Integer, <:Integer};
        z0 = nothing,
        filter_phase::Bool = true,
        yt = nothing,
        rng::Random.AbstractRNG = Random.default_rng()
)
    _check_trained(dyn, "DiscreteProblem")
    _check_t0(tspan[1])
    yt_prepared = _prepare_yt(dyn, yt, filter_phase, tspan[1])
    u0, ic = _dynamics_initial_state(dyn, y0, z0, filter_phase, rng)
    root_seed = rand(rng, UInt64)
    p = make_step_params(
        dyn; Yt = yt_prepared, filter_phase = filter_phase, root_seed = root_seed, ic = ic)
    return DiscreteProblem(_step_function(dyn, filter_phase), u0, tspan, p)
end

# Single Int tspan: treated as horizon `0:tspan`
function SciMLBase.DiscreteProblem(dyn::DelayMap, y0, tspan::Integer; kwargs...)
    DiscreteProblem(dyn, y0, (0, Int(tspan)); kwargs...)
end

## EnsembleProblem extension ##

# A DiscreteProblem built by this package
const _DelayDiscreteProblem = SciMLBase.DiscreteProblem{
    <:Any, <:Any, <:Any, <:DelayStepParams
}

"""
    EnsembleProblem(prob::DiscreteProblem; prob_func=nothing, ...)

Wrap a delay-dynamics `DiscreteProblem` (one whose `p` is a [`DelayStepParams`](@ref))
for ensemble solves. The default `prob_func` gives trajectory `i` its own `cache` and
`rng` via [`make_step_params_like`](@ref), so `EnsembleThreads()` does not race.

!!! warning
    A caller-supplied `prob_func` replaces that regeneration. It must build its own
    per-trajectory `p` (e.g. with [`make_step_params_like`](@ref)), or every trajectory
    shares one `cache` and one `rng`, and an `EnsembleThreads()` solve corrupts both.
"""
function SciMLBase.EnsembleProblem(
        prob::_DelayDiscreteProblem; prob_func = nothing, safetycopy = false, kwargs...)
    pf = isnothing(prob_func) ? _RespawnParams(prob.p) : prob_func
    # Bypass our own method by invoking the SciMLBase fallback signature.
    return invoke(EnsembleProblem, Tuple{SciMLBase.AbstractDEProblem}, prob;
        prob_func = pf, safetycopy, kwargs...)
end

# Default `prob_func`: trajectory `i` gets its own cache and an rng derived from
# `(p.root_seed, i)`, so concurrent calls are safe. SciMLBase 3 calls it as `(prob, ctx)`
# with an `EnsembleContext`; `i = ctx.sim_id`.
struct _RespawnParams{P <: DelayStepParams}
    p::P
end
function (f::_RespawnParams)(prob, ctx)
    remake(prob; p = make_step_params_like(f.p, ctx.sim_id))
end

## DynamicalSystem(prob) ##

"""
    DynamicalSystem(prob::DiscreteProblem; rng=Random.default_rng()) -> DelayDynamicalSystem

The [`DelayDynamicalSystem`](@ref) of a delay-dynamics `DiscreteProblem` (one whose `p` is
a [`DelayStepParams`](@ref)). It starts at `prob.tspan[1]`; `rng` seeds its draws.
"""
function DynamicalSystemsBase.DynamicalSystem(
        prob::_DelayDiscreteProblem; rng::Random.AbstractRNG = Random.default_rng())
    return DelayDynamicalSystem(_engine(prob, rng, EnsembleSerial(), _default_sampler()))
end

# The rollout engine of `prob`: `filter_phase`, `Yt` and the IC spec come from `prob.p`;
# the rng and cache are new
function _engine(prob::_DelayDiscreteProblem, rng::Random.AbstractRNG,
        ensemble::SciMLBase.EnsembleAlgorithm, sampler::SamplingAlgorithm)
    dyn = prob.p.dynamics
    root_seed = rand(rng, UInt64)
    p = make_step_params(dyn; Yt = prob.p.Yt,
        filter_phase = prob.p.filter_phase, root_seed = root_seed, ic = prob.p.ic)
    return _DelayEnsemble(dyn, prob.u0, [copy(prob.u0)], [copy(prob.u0)], [p], rng, 0,
        Int(prob.tspan[1]), prob.p.ic, _check_ensemble(ensemble), _check_sampler(sampler))
end

## solve overrides ##

"""
    solve(prob::DiscreteProblem; saveat=nothing, rng=Random.default_rng()) -> DelaySolution

Single-trajectory solve. `saveat` (default `nothing`: every step) and `sol.t` are absolute
times in `prob.tspan`. `rng` seeds the rollout. Returns a [`DelaySolution`](@ref).
"""
function SciMLBase.solve(
        prob::_DelayDiscreteProblem;
        saveat = nothing, rng::Random.AbstractRNG = Random.default_rng()
)
    t0, horizon, rel = _solve_times(prob, saveat)
    ens = _trajectory!(_engine(prob, rng, EnsembleSerial(), _default_sampler()), horizon;
        trajectories = 1, saveat = rel)
    return DelaySolution(_ydata(ens)[:, :, 1], _zdata(ens)[:, :, 1], ens.t .+ t0, ens.save_idxs)
end

# `prob.tspan`'s start, the horizon, and `saveat` relative to the start
function _solve_times(prob, saveat)
    t0, t1 = prob.tspan
    horizon = t1 - t0
    rel = isnothing(saveat) ? (0:horizon) : saveat .- t0
    return t0, horizon, rel
end

# `solve(::EnsembleProblem)` rolls out through the engine, which calls no
# `prob_func`/`output_func`/`reduction`; reject non-default ones
function _check_ensemble_defaults(prob::EnsembleProblem)
    ref = EnsembleProblem(prob.prob)
    prob.prob_func isa _RespawnParams || throw(ArgumentError(
        "solve(::EnsembleProblem) does not call a custom prob_func; build " *
        "one DiscreteProblem per variant instead"))
    (prob.output_func === ref.output_func && prob.reduction === ref.reduction) ||
        throw(ArgumentError(
            "solve(::EnsembleProblem) does not call output_func or reduction; " *
            "post-process the returned EnsembleDelaySolution instead"))
    return nothing
end

"""
    solve(prob::EnsembleProblem, ensemble=EnsembleSerial(); trajectories=1, saveat=nothing,
          rng=Random.default_rng(), sampler=SobolSample(R = OwenScramble(base = 2, pad = 32)),
          save_predictive=false)
        -> EnsembleDelaySolution

Ensemble solve returning an [`EnsembleDelaySolution`](@ref). It steps every trajectory
together and batches their GP predictions, without the SciML ODE loop. `ensemble` is the
SciML ensemble algorithm: `EnsembleThreads()` spreads each step's batched GP predictions over
Julia threads; results do not depend on it. Start Julia with threads (`julia -t N`) for it
to have an effect, and consider `BLAS.set_num_threads(1)` so BLAS threads do not compete
with them.

`saveat` (default `nothing`: every step) and `sol.t` are absolute times in
`prob.prob.tspan`. `rng` seeds every draw: the starts, the steps and the randomization of
`sampler`. Pass the same seeded `rng` to replay an ensemble. A custom `prob_func`,
`output_func` or `reduction` on `prob` throws, since this path does not call them.

`sampler` is how the trajectories draw their random numbers, a QuasiMonteCarlo.jl sampler.
The default, Owen-scrambled Sobol points (randomized quasi-Monte Carlo), gives trajectory
`k` the coordinates of point `k` in draw order, so fewer trajectories reach a given accuracy
than with i.i.d. draws; a power-of-2 number of trajectories gives the best accuracy. Each
call draws a fresh randomized point set, after a pilot rollout of up to 8 trajectories that
counts the draws per trajectory. The point set has at most 2^18 entries, points ×
coordinates (about 250 MB, 0.25 s), or one coordinate when there are more points, and at
most 21201 coordinates for Sobol, so a large ensemble takes it for its first draws only.
`RandomSample()` draws i.i.d. from `rng`. A randomization left at its default rng is seeded
from `rng`. Raw-bit draws, and draws past the point, come from the trajectory's own rng.

`save_predictive = true` saves each trajectory's one-step predictive at each saved time
after the start: the Normals that it draws its forecast rows of `y` from (the `Mixture`
candidates, one aggregate Normal, or the decoder's Normal in phase space; an exact
[`Decoder`](@ref) has none, and throws). `quantile`,
`median`, `wis` and `plot` then take the bands of `y` from the mixture of these over
trajectories (conditional Monte Carlo) instead of from the drawn values. It needs fewer
trajectories for a given accuracy, and is exact at the first step when all trajectories
start from one state (no `NaN` in `y0` and a deterministic encoder). It combines with a
quasi-Monte Carlo `sampler`. `mean`, `var` and the `z` rows still use the values. A row that
`yt` sets at a step keeps its value there. Costs: each step predicts every `Mixture`
candidate, not only the one drawn; the memory is components × rows × saved times ×
trajectories, twice; and each quantile of a time and row costs time in proportion to
trajectories × components.

`sol.u[k]` is the [`DelaySolution`](@ref) of trajectory `k`; `sol.elapsedTime` reports
total wall-clock seconds.
"""
function SciMLBase.solve(
        prob::EnsembleProblem{<:_DelayDiscreteProblem},
        ensemble::SciMLBase.EnsembleAlgorithm = EnsembleSerial();
        trajectories::Int = 1,
        saveat = nothing,
        rng::Random.AbstractRNG = Random.default_rng(),
        sampler::SamplingAlgorithm = _default_sampler(),
        save_predictive::Bool = false
)
    clock_start = time()
    _check_ensemble_defaults(prob)
    sys = _engine(prob.prob, rng, ensemble, sampler)
    t0, horizon, rel = _solve_times(prob.prob, saveat)
    ens = _trajectory!(sys, horizon; trajectories, saveat = rel, save_predictive)
    return EnsembleDelaySolution(_ydata(ens), _zdata(ens), ens.t .+ t0, ens.save_idxs,
        time() - clock_start, true, ens.predictive)
end
