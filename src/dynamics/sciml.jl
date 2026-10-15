## SciML interop ##
#
# Standard SciML convention: the aggregator is an optional second positional
# argument at solve time (mirroring `solve(prob, Tsit5())`). It binds into the
# stepper's `DelayStepParams` when the stepper is built — by `solve` on the
# caller's behalf, or by `DynamicalSystem(prob; aggregator=...)` directly:
#
#     prob_disc = DiscreteProblem(dyn, y0, (0, 30))                     # → SciMLBase.DiscreteProblem
#     prob_ens  = EnsembleProblem(prob_disc)                            # → SciMLBase.EnsembleProblem
#     sol       = solve(prob_ens, Mixture(); trajectories=100)  # → SciMLBase.EnsembleSolution
#
#     sys       = DynamicalSystem(prob_disc; aggregator=Mixture())  # → DelayDynamicalSystem
#     sol       = trajectory(sys, 50; trajectories=200)
#
# `prob_disc.p` carries a `DelayStepParams` with the model, runtime options, and
# per-trajectory scratch buffers. Its `aggregator` is a `Mixture()` placeholder —
# the struct needs a concrete one. A generic `solve(prob, alg)` that dispatches
# past this file's methods (e.g. `solve(prob_disc, FunctionMap())`) steps with
# that placeholder and its shared cache.
# `EnsembleProblem(...)` injects a `prob_func` that regenerates the cache per
# trajectory, for thread safety.

## Step params ##

"""
    DelayCache{T}

Per-trajectory mutable scratch buffers — one fresh allocation per trajectory so
`EnsembleThreads()` doesn't race.
"""
mutable struct DelayCache{T <: AbstractFloat}
    enc_cache::EncoderCache{T}
    z_step::Vector{T}
end

"""
    DelayStepParams{D, F, M, C, R}

Parameters passed to the SciML step function. `dynamics`, `aggregator`, `Yt`, and
`filter_phase` are shared (same reference/value) across all trajectories. `cache` and
`rng` are freshly allocated per trajectory to avoid thread races: `cache` holds scratch
buffers, `rng` is this trajectory's own independent RNG (see [`_spawn_rng`](@ref)).
`root_seed` is shared — it is the seed every trajectory's `rng` was derived from, kept
around so a later trajectory can be spawned (`make_step_params_like`) consistently with
the ones already built.

`filter_phase` only affects [`PhaseDynamics`](@ref)'s step function. It is fixed at
`DiscreteProblem`/`DynamicalSystem` construction time, unlike `aggregator` — see
[`PhaseDynamics`](@ref)'s docstring for how late each can still be supplied.
"""
struct DelayStepParams{
    D <: Dynamics, F, M <: Union{Nothing, AbstractMatrix}, C <: DelayCache,
    R <: Random.AbstractRNG, K <: AbstractVector}
    dynamics::D
    aggregator::F
    Yt::M
    filter_phase::Bool
    cache::C
    root_seed::UInt64
    rng::R
    clock::K
end

"""
    make_step_params(dyn; aggregator=Mixture(), Yt=nothing, filter_phase=true,
                      root_seed, index=1) -> DelayStepParams

`root_seed`/`index` are required (no default) — every caller must consciously supply a
seed, rather than silently sharing one RNG across trajectories. `index` picks this
trajectory's RNG out of the `root_seed`-derived family via [`_spawn_rng`](@ref).
`Yt` is stored as given: pass the output of [`_prepare_yt`](@ref).
"""
function make_step_params(
        dyn::Dynamics; aggregator::AbstractAggregator = Mixture(),
        Yt::Union{Nothing, AbstractMatrix} = nothing,
        filter_phase::Bool = true, root_seed::UInt64, index::Integer = 1
)
    return DelayStepParams(
        dyn, aggregator, Yt, filter_phase, _make_cache(dyn),
        root_seed, _spawn_rng(root_seed, index), _clock_increments(dyn.embedding.encoder))
end

## yt validation ##

_vars_sampled(dyn::AbstractDataDynamics) = dyn.propagator.vars_propagated
_vars_sampled(dyn::PhaseDynamics) = dyn.decoder.vars_decoded

# Rows of the unfiltered `PhaseDynamics` state `y_last`: decoded rows and Seasonal clocks
function _vars_reported(dyn::PhaseDynamics)
    clocks = _vars_seasonal(dyn.embedding.encoder)
    isempty(clocks) ? dyn.decoder.vars_decoded :
    sort(union(dyn.decoder.vars_decoded, clocks))
end

# Rows of `dyn`'s ambient buffer that its step does not sample (they come from `yt`)
function _vars_exogenous(dyn::Dynamics)
    setdiff(1:indim(dyn.embedding.encoder), _vars_sampled(dyn),
        _vars_seasonal(dyn.embedding.encoder))
end

"""
    _prepare_yt(dyn, yt, filter_phase) -> Union{Nothing, Matrix}

Normalize `yt` (raw units) to a `dims × steps` matrix in transformed units `u`. Throw if
it has the wrong row count, an infinite entry, or a `NaN` in a row `dyn` does not sample,
or if such rows exist and `yt === nothing`. The unfiltered `PhaseDynamics` rollout takes
`yt` only to reset [`Seasonal`](@ref) clock rows.
"""
function _prepare_yt(dyn::Dynamics, yt, filter_phase::Bool)
    Di = indim(dyn.embedding.encoder)
    if _z0_is_primary(dyn, filter_phase)
        clocks = _vars_seasonal(dyn.embedding.encoder)
        yt === nothing && return nothing
        isempty(clocks) && throw(ArgumentError(
            "`yt` is not used when filter_phase=false: the unfiltered PhaseDynamics rollout " *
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
    exog = _vars_exogenous(dyn)
    if yt === nothing
        isempty(exog) || throw(ArgumentError("no `yt` given, but " * _exogenous_msg(exog)))
        return nothing
    end
    Yt = _normalize_yt(yt, eltype(dyn))
    size(Yt, 1) == Di || throw(DimensionMismatch(
        "yt has $(size(Yt, 1)) rows, expected indim(enc) = $Di"))
    any(isinf, Yt) && throw(ArgumentError(
        "yt has an infinite entry; mark an unobserved value with `NaN` or `missing`"))
    for i in exog
        j = findfirst(isnan, view(Yt, i, :))
        j === nothing || throw(ArgumentError(
            "yt is NaN at row $i, step $j, but " * _exogenous_msg(exog)))
    end
    _check_bound(Yt, dyn.transform, 1:Di, "yt")
    return _forward(dyn.transform, Yt)   # raw y → u, as the rollout buffers hold
end

# Throw if `yt` has too few columns for a `horizon`-step rollout that needs its exogenous rows
function _check_yt_horizon(p::DelayStepParams, horizon::Integer)
    p.Yt === nothing && return nothing
    exog = _vars_exogenous(p.dynamics)
    (isempty(exog) || size(p.Yt, 2) ≥ horizon) && return nothing
    throw(DimensionMismatch(
        "yt has $(size(p.Yt, 2)) columns (steps), but the rollout has $horizon steps and " *
        _exogenous_msg(exog)))
end

"""
    make_step_params_like(p, index; root_seed=p.root_seed) -> DelayStepParams

New `DelayStepParams` with the same `dynamics`, `aggregator`, `Yt`, and `filter_phase` as
`p`, but a fresh `cache` and a fresh `rng` (trajectory `index`, derived from
`root_seed` via [`_spawn_rng`](@ref)). Used when spawning additional trajectories.

Pass `root_seed` explicitly to start a new independent family (e.g. `reinit!`
re-deriving trajectories from a freshly-drawn seed); omit it to spawn another
trajectory from the *same* family `p` already belongs to (e.g. the `EnsembleProblem`
`prob_func`, where every trajectory must trace back to one `DiscreteProblem`'s seed).
"""
function make_step_params_like(p::DelayStepParams, index::Integer; root_seed::UInt64 = p.root_seed)
    DelayStepParams(
        p.dynamics, p.aggregator, p.Yt, p.filter_phase, _make_cache(p.dynamics),
        root_seed, _spawn_rng(root_seed, index), p.clock)
end

# Every `Dynamics` type now carries a real `.embedding.encoder` (PhaseDynamics
# included), so one method suffices. Unfiltered `phase_step!` simply doesn't use
# `p.cache`.
function _make_cache(dyn::Dynamics)
    F = eltype(dyn)
    z_len = dyn isa ExtendedDataDynamics ?
            length(_vars_extended(dyn.propagator)) + outdim(dyn.embedding.encoder) :
            outdim(dyn.embedding.encoder)
    return DelayCache{F}(make_step_cache(dyn.embedding.encoder), Vector{F}(undef, z_len))
end

## DiscreteProblem ##

"""
    DiscreteProblem(dyn::Dynamics, y0, tspan; z0=nothing, filter_phase=true, yt=nothing,
                     rng=Random.default_rng())

Build a standard `SciMLBase.DiscreteProblem` for one trajectory of the delay
dynamics. Exactly one of `y0`/`z0` is required — which one depends on the
model and `filter_phase`; see [`_dynamics_initial_state`](@ref) for the full
contract. If `z0` is the one required, pass `y0=nothing` explicitly, e.g.
`DiscreteProblem(dyn, nothing, (0, 5); z0=z0_window)`.

`yt` follows the contract in [`DynamicalSystem`](@ref)'s docstring.

`filter_phase` is fixed here, at construction time, since it changes the
required state shape. `aggregator` isn't fixed here: it's chosen later, at
`solve(prob, aggregator)` or `DynamicalSystem(prob; aggregator=...)`
(see [`PhaseDynamics`](@ref)'s docstring).

`rng` seeds this trajectory's stochastic draws (both the IC's, if any, and the
step function's). `DynamicalSystem(prob)`/`solve(prob)` rebuild `p` fresh with
their own `rng` before stepping (matching how they already rebuild `aggregator`),
so this `rng` mainly matters if you feed the raw `EnsembleProblem(prob_disc)` into
SciML's own ensemble solvers instead of this package's `solve` — see
[`DelayStepParams`](@ref).

The returned object is a plain `SciMLBase.DiscreteProblem`. Wrap it with
`EnsembleProblem(prob_disc)` to run ensembles, or promote it to
`DynamicalSystem(prob_disc)` for the DynamicalSystems-style API.
"""
function SciMLBase.DiscreteProblem(
        dyn::Dynamics,
        y0,
        tspan::Tuple{<:Integer, <:Integer};
        z0 = nothing,
        filter_phase::Bool = true,
        yt = nothing,
        rng::Random.AbstractRNG = Random.default_rng()
)
    yt_prepared = _prepare_yt(dyn, yt, filter_phase)
    u0, _ = _dynamics_initial_state(dyn, y0, z0, filter_phase, rng)
    # aggregator here is a structural placeholder; see file header for when the
    # real one binds.
    root_seed = rand(rng, UInt64)
    p = make_step_params(
        dyn; Yt = yt_prepared, filter_phase = filter_phase, root_seed = root_seed)
    step_fn = dyn isa ExtendedDataDynamics ? extended_data_step! :
              dyn isa PhaseDynamics ? phase_step! : simple_data_step!
    return DiscreteProblem(step_fn, u0, tspan, p)
end

# Single Int tspan: treated as horizon `0:tspan`
function SciMLBase.DiscreteProblem(dyn::Dynamics, y0, tspan::Integer; kwargs...)
    DiscreteProblem(dyn, y0, (0, Int(tspan)); kwargs...)
end

## EnsembleProblem extension ##

# Detect "our" DiscreteProblem (p is DelayStepParams) and inject a prob_func
# that regenerates per-trajectory caches.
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
        prob::_DelayDiscreteProblem;
        prob_func = nothing,
        output_func = SciMLBase.DEFAULT_OUTPUT_FUNC,
        reduction = SciMLBase.DEFAULT_REDUCTION,
        u_init = nothing,
        safetycopy = false
)
    # Every spawned trajectory `i` derives its own rng from the same `prob.p.root_seed`
    # (pure function of `(root_seed, i)`, see `_spawn_rng`) — safe even if this prob_func
    # is ever invoked concurrently by a real `EnsembleThreads()` solve.
    pf = isnothing(prob_func) ?
         ((prob_in, i, _repeat) -> remake(prob_in; p = make_step_params_like(prob.p, i))) :
         prob_func
    # Bypass our own method by invoking the SciMLBase fallback signature.
    return invoke(
        EnsembleProblem,
        Tuple{SciMLBase.AbstractDEProblem},
        prob;
        prob_func = pf,
        output_func = output_func,
        reduction = reduction,
        u_init = u_init,
        safetycopy = safetycopy
    )
end

## DynamicalSystem(prob) ##

"""
    DynamicalSystem(prob::DiscreteProblem; aggregator=Mixture(), rng=Random.default_rng()) -> DelayDynamicalSystem

Promote a delay-dynamics `DiscreteProblem` (one whose `p` is a
[`DelayStepParams`](@ref)) into a [`DelayDynamicalSystem`](@ref) for the
DynamicalSystems-style API (`step!`, `trajectory`, `reinit!`, `current_state`).
The aggregator strategy is chosen here, at system-construction time, matching
the DynamicalSystems.jl convention.
"""
function DynamicalSystemsBase.DynamicalSystem(
        prob::_DelayDiscreteProblem;
        aggregator::AbstractAggregator = Mixture(),
        rng::Random.AbstractRNG = Random.default_rng(),
        ensemble::SciMLBase.EnsembleAlgorithm = EnsembleSerial()
)
    dyn = prob.p.dynamics
    # filter_phase is fixed at DiscreteProblem-construction time (it determines
    # u0's shape). It is carried through unchanged here, not re-supplied, unlike
    # aggregator. `p.rng`/`p.root_seed` from `prob.p` are discarded here too, just
    # like `p.cache`/`p.aggregator` already were — this constructor derives its own
    # from its own `rng` kwarg, matching `_build_system`'s single-trajectory case.
    root_seed = rand(rng, UInt64)
    p = make_step_params(dyn; aggregator = aggregator, Yt = prob.p.Yt,
        filter_phase = prob.p.filter_phase, root_seed = root_seed)
    return DelayDynamicalSystem(
        dyn, prob.u0, [copy(prob.u0)], [copy(prob.u0)],
        [p],
        rng, 0, NoICSpec(), _check_ensemble(ensemble)
    )
end

## solve overrides ##

"""
    solve(prob::DiscreteProblem, aggregator=Mixture(), ...; saveat=nothing) -> DiscreteDelaySolution

Single-trajectory solve. `aggregator` is an optional second positional
argument (mirroring `solve(prob, Tsit5())`), choosing the lag-combination
strategy. Returns a [`DiscreteDelaySolution`](@ref).
"""
function SciMLBase.solve(
        prob::_DelayDiscreteProblem, aggregator::AbstractAggregator = Mixture(), args...;
        saveat = nothing, kwargs...
)
    sys = DynamicalSystem(prob; aggregator = aggregator)
    horizon = prob.tspan[2] - prob.tspan[1]
    ens = trajectory(
        sys, horizon;
        trajectories = 1,
        saveat = isnothing(saveat) ? (0:horizon) : saveat
    )
    return DiscreteDelaySolution(getfield(ens, :_y), getfield(ens, :_z), 1, ens.t, ens.idxs)
end

"""
    solve(prob::EnsembleProblem, aggregator=Mixture(), ensemble=EnsembleSerial();
          trajectories=1, saveat=nothing) -> EnsembleDelaySolution

Ensemble solve returning an [`EnsembleDelaySolution`](@ref). Delegates to
`DynamicalSystem` + `trajectory` internally. This bypasses the SciML ODE loop,
for zero solver overhead. `aggregator` is an optional second positional
argument (mirroring `solve(prob, Tsit5())`), choosing the lag-combination
strategy. `ensemble` is the SciML ensemble algorithm: `EnsembleThreads()` spreads each
step's batched GP predictions over Julia threads; results do not depend on it. Start Julia
with threads (`julia -t N`) for it to have an effect, and consider
`BLAS.set_num_threads(1)` so BLAS threads do not compete with them.

`sol.y`, `sol.z`, `sol.t` give clean access to the rollout. `sol[k]` is a
zero-copy [`DelaySolution`](@ref) view of trajectory `k`. `sol.elapsedTime`
reports total wall-clock seconds.
"""
function SciMLBase.solve(
        prob::EnsembleProblem{<:_DelayDiscreteProblem}, aggregator::AbstractAggregator = Mixture(),
        ensemble::SciMLBase.EnsembleAlgorithm = EnsembleSerial();
        trajectories::Int = 1,
        saveat = nothing,
        kwargs...
)
    t0 = time()
    sys = DynamicalSystem(prob.prob; aggregator, ensemble)
    horizon = prob.prob.tspan[2] - prob.prob.tspan[1]
    ens = trajectory(
        sys, horizon;
        trajectories = trajectories,
        saveat = isnothing(saveat) ? (0:horizon) : saveat
    )
    return EnsembleDelaySolution(
        getfield(ens, :_y), getfield(ens, :_z),
        ens.t, ens.idxs, time() - t0, true
    )
end

# `solve(prob_ens, EnsembleThreads())`: the SciML spelling, with the default aggregator
function SciMLBase.solve(prob::EnsembleProblem{<:_DelayDiscreteProblem},
        ensemble::SciMLBase.EnsembleAlgorithm; kwargs...)
    solve(prob, Mixture(), ensemble; kwargs...)
end
