## SciML interop ##
#
# Standard SciML convention: aggregator is chosen at solve-time, as an optional
# second positional argument (mirroring `solve(prob, Tsit5())`):
#
#     prob_disc = DiscreteProblem(dyn, y0, (0, 30))                     # → SciMLBase.DiscreteProblem
#     prob_ens  = EnsembleProblem(prob_disc)                            # → SciMLBase.EnsembleProblem
#     sol       = solve(prob_ens, MomentMatching(); trajectories=100)  # → SciMLBase.EnsembleSolution
#
#     sys       = DynamicalSystem(prob_disc; aggregator=MomentMatching())  # → DelayDynamicalSystem
#     sol       = trajectory(sys, 50; trajectories=200)
#
# `prob_disc.p` carries a `DelayStepParams` with the model, runtime options, and
# per-trajectory scratch buffers. Its `aggregator` at `DiscreteProblem`
# construction time is just a structural placeholder — a `DelayStepParams` must
# have some concrete aggregator to exist. `solve`/`DynamicalSystem(prob)` always
# rebuild it fresh with the caller's real choice before any `step!` runs.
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
    DelayStepParams{D, F, M, C}

Parameters passed to the SciML step function. `dynamics`, `aggregator`, `yt`, and
`filter_phase` are shared (same reference/value) across all trajectories. `cache` is
freshly allocated per trajectory to avoid thread races.

`filter_phase` only affects [`PhaseDynamics`](@ref)'s step function. It is fixed at
`DiscreteProblem`/`DynamicalSystem` construction time. Unlike `aggregator`, it
changes the required state shape, so it cannot be a solve-time override — see
[`PhaseDynamics`](@ref)'s docstring.
"""
struct DelayStepParams{
    D <: Dynamics, F, M <: Union{Nothing, AbstractMatrix}, C <: DelayCache}
    dynamics::D
    aggregator::F
    yt::M
    filter_phase::Bool
    cache::C
end

"""
    make_step_params(dyn; aggregator=MomentMatching(), yt=nothing, filter_phase=true) -> DelayStepParams
"""
function make_step_params(
        dyn::Dynamics; aggregator::AbstractAggregator = MomentMatching(), yt = nothing,
        filter_phase::Bool = true
)
    return DelayStepParams(
        dyn, aggregator, _normalize_yt(yt, eltype(dyn)), filter_phase, _make_cache(dyn))
end

"""
    make_step_params_like(p) -> DelayStepParams

New `DelayStepParams` with the same `dynamics`, `aggregator`, `yt`, and `filter_phase` as
`p` but a fresh `cache`. Used when spawning additional trajectories.
"""
function make_step_params_like(p::DelayStepParams)
    DelayStepParams(p.dynamics, p.aggregator, p.yt, p.filter_phase, _make_cache(p.dynamics))
end

# Every `Dynamics` type now carries a real `.embedding.encoder` (PhaseDynamics
# included), so one method suffices. Unfiltered `phase_step!` simply doesn't use
# `p.cache`.
function _make_cache(dyn::Dynamics)
    F = eltype(dyn)
    z_len = dyn isa ExtendedDataDynamics ?
            length(_vars_extend(dyn.propagator)) + outdim(dyn.embedding.encoder) :
            outdim(dyn.embedding.encoder)
    return DelayCache{F}(make_step_cache(dyn.embedding.encoder), Vector{F}(undef, z_len))
end

## DiscreteProblem ##

"""
    DiscreteProblem(dyn::Dynamics, y0, tspan; z0=nothing, filter_phase=true, yt=nothing)

Build a standard `SciMLBase.DiscreteProblem` for one trajectory of the delay
dynamics. Exactly one of `y0`/`z0` is required, depending on the model and
`filter_phase` — see [`_dynamics_initial_state`](@ref) for the full contract.

In short: `y0` (a real ambient-data history `(I × n)`, or a `StateSpaceSet` in
samples × dims) is required for `DataDynamics`/`ExtendedDataDynamics`, and for
`PhaseDynamics` with `filter_phase=true` (the default). `z0` (a phase-space window
or vector) is required for `PhaseDynamics` with `filter_phase=false` — pass
`y0=nothing` explicitly in that case, e.g.
`DiscreteProblem(dyn, nothing, (0, 5); z0=z0_window)`.

`filter_phase` is fixed here, at construction time, since it changes the required
state shape. It is not a solve-time choice like `aggregator` — see
[`PhaseDynamics`](@ref)'s docstring.

The aggregator strategy is not chosen here. It is a solve-time choice, made via
`solve(prob, aggregator)` or `DynamicalSystem(prob; aggregator=...)`.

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
        yt = nothing
)
    u0, _ = _dynamics_initial_state(dyn, y0, z0, filter_phase)
    # aggregator here is a structural placeholder — solve()/DynamicalSystem(prob)
    # always rebuild `p` fresh with the caller's real choice before stepping.
    p = make_step_params(dyn; yt = yt, filter_phase = filter_phase)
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

function SciMLBase.EnsembleProblem(
        prob::_DelayDiscreteProblem;
        prob_func = nothing,
        output_func = SciMLBase.DEFAULT_OUTPUT_FUNC,
        reduction = SciMLBase.DEFAULT_REDUCTION,
        u_init = nothing,
        safetycopy = false
)
    pf = isnothing(prob_func) ?
         ((prob_in, _i, _repeat) -> remake(prob_in; p = make_step_params_like(prob.p))) :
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
    DynamicalSystem(prob::DiscreteProblem; aggregator=MomentMatching(), rng=Random.default_rng()) -> DelayDynamicalSystem

Promote a delay-dynamics `DiscreteProblem` (one whose `p` is a
[`DelayStepParams`](@ref)) into a [`DelayDynamicalSystem`](@ref) for the
DynamicalSystems-style API (`step!`, `trajectory`, `reinit!`, `current_state`).
The aggregator strategy is chosen here, at system-construction time, matching
the DynamicalSystems.jl convention.
"""
function DynamicalSystemsBase.DynamicalSystem(
        prob::_DelayDiscreteProblem;
        aggregator::AbstractAggregator = MomentMatching(),
        rng::Random.AbstractRNG = Random.default_rng()
)
    dyn = prob.p.dynamics
    # filter_phase is fixed at DiscreteProblem-construction time (it determines
    # u0's shape). It is carried through unchanged here, not re-supplied, unlike
    # aggregator.
    p = make_step_params(dyn; aggregator = aggregator, yt = prob.p.yt,
        filter_phase = prob.p.filter_phase)
    return DelayDynamicalSystem(
        dyn, prob.u0, [copy(prob.u0)], [copy(prob.u0)],
        [p],
        rng, 0, NoICSpec()
    )
end

## solve overrides ##

"""
    solve(prob::DiscreteProblem, aggregator=MomentMatching(), ...; saveat=nothing) -> DiscreteDelaySolution

Single-trajectory solve. `aggregator` is an optional second positional
argument (mirroring `solve(prob, Tsit5())`), choosing the lag-combination
strategy. Returns a [`DiscreteDelaySolution`](@ref).
"""
function SciMLBase.solve(
        prob::_DelayDiscreteProblem, aggregator::AbstractAggregator = MomentMatching(), args...;
        saveat = nothing, kwargs...
)
    sys = DynamicalSystem(prob; aggregator = aggregator)
    horizon = prob.tspan[2] - prob.tspan[1]
    ens = trajectory(
        sys, horizon;
        trajectories = 1,
        saveat = isnothing(saveat) ? (0:horizon) : saveat
    )
    return DiscreteDelaySolution(getfield(ens, :_y), getfield(ens, :_z), 1, ens.t, ens.vars)
end

"""
    solve(prob::EnsembleProblem, aggregator=MomentMatching(), ...; trajectories=1, saveat=nothing) -> EnsembleDelaySolution

Ensemble solve returning an [`EnsembleDelaySolution`](@ref). Delegates to
`DynamicalSystem` + `trajectory` internally. This bypasses the SciML ODE loop,
for zero solver overhead. `aggregator` is an optional second positional
argument (mirroring `solve(prob, Tsit5())`), choosing the lag-combination
strategy.

`sol.y`, `sol.z`, `sol.t` give clean access to the rollout. `sol[k]` is a
zero-copy [`DelaySolution`](@ref) view of trajectory `k`. `sol.elapsedTime`
reports total wall-clock seconds.
"""
function SciMLBase.solve(
        prob::EnsembleProblem{<:_DelayDiscreteProblem}, aggregator::AbstractAggregator = MomentMatching(), args...;
        trajectories::Int = 1,
        saveat = nothing,
        kwargs...
)
    t0 = time()
    sys = DynamicalSystem(prob.prob; aggregator = aggregator)
    horizon = prob.prob.tspan[2] - prob.prob.tspan[1]
    ens = trajectory(
        sys, horizon;
        trajectories = trajectories,
        saveat = isnothing(saveat) ? (0:horizon) : saveat
    )
    return EnsembleDelaySolution(
        getfield(ens, :_y), getfield(ens, :_z),
        ens.t, ens.vars, time() - t0, true
    )
end
