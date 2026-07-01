## SciML interop ##
#
# Standard SciML convention: aggregator is chosen at solve-time, as an optional
# second positional argument (mirroring `solve(prob, Tsit5())`):
#
#     prob_disc = DiscreteProblem(dyn, y0, (0, 30))                     # → SciMLBase.DiscreteProblem
#     prob_ens  = EnsembleProblem(prob_disc)                            # → SciMLBase.EnsembleProblem
#     sol       = solve(prob_ens, GaussianMixtureModel(); trajectories=100)  # → SciMLBase.EnsembleSolution
#
#     sys       = DynamicalSystem(prob_disc; aggregator=GaussianMixtureModel())  # → DelayDynamicalSystem
#     sol       = trajectory(sys, 50; trajectories=200)
#
# `prob_disc.p` carries a `DelayStepParams` with the model, runtime options, and
# per-trajectory scratch buffers — its `aggregator` at `DiscreteProblem`
# construction time is just a structural placeholder (a `DelayStepParams` must
# have some concrete aggregator to exist); `solve`/`DynamicalSystem(prob)` always
# rebuild it fresh with the caller's real choice before any `step!` runs.
# `EnsembleProblem(...)` injects a `prob_func` that regenerates the cache per
# trajectory (thread-safety).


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

Parameters passed to the SciML step function. `dynamics`, `aggregator`, and
`data` are shared (same reference) across all trajectories; `cache` is freshly
allocated per trajectory to avoid thread races.
"""
struct DelayStepParams{D <: Dynamics, F, M <: Union{Nothing, AbstractMatrix}, C <: DelayCache}
    dynamics::D
    aggregator::F
    yt::M
    cache::C
end

"""
    make_step_params(dyn; aggregator=GaussianMixtureModel(), yt=nothing) -> DelayStepParams
"""
function make_step_params(dyn::Dynamics; aggregator::AbstractAggregator = GaussianMixtureModel(), yt = nothing)
    return DelayStepParams(dyn, aggregator, _normalize_yt(yt, eltype(dyn)), _make_cache(dyn))
end

"""
    make_step_params_like(p) -> DelayStepParams

New `DelayStepParams` with the same `dynamics`, `aggregator`, and `yt` as `p`
but a fresh `cache`. Used when spawning additional trajectories.
"""
make_step_params_like(p::DelayStepParams) =
    DelayStepParams(p.dynamics, p.aggregator, p.yt, _make_cache(p.dynamics))

function _make_cache(dyn::AbstractDataDynamics)
    F = eltype(dyn)
    z_len = dyn isa ExtendedDataDynamics ? indim(dyn.encoder) + outdim(dyn.encoder) :
        outdim(dyn.encoder)
    return DelayCache{F}(make_step_cache(dyn.encoder), Vector{F}(undef, z_len))
end
function _make_cache(dyn::PhaseDynamics)
    F = eltype(dyn)
    P = outdim(dyn.decoder)
    return DelayCache{F}(
        EncoderCache{F}(
            Matrix{F}(undef, 0, 0),
            Matrix{F}(undef, 0, 0),
            Matrix{F}(undef, 0, 0),
            Matrix{F}(undef, 0, 0),
            Vector{F}(undef, 0),
            Vector{F}(undef, 0)
        ),
        Vector{F}(undef, P)
    )
end


## DiscreteProblem ##

"""
    DiscreteProblem(dyn::Dynamics, y0, tspan; yt=nothing) -> DiscreteProblem

Build a standard `SciMLBase.DiscreteProblem` for one trajectory of the delay
dynamics. `y0` is the IC: data history `(I × n)` for `DataDynamics` (or a
`StateSpaceSet` in samples × dims), phase history `(P × n)` for
`PhaseDynamics`.

The aggregator strategy is not chosen here — it's a solve-time choice, made via
`solve(prob, aggregator)` or `DynamicalSystem(prob; aggregator=...)`.

Returned object is a plain `SciMLBase.DiscreteProblem`; wrap with
`EnsembleProblem(prob_disc)` to run ensembles, or promote to
`DynamicalSystem(prob_disc)` for the DynamicalSystems-style API.
"""
function SciMLBase.DiscreteProblem(
        dyn::AbstractDataDynamics,
        y0::_Input,
        tspan::Tuple{<:Integer, <:Integer};
        z0 = fill(eltype(dyn)(NaN), size(dyn, 2)),
        yt = nothing,
    )
    F = eltype(dyn)
    Y0 = Matrix{F}(_to_colmajor(y0))
    u0 = build_initial_state(dyn, Y0)
    _apply_z0!(dyn, u0, _normalize_z0(dyn, z0))
    # aggregator here is a structural placeholder — solve()/DynamicalSystem(prob)
    # always rebuild `p` fresh with the caller's real choice before stepping.
    p = make_step_params(dyn; yt = yt)
    step_fn = dyn isa ExtendedDataDynamics ? extended_data_step! : simple_data_step!
    return DiscreteProblem(step_fn, u0, tspan, p)
end

function SciMLBase.DiscreteProblem(
        dyn::PhaseDynamics,
        z0::_Input,
        tspan::Tuple{<:Integer, <:Integer};
        y0::AbstractVector = fill(eltype(dyn)(NaN), size(dyn, 2)),
    )
    F = eltype(dyn)
    Z0 = Matrix{F}(_to_colmajor(z0))
    y0_init = _resolve_phase_y0(dyn, Z0, y0)
    u0 = build_initial_state(dyn, Z0, y0_init)
    # aggregator here is a structural placeholder — see comment above.
    p = make_step_params(dyn)
    return DiscreteProblem(phase_step!, u0, tspan, p)
end

# Single Int tspan: treated as horizon `0:tspan`
SciMLBase.DiscreteProblem(dyn::Dynamics, y0, tspan::Integer; kwargs...) =
    DiscreteProblem(dyn, y0, (0, Int(tspan)); kwargs...)


## EnsembleProblem extension ##

# Detect "our" DiscreteProblem (p is DelayStepParams) and inject a prob_func
# that regenerates per-trajectory caches.
const _DelayDiscreteProblem = SciMLBase.DiscreteProblem{
    <:Any, <:Any, <:Any, <:DelayStepParams,
}

function SciMLBase.EnsembleProblem(
        prob::_DelayDiscreteProblem;
        prob_func = nothing,
        output_func = SciMLBase.DEFAULT_OUTPUT_FUNC,
        reduction = SciMLBase.DEFAULT_REDUCTION,
        u_init = nothing,
        safetycopy = false,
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
    DynamicalSystem(prob::DiscreteProblem; aggregator=GaussianMixtureModel(), rng=Random.default_rng()) -> DelayDynamicalSystem

Promote a delay-dynamics `DiscreteProblem` (one whose `p` is a
[`DelayStepParams`](@ref)) into a [`DelayDynamicalSystem`](@ref) for the
DynamicalSystems-style API (`step!`, `trajectory`, `reinit!`, `current_state`).
The aggregator strategy is chosen here, at system-construction time, matching
the DynamicalSystems.jl convention.
"""
function DynamicalSystemsBase.DynamicalSystem(
        prob::_DelayDiscreteProblem;
        aggregator::AbstractAggregator = GaussianMixtureModel(),
        rng::Random.AbstractRNG = Random.default_rng()
    )
    dyn = prob.p.dynamics
    p = make_step_params(dyn; aggregator = aggregator, yt = prob.p.yt)
    return DelayDynamicalSystem(
        dyn, prob.u0, [copy(prob.u0)],
        [p],
        rng, 0, NoICSpec()
    )
end


## solve overrides ##

"""
    solve(prob::DiscreteProblem, aggregator=GaussianMixtureModel(), ...; saveat=nothing) -> DiscreteDelaySolution

Single-trajectory solve. `aggregator` is an optional second positional
argument (mirroring `solve(prob, Tsit5())`), choosing the lag-combination
strategy. Returns a [`DiscreteDelaySolution`](@ref).
"""
function SciMLBase.solve(
        prob::_DelayDiscreteProblem, aggregator::AbstractAggregator = GaussianMixtureModel(), args...;
        saveat = nothing, kwargs...
    )
    sys = DynamicalSystem(prob; aggregator = aggregator)
    horizon = prob.tspan[2] - prob.tspan[1]
    ens = trajectory(
        sys, horizon;
        trajectories = 1,
        saveat = isnothing(saveat) ? (0:horizon) : saveat,
    )
    return DiscreteDelaySolution(getfield(ens, :_y), getfield(ens, :_z), 1, ens.t, ens.vars)
end

"""
    solve(prob::EnsembleProblem, aggregator=GaussianMixtureModel(), ...; trajectories=1, saveat=nothing) -> EnsembleDelaySolution

Ensemble solve returning an [`EnsembleDelaySolution`](@ref). Delegates to
`DynamicalSystem` + `trajectory` internally — bypasses the SciML ODE loop
for zero solver overhead. `aggregator` is an optional second positional
argument (mirroring `solve(prob, Tsit5())`), choosing the lag-combination
strategy.

`sol.y`, `sol.z`, `sol.t` give clean access to the rollout. `sol[k]` is a
zero-copy [`DelaySolution`](@ref) view of trajectory `k`. `sol.elapsedTime`
reports total wall-clock seconds.
"""
function SciMLBase.solve(
        prob::EnsembleProblem{<:_DelayDiscreteProblem}, aggregator::AbstractAggregator = GaussianMixtureModel(), args...;
        trajectories::Int = 1,
        saveat = nothing,
        kwargs...,
    )
    t0 = time()
    sys = DynamicalSystem(prob.prob; aggregator = aggregator)
    horizon = prob.prob.tspan[2] - prob.prob.tspan[1]
    ens = trajectory(
        sys, horizon;
        trajectories = trajectories,
        saveat = isnothing(saveat) ? (0:horizon) : saveat,
    )
    return EnsembleDelaySolution(
        getfield(ens, :_y), getfield(ens, :_z),
        ens.t, ens.vars, time() - t0, true,
    )
end
