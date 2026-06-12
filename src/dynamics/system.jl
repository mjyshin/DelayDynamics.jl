#==============================#
#= DelayDynamicalSystem      =#
#==============================#
#
# Stateful, mutable wrapper around an immutable `Dynamics` model spec. Carries
# `trajectories` independent stochastic realizations sharing the same model:
#
#     sys  = DynamicalSystem(dynamics, Y)       # 1 trajectory by default
#     sol  = trajectory(sys, horizon; trajectories=200)
#
# Layout of the returned `DelayEnsembleSolution` object:
#
#     sol.y       :: Array{T, 3}              # (n_t, Ny, n_traj) — data trajectories
#     sol.z       :: Array{T, 3}              # (n_t, Nz, n_traj) — phase trajectories
#     sol.t       :: AbstractRange{Int}       # shared time indices (0:horizon by default)
#     sol.vars    :: Vector{Int}              # which original data dims appear in `y`
#     sol[k]                                  # DelaySolution view of sample k
#     length(sol) == trajectories
#
# Conceptually similar to `DynamicalSystemsBase.ParallelDynamicalSystem`, but
# our state per copy is a rolling-buffer `ComponentArray` and each copy gets
# its own stochastic draws (decoded GP samples).
#
# The DynamicalSystems-style interface is implemented:
#
#     current_state(sys)      → NamedTuple (y, z) with Vector{Vector{T}} entries
#     current_state(sys, k)   → NamedTuple (y, z) for trajectory k
#     current_time(sys)       → Int (step counter)
#     initial_state(sys)      → the IC
#     initial_time(sys)       → 0
#     step!(sys[, n])         → advance all trajectories
#     reinit!(sys; …)         → restore to IC; optionally resize trajectories

#=========================#
#= IC resampling specs   =#
#=========================#

# Determines how per-trajectory ICs are (re)built in _build_u_vec / reinit!.

struct NoICSpec end   # deterministic IC — all u0 copies are identical

struct DataICSpec{F, M <: AbstractMatrix{F}, Z <: AbstractMatrix{F}}
    Y0_hist::M          # last n_hist cols of Y0 needed to re-run the encoder
    z0_raw::Z           # P × Δt_max matrix (NaN = use fresh per-trajectory encode)
end

struct PhaseICSpec{F}
    y0_raw::Vector{F}   # original y0 (NaN = resample from decoder per trajectory)
end


"""
    DelayDynamicalSystem

Mutable system carrying one or more independent stochastic realizations of a
[`Dynamics`](@ref). Built directly via [`DynamicalSystem`](@ref) or promoted from
a [`DelayDynamicsProblem`](@ref).

# Fields
- `f`        — the immutable model spec (named `f` following SciML convention)
- `u0`       — canonical IC state (ComponentArray; reference used by `initial_state`)
- `u::Vector`    — current rolling buffers, one per active sample
- `p::Vector`    — per-sample step parameters (caches, aggregator, yt overlay)
- `rng`          — RNG used for stochastic draws
- `t::Int`       — step counter (resets to 0 on `reinit!`)
- `_ic`          — IC resampling spec (`NoICSpec`, `DataICSpec`, or `PhaseICSpec`);
                   when NaN dims are present, each trajectory gets an independent IC draw
"""
mutable struct DelayDynamicalSystem{D <: Dynamics, U, P, I}
    f::D
    u0::U
    u::Vector{U}
    p::Vector{P}
    rng::Random.AbstractRNG
    t::Int
    _ic::I
end

# Number of currently-active samples
Base.length(sys::DelayDynamicalSystem) = length(sys.u)


#=========================#
#= z0 normalization      =#
#=========================#

_z0_to_colmajor(z0::AbstractVector) = reshape(z0, :, 1)
_z0_to_colmajor(z0::AbstractMatrix) = z0
_z0_to_colmajor(z0::StateSpaceSet) = _to_colmajor(z0)

function _normalize_z0(dyn::AbstractDataDynamics{F, Di, P}, z0) where {F, Di, P}
    Δt_max = maximum(dyn.propagator.Δt)
    Z = Matrix{F}(_z0_to_colmajor(z0))
    size(Z, 1) == P || throw(
        DimensionMismatch(
            "z0 has $(size(Z, 1)) rows, expected phase dim P=$P"
        )
    )
    n = size(Z, 2)
    n == 1 && return repeat(Z, 1, Δt_max)
    n ≥ Δt_max || throw(
        DimensionMismatch(
            "z0 has $n time points, need ≥ Δt_max=$Δt_max"
        )
    )
    return Matrix{F}(view(Z, :, (n - Δt_max + 1):n))
end


#=========================#
#= Constructor (direct)  =#
#=========================#

"""
    DynamicalSystem(dynamics::Dynamics, Y; trajectories=1, aggregator=mixture,
                    yt=nothing, rng=Random.default_rng())

Build a stateful [`DelayDynamicalSystem`](@ref) from an immutable model spec
plus IC data. For `DataDynamics`, `Y` is the data history `(I × n_hist)` (or a
`StateSpaceSet` in samples × dims). For `PhaseDynamics`, `Y` is the phase history.

The optional `z0` kwarg pins the phase-space initial condition. It accepts:
- a `StateSpaceSet` or matrix (`P × n`) — the last `Δt_max` time points are used
- a vector of length `P` — broadcast across all `Δt_max` buffer columns (backward compat)

Non-NaN entries override the encoder output; NaN entries (the default) use a fresh
encoder call per trajectory — each trajectory gets an independent IC draw, which matters
when the encoder is stochastic (e.g. ConsensusUMAP, whose `UMAP.transform` has SGD noise).

For `PhaseDynamics`, NaN entries in `y0` are resampled from the decoder independently
for each trajectory.
"""
function DynamicalSystemsBase.DynamicalSystem(
        dyn::AbstractDataDynamics,
        y0::_Input;
        z0 = fill(eltype(dyn)(NaN), size(dyn, 2)),
        trajectories::Int = 1,
        aggregator::Function = mixture,
        yt = nothing,
        rng::Random.AbstractRNG = Random.default_rng(),
    )
    F = eltype(dyn)
    z0_mat = _normalize_z0(dyn, z0)
    Y0 = Matrix{F}(_to_colmajor(y0))
    u0 = build_initial_state(dyn, Y0)
    _apply_z0!(dyn, u0, z0_mat)

    ic = if any(isnan, z0_mat)
        n_hist = (dyn.encoder.d - 1) * dyn.encoder.τ + maximum(dyn.propagator.Δt)
        Y0_hist = Matrix{F}(view(Y0, :, (size(Y0, 2) - n_hist + 1):size(Y0, 2)))
        DataICSpec(Y0_hist, z0_mat)
    else
        NoICSpec()
    end

    return _build_system(dyn, u0, ic, trajectories, aggregator, yt, rng)
end

DynamicalSystemsBase.DynamicalSystem(dyn::AbstractDataDynamics, y0::AbstractVector; kwargs...) =
    DynamicalSystemsBase.DynamicalSystem(dyn, reshape(y0, :, 1); kwargs...)

function DynamicalSystemsBase.DynamicalSystem(
        dyn::PhaseDynamics,
        z0::_Input;
        y0::Union{AbstractVector, Real} = fill(eltype(dyn)(NaN), size(dyn, 2)),
        trajectories::Int = 1,
        aggregator::Function = mixture,
        rng::Random.AbstractRNG = Random.default_rng(),
    )
    F = eltype(dyn)
    y0_raw = y0 isa Real ? F[y0] : Vector{F}(y0)
    Z0 = Matrix{F}(_to_colmajor(z0))
    y0_init = _resolve_phase_y0(dyn, Z0, y0_raw)
    u0 = build_initial_state(dyn, Z0, y0_init)

    ic = any(isnan, y0_raw) ? PhaseICSpec(y0_raw) : NoICSpec()

    return _build_system(dyn, u0, ic, trajectories, aggregator, nothing, rng)
end

function _build_system(dyn, u0, ic, trajectories, agg, yt, rng)
    trajectories ≥ 1 || throw(ArgumentError("trajectories must be ≥ 1, got $trajectories"))
    u_vec = _build_u_vec(ic, u0, dyn, trajectories)
    p_vec = [make_step_params(dyn; aggregator = agg, yt = yt) for _ in 1:trajectories]
    return DelayDynamicalSystem(dyn, u0, u_vec, p_vec, rng, 0, ic)
end

# ── Per-trajectory IC builders ────────────────────────────────────────────────

_build_u_vec(::NoICSpec, u0, ::Any, n) = [copy(u0) for _ in 1:n]

function _build_u_vec(ic::DataICSpec, ::Any, dyn::AbstractDataDynamics, n)
    return [
        begin
                u_k = build_initial_state(dyn, ic.Y0_hist)  # independent encoder call per trajectory
                _apply_z0!(dyn, u_k, ic.z0_raw)              # pin any non-NaN dims
                u_k
            end for _ in 1:n
    ]
end

function _build_u_vec(ic::PhaseICSpec, u0, dyn::PhaseDynamics, n)
    return [
        begin
                u_k = copy(u0)
                y0_k = _resolve_phase_y0(dyn, u0.Z_buf, ic.y0_raw)  # independent decoder sample
                u_k.y_last .= y0_k
                u_k
            end for _ in 1:n
    ]
end

# ── Phase y0 resolver ─────────────────────────────────────────────────────────

function _resolve_phase_y0(dyn::PhaseDynamics, Z, y0)
    F = eltype(dyn)
    if any(isnan, y0)
        resample = findall(isnan, y0)
        z_last = Vector{F}(view(Z, :, size(Z, 2)))
        fd = dyn.decoder(z_last)
        y_sample = only(rand(fd; vars = fd.vars[resample]))
        y0_resolved = Vector{F}(y0)
        y0_resolved[resample] .= y_sample
        return y0_resolved
    else
        return Vector{F}(y0)
    end
end

# Override the phase rows of u0.Z_buf with z0 (P × Δt_max), skipping NaN entries.
# Works for both DataDynamics (all rows are phase) and ExtendedDataDynamics (last P rows are phase).
function _apply_z0!(::AbstractDataDynamics{F, Di, P}, u0, z0::AbstractMatrix{F}) where {F, Di, P}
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


#==========================#
#= Stepping              =#
#==========================#

"""
    step!(sys::DelayDynamicalSystem) -> sys

Advance every currently-active sample by one discrete tick.
"""
_apply_step!(du, u, p, t, ::DataDynamics) = simple_data_step!(du, u, p, t)
_apply_step!(du, u, p, t, ::ExtendedDataDynamics) = extended_data_step!(du, u, p, t)
_apply_step!(du, u, p, t, ::PhaseDynamics) = phase_step!(du, u, p, t)

function step!(sys::DelayDynamicalSystem)
    t_next = sys.t + 1
    @inbounds for k in eachindex(sys.u)
        u_next = copy(sys.u[k])
        _apply_step!(u_next, sys.u[k], sys.p[k], t_next, sys.f)
        sys.u[k] = u_next
    end
    sys.t = t_next
    return sys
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


#==========================#
#= reinit! / get_state   =#
#==========================#

"""
    reinit!(sys::DelayDynamicalSystem; trajectories=length(sys), rng=sys.rng) -> sys

Reset all active trajectories to the IC. Optionally change `trajectories` and
reseed the RNG.
"""
function reinit!(
        sys::DelayDynamicalSystem;
        trajectories::Int = length(sys),
        rng::Random.AbstractRNG = sys.rng,
    )
    trajectories ≥ 1 || throw(ArgumentError("trajectories must be ≥ 1, got $trajectories"))
    sys.u = _build_u_vec(sys._ic, sys.u0, sys.f, trajectories)
    sys.p = [make_step_params_like(sys.p[1]) for _ in 1:trajectories]
    sys.rng = rng
    sys.t = 0
    return sys
end


#==========================================#
#= DynamicalSystem common-interface API  =#
#==========================================#

"""
    current_state(sys::DelayDynamicalSystem) -> NamedTuple

Returns a `NamedTuple` `(y, z)` whose entries are `Vector{Vector{T}}`
laid out across trajectories. Indexing matches the [`DelayEnsembleSolution`](@ref)
convention:

    state = current_state(sys)
    state.z[k]    # trajectory k's current phase point (Vector{T})
    state.y[k]    # trajectory k's current data point  (Vector{T})

Without any `step!(sys)` runs after a `trajectory(sys, h; trajectories=N)`
call, `current_state(sys).z[k]` matches the last saved phase of trajectory
`k` in the returned `DelayEnsembleSolution` object.

The construction is O(trajectories) (one collect per trajectory) — no
quadratic per-trajectory iteration over the full state ensemble.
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

The IC `u0` (a `ComponentArray`). Common across all trajectories.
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

function _state_snapshot(::AbstractDataDynamics{F, Di, P}, u) where {F, Di, P}
    return (
        y = collect(u.Y_buf[:, end]),
        z = collect(u.Z_buf[(end - P + 1):end, end]),
    )
end
function _state_snapshot(::PhaseDynamics, u)
    return (
        y = collect(u.y_last),
        z = collect(u.Z_buf[:, end]),
    )
end


#=================================#
#= DelaySolution                 =#
#=================================#

"""
    DelaySolution{T, Ny, Nz, R}

Per-trajectory zero-copy view into a [`DelayEnsembleSolution`](@ref). Holds shared
references to the parent 3D arrays and a trajectory index — no data is copied.

Returned by `sol[k]` indexing on a `DelayEnsembleSolution`.

# Interface

```julia
s.y             # data trajectory (StateSpaceSet{Ny, T})
s.z             # phase trajectory (StateSpaceSet{Nz, T})
s.t             # time axis
s.u[j]          # vcat(y[j,:], z[j,:]) — for EnsembleAnalysis compat
s(time)         # NamedTuple (y = SVector{Ny,T}, z = SVector{Nz,T}, t = time)
length(s)       # number of time steps
```
"""
struct DelaySolution{T <: AbstractFloat, Ny, Nz, R <: AbstractVector{Int}}
    _y::Array{T, 3}        # shared y array from parent DelayEnsembleSolution
    _z::Array{T, 3}        # shared z array from parent DelayEnsembleSolution
    _i::Int                # trajectory index into dim-3
    t::R
    vars::Vector{Int}
end

function Base.getproperty(s::DelaySolution, name::Symbol)
    if name === :y
        y_arr = getfield(s, :_y)
        i = getfield(s, :_i)
        return StateSpaceSet(@view y_arr[:, :, i])
    elseif name === :z
        z_arr = getfield(s, :_z)
        i = getfield(s, :_i)
        return StateSpaceSet(@view z_arr[:, :, i])
    elseif name === :u
        return DelaySolutionU(s)
    else
        return getfield(s, name)
    end
end
Base.propertynames(::DelaySolution) = (:y, :z, :t, :vars, :u)
Base.length(s::DelaySolution) = length(s.t)

# `s(time)` — single (y, z) point at the given time.
function (s::DelaySolution{T, Ny, Nz, R})(time::Integer) where {T, Ny, Nz, R}
    idx = _time_index(s.t, time)
    y_arr = getfield(s, :_y)
    z_arr = getfield(s, :_z)
    i = getfield(s, :_i)
    yv = SVector{Ny, T}(view(y_arr, idx, :, i))
    zv = SVector{Nz, T}(view(z_arr, idx, :, i))
    return (y = yv, z = zv, t = time)
end


#=================================#
#= DelaySolutionU                =#
#=================================#

"""
    DelaySolutionU — lazy `.u[j]` accessor on [`DelaySolution`](@ref).

`u[j]` returns `vcat(y[j,:], z[j,:])::Vector{T}` (first `Ny` components are `y`,
next `Nz` are `z`) so that `EnsembleAnalysis.EnsembleSummary` receives a plain
numeric vector at each time step.
"""
struct DelaySolutionU{T, Ny, Nz, R}
    sol::DelaySolution{T, Ny, Nz, R}
end

function Base.getindex(u::DelaySolutionU{T, Ny, Nz, R}, j::Int) where {T, Ny, Nz, R}
    s = u.sol
    y_arr = getfield(s, :_y)
    z_arr = getfield(s, :_z)
    i = getfield(s, :_i)
    return vcat(view(y_arr, j, :, i), view(z_arr, j, :, i))
end
Base.length(u::DelaySolutionU) = length(u.sol.t)
Base.iterate(u::DelaySolutionU, state = 1) =
    state > length(u) ? nothing : (u[state], state + 1)


#=================================#
#= DelayEnsembleSolution         =#
#=================================#

"""
    DelayEnsembleSolution{T, Ny, Nz, R}

Collection of independent stochastic realizations from a
[`DelayDynamicalSystem`](@ref). Returned by both `trajectory(sys, h; ...)` and
`solve(EnsembleProblem(...); ...)`.

Storage layout — compact, SciML-style:

- `sol.y::Array{T,3}`  — `(n_t, Ny, n_traj)` data array
- `sol.z::Array{T,3}`  — `(n_t, Nz, n_traj)` phase array
- `sol.t::R`           — shared time indices (default `0:horizon`)
- `sol.vars`           — which original data dims appear in `y`
- `sol.u`              — `Vector{DelaySolution}` per-trajectory views (SciML `.u` field)
- `sol.elapsedTime`    — wall-clock seconds (`solve` measures; `trajectory` reports `0.0`)
- `sol.converged`      — always `true`

# Slicing API

```julia
sol.t                   # times (range)
sol.y                   # 3D data array (n_t × Ny × n_traj)
sol.z                   # 3D phase array

sol[k]                  # k-th trajectory as a DelaySolution (zero-copy view)
sol[k].y                # k-th data trajectory (StateSpaceSet{Ny, T})
sol[k].z                # k-th phase trajectory (StateSpaceSet{Nz, T})
sol[k].u[j]             # vcat(y[j,:], z[j,:]) — for EnsembleAnalysis compat

sol(t)                  # time slice as an EnsembleSlice
sol(t).y                # ensemble data at time t  (Vector{SVector{Ny, T}})
sol(t).z                # ensemble phase at time t (Vector{SVector{Nz, T}})

sol[k](t)               # single point — NamedTuple{(:y, :z, :t)}
sol[k](t).z             # k-th trajectory's phase at time t (SVector{Nz, T})
```

`length(sol)` returns the number of trajectories (mirroring SciML's
`EnsembleSolution`).
"""
struct DelayEnsembleSolution{T <: AbstractFloat, Ny, Nz, R <: AbstractVector{Int}} <:
    SciMLBase.AbstractEnsembleSolution{T, 2, Vector{DelaySolution{T, Ny, Nz, R}}}
    y::Array{T, 3}    # (n_t, Ny, n_traj)
    z::Array{T, 3}    # (n_t, Nz, n_traj)
    t::R
    vars::Vector{Int}
    u::Vector{DelaySolution{T, Ny, Nz, R}}
    elapsedTime::Float64
    converged::Bool

    function DelayEnsembleSolution(
            y::Array{T, 3}, z::Array{T, 3}, t::R, vars::Vector{Int},
            elapsed::Float64 = 0.0, converged::Bool = true,
        ) where {T <: AbstractFloat, R <: AbstractVector{Int}}
        size(y, 1) == size(z, 1) == length(t) || throw(
            DimensionMismatch(
                "y, z, t time dim mismatch: $(size(y, 1)), $(size(z, 1)), $(length(t))"
            )
        )
        size(y, 3) == size(z, 3) || throw(
            DimensionMismatch(
                "y, z trajectory dim mismatch: $(size(y, 3)) vs $(size(z, 3))"
            )
        )
        Ny = size(y, 2)
        Nz = size(z, 2)
        n_traj = size(y, 3)
        u = [DelaySolution{T, Ny, Nz, R}(y, z, k, t, vars) for k in 1:n_traj]
        return new{T, Ny, Nz, R}(y, z, t, vars, u, elapsed, converged)
    end
end

Base.length(sol::DelayEnsembleSolution) = size(sol.y, 3)
Base.eltype(::DelayEnsembleSolution{T}) where {T} = T
Base.iterate(sol::DelayEnsembleSolution, state = 1) =
    state > length(sol) ? nothing : (sol[state], state + 1)
# Override AbstractVectorOfArray's auto-size (which would call size(DelaySolution))
Base.size(sol::DelayEnsembleSolution) = (length(sol.t), length(sol))
Base.size(sol::DelayEnsembleSolution, i::Int) = size(sol)[i]

# Time-index lookup (linear search; the time ranges are tiny in practice)
function _time_index(t_axis::AbstractVector{Int}, time::Integer)
    i = findfirst(==(time), t_axis)
    isnothing(i) && throw(
        ArgumentError(
            "time $time not in saved time axis $(t_axis)"
        )
    )
    return i
end

Base.getindex(sol::DelayEnsembleSolution, k::Int) =
    (1 ≤ k ≤ length(sol) || throw(BoundsError(sol, k)); sol.u[k])


# Time-slice across the ensemble: `sol(time)`
"""
    EnsembleSlice — `sol(time)`. Ensemble of `(y, z)` points across all
    trajectories at a single time.
"""
struct EnsembleSlice{T, Ny, Nz}
    y::Vector{SVector{Ny, T}}
    z::Vector{SVector{Nz, T}}
    t::Int
end

function (sol::DelayEnsembleSolution{T, Ny, Nz, R})(time::Integer) where {T, Ny, Nz, R}
    idx = _time_index(sol.t, time)
    n_traj = length(sol)
    y_vec = [SVector{Ny, T}(view(sol.y, idx, :, k)) for k in 1:n_traj]
    z_vec = [SVector{Nz, T}(view(sol.z, idx, :, k)) for k in 1:n_traj]
    return EnsembleSlice{T, Ny, Nz}(y_vec, z_vec, Int(time))
end


#=======================================#
#= DelayEnsembleStatistic             =#
#=======================================#

"""
    DelayEnsembleStatistic{T, Ny, Nz, R}

A single ensemble-reduced statistic (e.g. mean, median, a quantile) of a
[`DelayEnsembleSolution`](@ref). Returned by `mean(sol)`, `std(sol)`,
`median(sol)`, `quantile(sol, q)` etc.

Shares the same `.y`/`.z`/`.t`/`.vars` interface as [`DelaySolution`](@ref):

```julia
stat.y   # StateSpaceSet{Ny, T} — timeseries for data dimensions
stat.z   # StateSpaceSet{Nz, T} — timeseries for phase dimensions
stat.t   # time axis
stat.vars
```
"""
struct DelayEnsembleStatistic{T <: AbstractFloat, Ny, Nz, R <: AbstractVector{Int}}
    y::StateSpaceSet{Ny, T}
    z::StateSpaceSet{Nz, T}
    t::R
    vars::Vector{Int}
end

_stat_sss(arr3d::AbstractArray{T, 3}, f) where {T} =
    StateSpaceSet(dropdims(f(arr3d; dims = 3), dims = 3))

function Statistics.mean(sol::DelayEnsembleSolution)
    return DelayEnsembleStatistic(
        _stat_sss(sol.y, mean), _stat_sss(sol.z, mean),
        sol.t, sol.vars,
    )
end

function Statistics.std(sol::DelayEnsembleSolution; corrected::Bool = true)
    return DelayEnsembleStatistic(
        _stat_sss(sol.y, (a; dims) -> std(a; dims, corrected)),
        _stat_sss(sol.z, (a; dims) -> std(a; dims, corrected)),
        sol.t, sol.vars,
    )
end

function Statistics.var(sol::DelayEnsembleSolution; corrected::Bool = true)
    return DelayEnsembleStatistic(
        _stat_sss(sol.y, (a; dims) -> var(a; dims, corrected)),
        _stat_sss(sol.z, (a; dims) -> var(a; dims, corrected)),
        sol.t, sol.vars,
    )
end

function Statistics.median(sol::DelayEnsembleSolution)
    return DelayEnsembleStatistic(
        _stat_sss(sol.y, median), _stat_sss(sol.z, median),
        sol.t, sol.vars,
    )
end

function StatsBase.mean_and_std(sol::DelayEnsembleSolution; corrected::Bool = true)
    my, sy = StatsBase.mean_and_std(sol.y, 3; corrected)
    mz, sz = StatsBase.mean_and_std(sol.z, 3; corrected)
    t, vars = sol.t, sol.vars
    return (
        mean = DelayEnsembleStatistic(StateSpaceSet(dropdims(my, dims = 3)), StateSpaceSet(dropdims(mz, dims = 3)), t, vars),
        std = DelayEnsembleStatistic(StateSpaceSet(dropdims(sy, dims = 3)), StateSpaceSet(dropdims(sz, dims = 3)), t, vars),
    )
end

function StatsBase.mean_and_var(sol::DelayEnsembleSolution; corrected::Bool = true)
    my, vy = StatsBase.mean_and_var(sol.y, 3; corrected)
    mz, vz = StatsBase.mean_and_var(sol.z, 3; corrected)
    t, vars = sol.t, sol.vars
    return (
        mean = DelayEnsembleStatistic(StateSpaceSet(dropdims(my, dims = 3)), StateSpaceSet(dropdims(mz, dims = 3)), t, vars),
        var = DelayEnsembleStatistic(StateSpaceSet(dropdims(vy, dims = 3)), StateSpaceSet(dropdims(vz, dims = 3)), t, vars),
    )
end

function Statistics.quantile(sol::DelayEnsembleSolution{T, Ny, Nz}, q::Real) where {T, Ny, Nz}
    n_t = length(sol.t)
    yq = Matrix{T}(undef, n_t, Ny)
    zq = Matrix{T}(undef, n_t, Nz)
    for ti in 1:n_t
        for vi in 1:Ny
            yq[ti, vi] = quantile(view(sol.y, ti, vi, :), q)
        end
        for vi in 1:Nz
            zq[ti, vi] = quantile(view(sol.z, ti, vi, :), q)
        end
    end
    return DelayEnsembleStatistic(StateSpaceSet(yq), StateSpaceSet(zq), sol.t, sol.vars)
end

Statistics.quantile(sol::DelayEnsembleSolution, qs::AbstractVector) =
    [quantile(sol, q) for q in qs]


#=======================================#
#= DelaySummaryStatistics                   =#
#=======================================#

"""
    DelaySummaryStatistics{T, N}

Holds all five standard summary statistics for one component (y or z) of a
[`DelayEnsembleSummary`](@ref). Each field is a `StateSpaceSet{N, T}` with
`n_t` rows (one row per saved time point).

```julia
stat.mean    # StateSpaceSet{N, T}
stat.var
stat.median
stat.qlow    # lower quantile (default q=0.05)
stat.qhigh   # upper quantile (default q=0.95)
stat[i]      # SVector{N, T} mean at time index i
```
"""
struct DelaySummaryStatistics{T <: AbstractFloat, N}
    mean::StateSpaceSet{N, T}
    var::StateSpaceSet{N, T}
    median::StateSpaceSet{N, T}
    qlow::StateSpaceSet{N, T}
    qhigh::StateSpaceSet{N, T}
end

Base.getindex(s::DelaySummaryStatistics, i::Int) = s.mean[i]
Base.length(s::DelaySummaryStatistics) = length(s.mean)


#=======================================#
#= DelayEnsembleSummary               =#
#=======================================#

"""
    DelayEnsembleSummary{T, Ny, Nz, R, Inner}

Full summary of a [`DelayEnsembleSolution`](@ref): mean, variance, median, and
two quantile bands for each of the y and z components, computed directly from the
pre-allocated 3D arrays (one pass each).

Returned by `EnsembleSummary(sol)`.

# Interface

```julia
summ.y.mean        # StateSpaceSet{Ny, T} — mean y at each time step
summ.y.var         # variance
summ.y.median
summ.y.qlow        # lower quantile band (q = quantiles[1], default 0.05)
summ.y.qhigh       # upper quantile band (q = quantiles[2], default 0.95)
summ.z.mean        # same for phase coordinates

summ.t             # time axis
summ.num_monte     # number of trajectories
summ.elapsedTime   # wall-clock seconds (from solve; 0 from trajectory)
summ.converged

# SciML compatibility (flat [y; z] vectors):
summ.u[i]          # mean  Vector{T} of length Ny+Nz at step i
summ.v[i]          # variance
summ._inner        # SciMLBase.EnsembleSummary — pass to plot()
```
"""
struct DelayEnsembleSummary{T <: AbstractFloat, Ny, Nz, R <: AbstractVector{Int}, Inner}
    y::DelaySummaryStatistics{T, Ny}
    z::DelaySummaryStatistics{T, Nz}
    t::R
    num_monte::Int
    elapsedTime::Float64
    converged::Bool
    _inner::Inner    # SciMLBase.EnsembleSummary for Makie / downstream compat
end

function Base.getproperty(s::DelayEnsembleSummary, name::Symbol)
    name ∈ (:u, :v, :med, :qlow, :qhigh) && return getproperty(getfield(s, :_inner), name)
    return getfield(s, name)
end
Base.propertynames(::DelayEnsembleSummary) =
    (:y, :z, :t, :num_monte, :elapsedTime, :converged, :u, :v, :med, :qlow, :qhigh, :_inner)


#=======================================#
#= EnsembleSummary override           =#
#=======================================#

"""
    EnsembleSummary(sol::DelayEnsembleSolution; quantiles=[0.05, 0.95])
        -> DelayEnsembleSummary

Compute a full summary of the ensemble. Statistics for y and z are computed
directly from the pre-allocated 3D arrays (one vectorised pass each), then
wrapped in a [`DelayEnsembleSummary`](@ref) with clean `.y`/`.z` access.

A flat `SciMLBase.EnsembleSummary` is stored in `summ._inner` for Makie
plotting compat (`plot(summ._inner)`).
"""
function SciMLBase.EnsembleSummary(
        sol::DelayEnsembleSolution{T, Ny, Nz, R},
        t = sol.t;
        quantiles::AbstractVector = [0.05, 0.95],
    ) where {T, Ny, Nz, R}
    ql, qh = quantiles[1], quantiles[2]

    # Per-element quantile along the trajectory dim (dim 3) of a 3D array.
    function _qmat(arr3d, q)
        n_t, nd = size(arr3d, 1), size(arr3d, 2)
        out = Matrix{T}(undef, n_t, nd)
        for ti in 1:n_t, vi in 1:nd
            out[ti, vi] = quantile(view(arr3d, ti, vi, :), q)
        end
        return StateSpaceSet(out)
    end

    y = DelaySummaryStatistics{T, Ny}(
        StateSpaceSet(dropdims(mean(sol.y; dims = 3), dims = 3)),
        StateSpaceSet(dropdims(var(sol.y; dims = 3), dims = 3)),
        StateSpaceSet(dropdims(median(sol.y; dims = 3), dims = 3)),
        _qmat(sol.y, ql), _qmat(sol.y, qh),
    )
    z = DelaySummaryStatistics{T, Nz}(
        StateSpaceSet(dropdims(mean(sol.z; dims = 3), dims = 3)),
        StateSpaceSet(dropdims(var(sol.z; dims = 3), dims = 3)),
        StateSpaceSet(dropdims(median(sol.z; dims = 3), dims = 3)),
        _qmat(sol.z, ql), _qmat(sol.z, qh),
    )

    # Build the inner flat EnsembleSummary via SciMLBase.EnsembleAnalysis helpers.
    # This uses the DelaySolutionU.u[i] path (correct but slower than our 3D ops above).
    # It is only stored once for downstream SciML / Makie compat.
    EA = SciMLBase.EnsembleAnalysis
    m_flat, v_flat = EA.timeseries_steps_meanvar(sol)
    med_flat = EA.timeseries_steps_median(sol)
    qlow_flat = EA.timeseries_steps_quantile(sol, ql)
    qhigh_flat = EA.timeseries_steps_quantile(sol, qh)

    inner = SciMLBase.EnsembleSummary{
        T, 2, typeof(sol.t),
        typeof(m_flat), typeof(v_flat), typeof(med_flat),
        typeof(qlow_flat), typeof(qhigh_flat),
    }(
        sol.t, m_flat, v_flat, med_flat, qlow_flat, qhigh_flat,
        length(sol), sol.elapsedTime, sol.converged
    )

    return DelayEnsembleSummary{T, Ny, Nz, R, typeof(inner)}(
        y, z, t, length(sol), sol.elapsedTime, sol.converged, inner,
    )
end


#==========================#
#= trajectory()          =#
#==========================#

"""
    trajectory(sys::DelayDynamicalSystem, horizon::Integer; trajectories=length(sys),
               saveat=0:horizon) -> DelayEnsembleSolution

Roll out `horizon` discrete steps starting from the IC. If `trajectories`
differs from `length(sys)`, the system is reinitialized to that many
independent realizations first.

The returned [`DelayEnsembleSolution`](@ref) includes time index `0` (the IC) by
default, so it has `horizon + 1` time points per trajectory.

This call **mutates** `sys`: after it returns, the system holds the latest
state of every trajectory (so `current_state(sys).z[k]` matches
`sol[k].z[end]`).
"""
function trajectory(
        sys::DelayDynamicalSystem,
        horizon::Integer;
        trajectories::Int = length(sys),
        saveat = 0:horizon,
    )
    horizon ≥ 0 || throw(ArgumentError("horizon must be non-negative, got $horizon"))
    reinit!(sys; trajectories = trajectories)
    return _rollout!(sys, horizon, saveat)
end

# `saveat` is preserved as-passed (kept as `AbstractRange{Int}` when possible).
function _rollout!(
        sys::DelayDynamicalSystem,
        horizon::Integer,
        saveat::AbstractVector{<:Integer},
    )
    return _rollout!(sys, sys.f, horizon, _normalize_saveat(saveat))
end

_normalize_saveat(r::AbstractRange{Int}) = r
_normalize_saveat(v::AbstractVector{<:Integer}) = collect(Int, v)

function _rollout!(
        sys::DelayDynamicalSystem,
        dynamics::AbstractDataDynamics{F, Di, P, Do, K},
        horizon::Integer,
        saveat::AbstractVector{Int},
    ) where {F, Di, P, Do, K}
    n_traj = length(sys)
    n_save = length(saveat)
    saveset = Set(saveat)

    # 3D arrays: (n_t, dim, n_traj)
    y_arr = Array{F, 3}(undef, n_save, Di, n_traj)
    z_arr = Array{F, 3}(undef, n_save, P, n_traj)

    save_idx = 0
    if 0 ∈ saveset
        save_idx += 1
        @inbounds for k in 1:n_traj
            y_arr[save_idx, :, k] .= sys.u[k].Y_buf[:, end]
            z_arr[save_idx, :, k] .= sys.u[k].Z_buf[(end - P + 1):end, end]
        end
    end

    for t in 1:horizon
        step!(sys)
        if t ∈ saveset
            save_idx += 1
            @inbounds for k in 1:n_traj
                y_arr[save_idx, :, k] .= sys.u[k].Y_buf[:, end]
                z_arr[save_idx, :, k] .= sys.u[k].Z_buf[(end - P + 1):end, end]
            end
        end
    end

    return DelayEnsembleSolution(y_arr, z_arr, saveat, collect(1:Di))
end

function _rollout!(
        sys::DelayDynamicalSystem,
        dynamics::PhaseDynamics{F, P, D, K},
        horizon::Integer,
        saveat::AbstractVector{Int},
    ) where {F, P, D, K}
    n_traj = length(sys)
    n_save = length(saveat)
    saveset = Set(saveat)

    y_arr = Array{F, 3}(undef, n_save, D, n_traj)
    z_arr = Array{F, 3}(undef, n_save, P, n_traj)

    save_idx = 0
    if 0 ∈ saveset
        save_idx += 1
        @inbounds for k in 1:n_traj
            y_arr[save_idx, :, k] .= sys.u[k].y_last
            z_arr[save_idx, :, k] .= sys.u[k].Z_buf[(end - P + 1):end, end]
        end
    end

    for t in 1:horizon
        step!(sys)
        if t ∈ saveset
            save_idx += 1
            @inbounds for k in 1:n_traj
                y_arr[save_idx, :, k] .= sys.u[k].y_last
                z_arr[save_idx, :, k] .= sys.u[k].Z_buf[(end - P + 1):end, end]
            end
        end
    end

    return DelayEnsembleSolution(y_arr, z_arr, saveat, collect(dynamics.decoder.vars))
end


#==========================#
#= Promote from problem  =#
#==========================#

function DynamicalSystemsBase.DynamicalSystem(prob)    # ::DelayDynamicsProblem
    dynamics = prob.dynamics
    if dynamics isa AbstractDataDynamics
        return DynamicalSystem(
            dynamics, prob.Y0;
            aggregator = prob.aggregator,
            yt = prob.yt,
            rng = prob.rng
        )
    else
        return DynamicalSystem(
            dynamics, prob.Z0;
            y0 = prob.y0,
            aggregator = prob.aggregator,
            rng = prob.rng
        )
    end
end
