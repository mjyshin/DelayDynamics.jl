#==============================#
#= DelayDynamicalSystem      =#
#==============================#
#
# Stateful, mutable wrapper around an immutable `Dynamics` model spec. Carries
# `trajectories` independent stochastic realizations sharing the same model:
#
#     sys  = DynamicalSystem(dynamics, Y)       # 1 trajectory by default
#     traj = trajectory(sys, horizon; trajectories=100)
#
# Layout of the returned `Trajectories` object:
#
#     traj.y       :: Array{T, 3}              # (n_t, Ny, n_traj) — data trajectories
#     traj.z       :: Array{T, 3}              # (n_t, Nz, n_traj) — phase trajectories
#     traj.t       :: AbstractRange{Int}       # shared time indices (0:horizon by default)
#     traj.vars    :: Vector{Int}              # which original data dims appear in `y`
#     traj[k]                                  # TrajectorySlice view of sample k
#     length(traj) == trajectories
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

struct DataICSpec{F, M<:AbstractMatrix{F}}
    Y0_hist::M          # last n_hist cols of Y0 needed to re-run the encoder
    z0_raw::Vector{F}   # original z0 (NaN = use fresh per-trajectory encode)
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
mutable struct DelayDynamicalSystem{D<:Dynamics, U, P, I}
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
#= Constructor (direct)  =#
#=========================#

"""
    DynamicalSystem(dynamics::Dynamics, Y; trajectories=1, aggregator=mixture,
                    yt=nothing, rng=Random.default_rng())

Build a stateful [`DelayDynamicalSystem`](@ref) from an immutable model spec
plus IC data. For `DataDynamics`, `Y` is the data history `(I × n_hist)` (or a
`StateSpaceSet` in samples × dims). For `PhaseDynamics`, `Y` is the phase history.

The optional `z0` kwarg (vector of length `P = size(dyn, 2)`) pins specific phase
dimensions of the initial state. Non-NaN entries override the encoder output for that
dimension; NaN entries (the default) use a fresh encoder call per trajectory — each
trajectory gets an independent IC draw, which matters when the encoder is stochastic
(e.g. ConsensusUMAP, whose `UMAP.transform` has SGD noise).

For `PhaseDynamics`, NaN entries in `y0` are resampled from the decoder independently
for each trajectory.
"""
function DynamicalSystemsBase.DynamicalSystem(
    dyn::AbstractDataDynamics,
    y0::_Input;
    z0::AbstractVector = fill(eltype(dyn)(NaN), size(dyn, 2)),
    trajectories::Int = 1,
    aggregator::Function = mixture,
    yt = nothing,
    rng::Random.AbstractRNG = Random.default_rng(),
)
    F    = eltype(dyn)
    z0_F = Vector{F}(z0)
    Y0   = Matrix{F}(_to_colmajor(y0))
    u0   = build_initial_state(dyn, Y0)
    _apply_z0!(dyn, u0, z0_F)

    ic = if any(isnan, z0_F)
        n_hist = (dyn.encoder.d - 1) * dyn.encoder.τ + maximum(dyn.propagator.Δt)
        Y0_hist = Matrix{F}(view(Y0, :, size(Y0, 2) - n_hist + 1 : size(Y0, 2)))
        DataICSpec(Y0_hist, z0_F)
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
    F      = eltype(dyn)
    y0_raw = y0 isa Real ? F[y0] : Vector{F}(y0)
    Z0     = Matrix{F}(_to_colmajor(z0))
    y0_init = _resolve_phase_y0(dyn, Z0, y0_raw)
    u0 = build_initial_state(dyn, Z0, y0_init)

    ic = any(isnan, y0_raw) ? PhaseICSpec(y0_raw) : NoICSpec()

    return _build_system(dyn, u0, ic, trajectories, aggregator, nothing, rng)
end

function _build_system(dyn, u0, ic, trajectories, agg, yt, rng)
    trajectories ≥ 1 || throw(ArgumentError("trajectories must be ≥ 1, got $trajectories"))
    u_vec = _build_u_vec(ic, u0, dyn, trajectories)
    p_vec = [make_step_params(dyn; aggregator=agg, yt=yt) for _ ∈ 1:trajectories]
    return DelayDynamicalSystem(dyn, u0, u_vec, p_vec, rng, 0, ic)
end

# ── Per-trajectory IC builders ────────────────────────────────────────────────

_build_u_vec(::NoICSpec, u0, ::Any, n) = [copy(u0) for _ ∈ 1:n]

function _build_u_vec(ic::DataICSpec, ::Any, dyn::AbstractDataDynamics, n)
    [begin
        u_k = build_initial_state(dyn, ic.Y0_hist)  # independent encoder call per trajectory
        _apply_z0!(dyn, u_k, ic.z0_raw)              # pin any non-NaN dims
        u_k
    end for _ ∈ 1:n]
end

function _build_u_vec(ic::PhaseICSpec, u0, dyn::PhaseDynamics, n)
    [begin
        u_k = copy(u0)
        y0_k = _resolve_phase_y0(dyn, u0.Z_buf, ic.y0_raw)  # independent decoder sample
        u_k.y_last .= y0_k
        u_k
    end for _ ∈ 1:n]
end

# ── Phase y0 resolver ─────────────────────────────────────────────────────────

function _resolve_phase_y0(dyn::PhaseDynamics, Z, y0)
    F = eltype(dyn)
    if any(isnan, y0)
        resample  = findall(isnan, y0)
        z_last    = Vector{F}(view(Z, :, size(Z, 2)))
        fd        = dyn.decoder(z_last)
        y_sample  = only(rand(fd; vars = fd.vars[resample]))
        y0_resolved          = Vector{F}(y0)
        y0_resolved[resample] .= y_sample
        return y0_resolved
    else
        return Vector{F}(y0)
    end
end

# Override the phase rows of u0.Z_buf with z0, skipping NaN entries (keep encoder output).
# Works for both DataDynamics (all rows are phase) and ExtendedDataDynamics (last P rows are phase).
function _apply_z0!(::AbstractDataDynamics{F, Di, P}, u0, z0::AbstractVector{F}) where {F, Di, P}
    length(z0) == P || throw(DimensionMismatch(
        "z0 has length $(length(z0)), expected phase dim P = $P"
    ))
    z_rows = @view u0.Z_buf[end-P+1:end, :]
    for i in 1:P
        isnan(z0[i]) && continue
        z_rows[i, :] .= z0[i]
    end
end


#==========================#
#= Stepping              =#
#==========================#

"""
    step!(sys::DelayDynamicalSystem) -> sys

Advance every currently-active sample by one discrete tick.
"""
_apply_step!(du, u, p, t, ::DataDynamics)          = simple_data_step!(du, u, p, t)
_apply_step!(du, u, p, t, ::ExtendedDataDynamics) = extended_data_step!(du, u, p, t)
_apply_step!(du, u, p, t, ::PhaseDynamics)        = phase_step!(du, u, p, t)

function step!(sys::DelayDynamicalSystem)
    t_next = sys.t + 1
    @inbounds for k ∈ eachindex(sys.u)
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
    for _ ∈ 1:n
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
    sys.p = [make_step_params_like(sys.p[1]) for _ ∈ 1:trajectories]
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
laid out across trajectories. Indexing matches the [`Trajectories`](@ref)
convention:

    state = current_state(sys)
    state.z[k]    # trajectory k's current phase point (Vector{T})
    state.y[k]    # trajectory k's current data point  (Vector{T})

Without any `step!(sys)` runs after a `trajectory(sys, h; trajectories=N)`
call, `current_state(sys).z[k]` matches the last saved phase of trajectory
`k` in the returned `Trajectories` object.

The construction is O(trajectories) (one collect per trajectory) — no
quadratic per-trajectory iteration over the full state ensemble.
"""
function current_state(sys::DelayDynamicalSystem)
    n = length(sys)
    y_vec = Vector{Vector{eltype_of(sys.f)}}(undef, n)
    z_vec = Vector{Vector{eltype_of(sys.f)}}(undef, n)
    @inbounds for k ∈ 1:n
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
    return (y = collect(u.Y_buf[:, end]),
            z = collect(u.Z_buf[end-P+1:end, end]))
end
function _state_snapshot(::PhaseDynamics, u)
    return (y = collect(u.y_last),
            z = collect(u.Z_buf[:, end]))
end


#==========================#
#= Trajectories type      =#
#==========================#

"""
    Trajectories{T, Ny, Nz, R}

Collection of independent stochastic realizations from a
[`DelayDynamicalSystem`](@ref). Storage layout — compact, SciML-style:

- `traj.y::Array{T, 3}`  — `(n_t, Ny, n_traj)` data array
- `traj.z::Array{T, 3}`  — `(n_t, Nz, n_traj)` phase array
- `traj.t::R`            — shared time indices (default `0:horizon`)
- `traj.vars::Vector{Int}` — which original data dims appear in `y`

# Slicing API

```julia
traj.t                  # times (range)
traj.y                  # 3D data array (n_t × Ny × n_traj)
traj.z                  # 3D phase array

traj[i]                 # i-th sample as a TrajectorySlice
traj[i].y               # i-th sample's data trajectory (StateSpaceSet{Ny, T})
traj[i].z               # i-th sample's phase trajectory (StateSpaceSet{Nz, T})

traj(t)                 # time slice as an EnsembleSlice
traj(t).y               # ensemble data at time t  (Vector{SVector{Ny, T}})
traj(t).z               # ensemble phase at time t (Vector{SVector{Nz, T}})

traj[i](t)              # single point — NamedTuple{(:y, :z, :t)}
traj[i](t).z            # i-th sample's phase at time t (SVector{Nz, T})
```

`length(traj)` returns the number of trajectories (mirroring SciML's
`EnsembleSolution`).
"""
struct Trajectories{T<:AbstractFloat, Ny, Nz, R<:AbstractVector{Int}}
    y::Array{T, 3}    # (n_t, Ny, n_traj)
    z::Array{T, 3}    # (n_t, Nz, n_traj)
    t::R
    vars::Vector{Int}

    function Trajectories(
        y::Array{T, 3}, z::Array{T, 3}, t::R, vars::Vector{Int},
    ) where {T<:AbstractFloat, R<:AbstractVector{Int}}
        size(y, 1) == size(z, 1) == length(t) || throw(DimensionMismatch(
            "y, z, t time dim mismatch: $(size(y, 1)), $(size(z, 1)), $(length(t))"
        ))
        size(y, 3) == size(z, 3) || throw(DimensionMismatch(
            "y, z trajectory dim mismatch: $(size(y, 3)) vs $(size(z, 3))"
        ))
        Ny = size(y, 2); Nz = size(z, 2)
        new{T, Ny, Nz, R}(y, z, t, vars)
    end
end

Base.length(traj::Trajectories)             = size(traj.y, 3)
Base.eltype(::Trajectories{T}) where {T}    = T
Base.iterate(traj::Trajectories, state=1)   =
    state > length(traj) ? nothing : (traj[state], state + 1)

# Time-index lookup (linear search; the time ranges are tiny in practice)
function _time_index(t_axis::AbstractVector{Int}, time::Integer)
    i = findfirst(==(time), t_axis)
    isnothing(i) && throw(ArgumentError(
        "time $time not in saved time axis $(t_axis)"
    ))
    return i
end


# Per-trajectory slice: `traj[i]`
"""
    TrajectorySlice — `traj[i]`. Single sample's `y`, `z`, `t`. Call with
    `(time)` to drill in to a single point.
"""
struct TrajectorySlice{T, Ny, Nz, R}
    parent::Trajectories{T, Ny, Nz, R}
    i::Int
end

function Base.getproperty(s::TrajectorySlice, name::Symbol)
    if name === :y
        p = getfield(s, :parent)
        return StateSpaceSet(@view p.y[:, :, getfield(s, :i)])
    elseif name === :z
        p = getfield(s, :parent)
        return StateSpaceSet(@view p.z[:, :, getfield(s, :i)])
    elseif name === :t
        return getfield(s, :parent).t
    elseif name === :vars
        return getfield(s, :parent).vars
    else
        return getfield(s, name)
    end
end
Base.propertynames(::TrajectorySlice) = (:y, :z, :t, :vars)

# `traj[i](time)` — single (y, z) point for sample i at the given time.
function (s::TrajectorySlice{T, Ny, Nz})(time::Integer) where {T, Ny, Nz}
    p   = getfield(s, :parent)
    i   = getfield(s, :i)
    idx = _time_index(p.t, time)
    yv  = SVector{Ny, T}(view(p.y, idx, :, i))
    zv  = SVector{Nz, T}(view(p.z, idx, :, i))
    return (y = yv, z = zv, t = time)
end

Base.getindex(traj::Trajectories, i::Int) =
    (1 ≤ i ≤ length(traj) || throw(BoundsError(traj, i)); TrajectorySlice(traj, i))


# Time-slice across the ensemble: `traj(time)`
"""
    EnsembleSlice — `traj(time)`. Ensemble of `(y, z)` points across all
    trajectories at a single time.
"""
struct EnsembleSlice{T, Ny, Nz}
    y::Vector{SVector{Ny, T}}
    z::Vector{SVector{Nz, T}}
    t::Int
end

function (traj::Trajectories{T, Ny, Nz})(time::Integer) where {T, Ny, Nz}
    idx    = _time_index(traj.t, time)
    n_traj = length(traj)
    yvec = [SVector{Ny, T}(view(traj.y, idx, :, k)) for k ∈ 1:n_traj]
    zvec = [SVector{Nz, T}(view(traj.z, idx, :, k)) for k ∈ 1:n_traj]
    return EnsembleSlice{T, Ny, Nz}(yvec, zvec, Int(time))
end


#==============================#
#= TrajectoryStat            =#
#==============================#

"""
    TrajectoryStat — result of reducing `Trajectories` along the ensemble dimension.

Shares the `.y`, `.z`, `.t`, `.vars` interface of `TrajectorySlice`, so downstream
code can treat statistics and individual samples uniformly.
"""
struct TrajectoryStat{T, Ny, Nz, R}
    y::StateSpaceSet{Ny, T}
    z::StateSpaceSet{Nz, T}
    t::R
    vars::Vector{Int}
end

# Reduce ensemble dim-3 with f, return StateSpaceSet.
_stat_sss(arr3d::AbstractArray{T,3}, f) where {T} =
    StateSpaceSet(dropdims(f(arr3d, dims=3), dims=3))

function Statistics.mean(traj::Trajectories)
    TrajectoryStat(
        _stat_sss(traj.y, mean), _stat_sss(traj.z, mean),
        traj.t, traj.vars,
    )
end

function Statistics.std(traj::Trajectories; corrected::Bool=true)
    f = (a; dims) -> std(a; dims, corrected)
    TrajectoryStat(
        _stat_sss(traj.y, f), _stat_sss(traj.z, f),
        traj.t, traj.vars,
    )
end

function Statistics.var(traj::Trajectories; corrected::Bool=true)
    f = (a; dims) -> var(a; dims, corrected)
    TrajectoryStat(
        _stat_sss(traj.y, f), _stat_sss(traj.z, f),
        traj.t, traj.vars,
    )
end

function Statistics.median(traj::Trajectories)
    TrajectoryStat(
        _stat_sss(traj.y, median), _stat_sss(traj.z, median),
        traj.t, traj.vars,
    )
end

# One-pass joint computation via StatsBase.mean_and_std / mean_and_var.
function StatsBase.mean_and_std(traj::Trajectories; corrected::Bool=true)
    my, sy = StatsBase.mean_and_std(traj.y, 3; corrected)
    mz, sz = StatsBase.mean_and_std(traj.z, 3; corrected)
    t, vars = traj.t, traj.vars
    (
        mean = TrajectoryStat(StateSpaceSet(dropdims(my, dims=3)), StateSpaceSet(dropdims(mz, dims=3)), t, vars),
        std  = TrajectoryStat(StateSpaceSet(dropdims(sy, dims=3)), StateSpaceSet(dropdims(sz, dims=3)), t, vars),
    )
end

function StatsBase.mean_and_var(traj::Trajectories; corrected::Bool=true)
    my, vy = StatsBase.mean_and_var(traj.y, 3; corrected)
    mz, vz = StatsBase.mean_and_var(traj.z, 3; corrected)
    t, vars = traj.t, traj.vars
    (
        mean = TrajectoryStat(StateSpaceSet(dropdims(my, dims=3)), StateSpaceSet(dropdims(mz, dims=3)), t, vars),
        var  = TrajectoryStat(StateSpaceSet(dropdims(vy, dims=3)), StateSpaceSet(dropdims(vz, dims=3)), t, vars),
    )
end

function Statistics.quantile(traj::Trajectories{T, Ny, Nz}, q::Real) where {T, Ny, Nz}
    n_t = length(traj.t)
    yq  = Matrix{T}(undef, n_t, Ny)
    zq  = Matrix{T}(undef, n_t, Nz)
    for ti in 1:n_t
        for v in 1:Ny
            vals = filter(!isnan, view(traj.y, ti, v, :))
            yq[ti, v] = isempty(vals) ? T(NaN) : quantile(vals, q)
        end
        for v in 1:Nz
            vals = filter(!isnan, view(traj.z, ti, v, :))
            zq[ti, v] = isempty(vals) ? T(NaN) : quantile(vals, q)
        end
    end
    TrajectoryStat(StateSpaceSet(yq), StateSpaceSet(zq), traj.t, traj.vars)
end

Statistics.quantile(traj::Trajectories, qs::AbstractVector) =
    [quantile(traj, q) for q in qs]


#==========================#
#= trajectory()          =#
#==========================#

"""
    trajectory(sys::DelayDynamicalSystem, horizon::Integer; trajectories=length(sys),
               saveat=0:horizon) -> Trajectories

Roll out `horizon` discrete steps starting from the IC. If `trajectories`
differs from `length(sys)`, the system is reinitialized to that many
independent realizations first.

The returned [`Trajectories`](@ref) includes time index `0` (the IC) by
default, so it has `horizon + 1` time points per trajectory.

This call **mutates** `sys`: after it returns, the system holds the latest
state of every trajectory (so `current_state(sys).z[k]` matches
`traj[k].z[end]`).
"""
function trajectory(
    sys::DelayDynamicalSystem,
    horizon::Integer;
    trajectories::Int = length(sys),
    saveat = 0:horizon,
)
    horizon ≥ 0 || throw(ArgumentError("horizon must be non-negative, got $horizon"))
    reinit!(sys; trajectories=trajectories)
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
    n_traj   = length(sys)
    n_save   = length(saveat)
    saveset  = Set(saveat)

    # 3D arrays: (n_t, dim, n_traj)
    y_arr = Array{F, 3}(undef, n_save, Di, n_traj)
    z_arr = Array{F, 3}(undef, n_save, P, n_traj)

    save_idx = 0
    if 0 ∈ saveset
        save_idx += 1
        @inbounds for k ∈ 1:n_traj
            y_arr[save_idx, :, k] .= sys.u[k].Y_buf[:, end]
            z_arr[save_idx, :, k] .= sys.u[k].Z_buf[end-P+1:end, end]
        end
    end

    for t ∈ 1:horizon
        step!(sys)
        if t ∈ saveset
            save_idx += 1
            @inbounds for k ∈ 1:n_traj
                y_arr[save_idx, :, k] .= sys.u[k].Y_buf[:, end]
                z_arr[save_idx, :, k] .= sys.u[k].Z_buf[end-P+1:end, end]
            end
        end
    end

    return Trajectories(y_arr, z_arr, saveat, collect(1:Di))
end

function _rollout!(
    sys::DelayDynamicalSystem,
    dynamics::PhaseDynamics{F, P, D, K},
    horizon::Integer,
    saveat::AbstractVector{Int},
) where {F, P, D, K}
    n_traj   = length(sys)
    n_save   = length(saveat)
    saveset  = Set(saveat)

    y_arr = Array{F, 3}(undef, n_save, D, n_traj)
    z_arr = Array{F, 3}(undef, n_save, P, n_traj)

    save_idx = 0
    if 0 ∈ saveset
        save_idx += 1
        @inbounds for k ∈ 1:n_traj
            y_arr[save_idx, :, k] .= sys.u[k].y_last
            z_arr[save_idx, :, k] .= sys.u[k].Z_buf[end-P+1:end, end]
        end
    end

    for t ∈ 1:horizon
        step!(sys)
        if t ∈ saveset
            save_idx += 1
            @inbounds for k ∈ 1:n_traj
                y_arr[save_idx, :, k] .= sys.u[k].y_last
                z_arr[save_idx, :, k] .= sys.u[k].Z_buf[end-P+1:end, end]
            end
        end
    end

    return Trajectories(y_arr, z_arr, saveat, collect(dynamics.decoder.vars))
end


#==========================#
#= Promote from problem  =#
#==========================#

function DynamicalSystemsBase.DynamicalSystem(prob)    # ::DelayDynamicsProblem
    dynamics = prob.dynamics
    if dynamics isa AbstractDataDynamics
        return DynamicalSystem(dynamics, prob.Y0;
                               aggregator=prob.aggregator,
                               yt=prob.yt,
                               rng=prob.rng)
    else
        return DynamicalSystem(dynamics, prob.Z0;
                               y0=prob.y0,
                               aggregator=prob.aggregator,
                               rng=prob.rng)
    end
end
