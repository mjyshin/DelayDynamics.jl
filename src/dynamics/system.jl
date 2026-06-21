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
# Layout of the returned `EnsembleDelaySolution` object:
#
#     sol.y       :: EnsembleDataSolution{T,D}    # (D, n_t, n_traj) — data trajectories
#     sol.z       :: EnsemblePhaseSolution{T,P}   # (P, n_t, n_traj) — phase trajectories
#     sol.t       :: AbstractRange{Int}            # shared time indices (0:horizon by default)
#     sol.vars    :: Vector{Int}                   # which original data dims appear in `y`
#     sol[k]                                       # DelaySolution view of sample k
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
laid out across trajectories. Indexing matches the [`EnsembleDelaySolution`](@ref)
convention:

    state = current_state(sys)
    state.z[k]    # trajectory k's current phase point (Vector{T})
    state.y[k]    # trajectory k's current data point  (Vector{T})

Without any `step!(sys)` runs after a `trajectory(sys, h; trajectories=N)`
call, `current_state(sys).z[k]` matches the last saved phase of trajectory
`k` in the returned `EnsembleDelaySolution` object.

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
#= Abstract solution base types  =#
#=================================#

"""
    DelaySolution

Abstract base for single-trajectory (`DiscreteDelaySolution`) and ensemble
(`EnsembleDelaySolution`) delay dynamics solutions.
"""
abstract type DelaySolution end

"""
    DataSolution

Abstract base for single-trajectory (`DiscreteDataSolution`) and ensemble
(`EnsembleDataSolution`) data component solutions.
"""
abstract type DataSolution end

"""
    PhaseSolution

Abstract base for single-trajectory (`DiscretePhaseSolution`) and ensemble
(`EnsemblePhaseSolution`) phase component solutions.
"""
abstract type PhaseSolution end


#=================================#
#= Discrete component solutions  =#
#=================================#

"""
    DiscreteDataSolution{T, D, R}

Single-trajectory view of the data component (`y`) from a [`DiscreteDelaySolution`](@ref).
Wraps the shared 3D backing array — no data is copied.

```julia
s(5)       # SVector{D,T} at t=5  (floor-rounds for non-integer t)
s(2:8)     # DiscreteDataSolution view for time subset (zero-copy for integer ranges)
Matrix(s)  # (D × n_t) matrix — dims × time
StateSpaceSet(s)  # (n_t × D) StateSpaceSet
```
"""
struct DiscreteDataSolution{T <: AbstractFloat, D, R <: AbstractVector} <: DataSolution
    _data::AbstractArray{T, 3}   # (D × n_t × n_traj), shared with parent
    _i::Int                      # trajectory index into dim-3
    t::R
end

Base.length(s::DiscreteDataSolution) = length(s.t)
DynamicalSystemsBase.dimension(::DiscreteDataSolution{T, D, R}) where {T, D, R} = D

function (s::DiscreteDataSolution{T, D, R})(t::Integer) where {T, D, R}
    idx = _time_index(s.t, t)
    SVector{D, T}(view(getfield(s, :_data), :, idx, getfield(s, :_i)))
end
(s::DiscreteDataSolution{T, D, R})(t::Real) where {T, D, R} = s(floor(Int, t))

function (s::DiscreteDataSolution{T, D, R})(ts::AbstractRange{<:Integer}) where {T, D, R}
    idxs = _time_indices(s.t, ts)
    i = getfield(s, :_i)
    DiscreteDataSolution{T, D, typeof(ts)}(@view(getfield(s, :_data)[:, idxs, i:i]), 1, ts)
end
function (s::DiscreteDataSolution{T, D, R})(ts::AbstractRange) where {T, D, R}
    idxs = _time_indices(s.t, ts)
    i = getfield(s, :_i)
    data = getfield(s, :_data)
    DiscreteDataSolution{T, D, typeof(ts)}(reshape(data[:, idxs, i], D, length(idxs), 1), 1, ts)
end

function Base.Matrix(s::DiscreteDataSolution{T, D, R}) where {T, D, R}
    data = getfield(s, :_data)
    i = getfield(s, :_i)
    return Matrix{T}(@view data[:, :, i])   # (D × n_t)
end

function Base.getproperty(s::DiscreteDataSolution{T, D, R}, name::Symbol) where {T, D, R}
    name === :u && return StateSpaceSet(permutedims(Matrix(s), (2, 1)))
    return getfield(s, name)
end
Base.propertynames(::DiscreteDataSolution) = (:u, :t)

# Integer index: s[i] → SVector at the i-th saved time step (1-based); s[end] works
function Base.getindex(s::DiscreteDataSolution{T, D, R}, i::Int) where {T, D, R}
    data = getfield(s, :_data)
    1 ≤ i ≤ size(data, 2) || throw(BoundsError(s, i))
    SVector{D, T}(view(data, :, i, getfield(s, :_i)))
end
Base.lastindex(s::DiscreteDataSolution) = size(getfield(s, :_data), 2)

DynamicalSystemsBase.StateSpaceSet(s::DiscreteDataSolution) = s.u


"""
    DiscretePhaseSolution{T, P, R}

Single-trajectory view of the phase component (`z`) from a [`DiscreteDelaySolution`](@ref).

```julia
s(5)       # SVector{P,T} at t=5  (floor-rounds for non-integer t)
s(2:8)     # DiscretePhaseSolution view for time subset
Matrix(s)  # (P × n_t) matrix — dims × time
```
"""
struct DiscretePhaseSolution{T <: AbstractFloat, P, R <: AbstractVector} <: PhaseSolution
    _data::AbstractArray{T, 3}
    _i::Int
    t::R
end

Base.length(s::DiscretePhaseSolution) = length(s.t)
DynamicalSystemsBase.dimension(::DiscretePhaseSolution{T, P, R}) where {T, P, R} = P

function (s::DiscretePhaseSolution{T, P, R})(t::Integer) where {T, P, R}
    idx = _time_index(s.t, t)
    SVector{P, T}(view(getfield(s, :_data), :, idx, getfield(s, :_i)))
end
(s::DiscretePhaseSolution{T, P, R})(t::Real) where {T, P, R} = s(floor(Int, t))

function (s::DiscretePhaseSolution{T, P, R})(ts::AbstractRange{<:Integer}) where {T, P, R}
    idxs = _time_indices(s.t, ts)
    i = getfield(s, :_i)
    DiscretePhaseSolution{T, P, typeof(ts)}(@view(getfield(s, :_data)[:, idxs, i:i]), 1, ts)
end
function (s::DiscretePhaseSolution{T, P, R})(ts::AbstractRange) where {T, P, R}
    idxs = _time_indices(s.t, ts)
    i = getfield(s, :_i)
    data = getfield(s, :_data)
    DiscretePhaseSolution{T, P, typeof(ts)}(reshape(data[:, idxs, i], P, length(idxs), 1), 1, ts)
end

function Base.Matrix(s::DiscretePhaseSolution{T, P, R}) where {T, P, R}
    data = getfield(s, :_data)
    i = getfield(s, :_i)
    return Matrix{T}(@view data[:, :, i])
end

function Base.getproperty(s::DiscretePhaseSolution{T, P, R}, name::Symbol) where {T, P, R}
    name === :u && return StateSpaceSet(permutedims(Matrix(s), (2, 1)))
    return getfield(s, name)
end
Base.propertynames(::DiscretePhaseSolution) = (:u, :t)

function Base.getindex(s::DiscretePhaseSolution{T, P, R}, i::Int) where {T, P, R}
    data = getfield(s, :_data)
    1 ≤ i ≤ size(data, 2) || throw(BoundsError(s, i))
    SVector{P, T}(view(data, :, i, getfield(s, :_i)))
end
Base.lastindex(s::DiscretePhaseSolution) = size(getfield(s, :_data), 2)

DynamicalSystemsBase.StateSpaceSet(s::DiscretePhaseSolution) = s.u


#=================================#
#= EnsembleDataSolution          =#
#= EnsemblePhaseSolution         =#
#=================================#

"""
    EnsembleDataSolution{T, D, R}

Ensemble view of the data component (`y`) from an [`EnsembleDelaySolution`](@ref).
Wraps the shared 3D backing array — trajectory/time subsets are zero-copy views.

```julia
s[k]         # DiscreteDataSolution — trajectory k (enables chaining: s[k](ts))
s[k1:k2]     # EnsembleDataSolution view for trajectory subset (zero-copy)
s(t)         # Vector{SVector{D,T}} — cross-trajectory slice at t
s(t1:t2)     # EnsembleDataSolution view for time subset
Array(s)     # (D × n_t × n_traj) — materialized copy
```
"""
struct EnsembleDataSolution{T <: AbstractFloat, D, R <: AbstractVector} <: DataSolution
    _data::AbstractArray{T, 3}   # (D × n_t × n_traj)
    t::R
end

Base.length(s::EnsembleDataSolution) = size(getfield(s, :_data), 3)
Base.size(s::EnsembleDataSolution) = size(getfield(s, :_data))
Base.size(s::EnsembleDataSolution, i::Int) = size(getfield(s, :_data), i)

# Single trajectory → DiscreteDataSolution (zero-copy, enables sol.y[k](ts) chains)
function Base.getindex(s::EnsembleDataSolution{T, D, R}, k::Int) where {T, D, R}
    data = getfield(s, :_data)
    1 ≤ k ≤ size(data, 3) || throw(BoundsError(s, k))
    DiscreteDataSolution{T, D, R}(data, k, s.t)
end

# Trajectory range → zero-copy EnsembleDataSolution view
function Base.getindex(s::EnsembleDataSolution{T, D, R}, ks::AbstractRange) where {T, D, R}
    EnsembleDataSolution{T, D, R}(@view(getfield(s, :_data)[:, :, ks]), s.t)
end

# 3-arg index: sol.y[v, t, k] or sol.y[:, t, :] patterns
Base.getindex(s::EnsembleDataSolution, i, j, k) = getfield(s, :_data)[i, j, k]

# Time-point call: cross-traj slice
function (s::EnsembleDataSolution{T, D, R})(t::Integer) where {T, D, R}
    idx = _time_index(s.t, t)
    data = getfield(s, :_data)
    [SVector{D, T}(view(data, :, idx, k)) for k in 1:size(data, 3)]
end
(s::EnsembleDataSolution{T, D, R})(t::Real) where {T, D, R} = s(floor(Int, t))

# Integer range → zero-copy view
function (s::EnsembleDataSolution{T, D, R})(ts::AbstractRange{<:Integer}) where {T, D, R}
    idxs = _time_indices(s.t, ts)
    EnsembleDataSolution{T, D, typeof(ts)}(@view(getfield(s, :_data)[:, idxs, :]), ts)
end
# General range (float) → allocates
function (s::EnsembleDataSolution{T, D, R})(ts::AbstractRange) where {T, D, R}
    idxs = _time_indices(s.t, ts)
    EnsembleDataSolution{T, D, typeof(ts)}(getfield(s, :_data)[:, idxs, :], ts)
end

# Materialise to a concrete (D, n_t, n_traj) Array
Base.Array(s::EnsembleDataSolution{T}) where {T} = collect(getfield(s, :_data))


"""
    EnsemblePhaseSolution{T, P, R}

Ensemble view of the phase component (`z`) from an [`EnsembleDelaySolution`](@ref).
Same interface as [`EnsembleDataSolution`](@ref).
"""
struct EnsemblePhaseSolution{T <: AbstractFloat, P, R <: AbstractVector} <: PhaseSolution
    _data::AbstractArray{T, 3}
    t::R
end

Base.length(s::EnsemblePhaseSolution) = size(getfield(s, :_data), 3)
Base.size(s::EnsemblePhaseSolution) = size(getfield(s, :_data))
Base.size(s::EnsemblePhaseSolution, i::Int) = size(getfield(s, :_data), i)

function Base.getindex(s::EnsemblePhaseSolution{T, P, R}, k::Int) where {T, P, R}
    data = getfield(s, :_data)
    1 ≤ k ≤ size(data, 3) || throw(BoundsError(s, k))
    DiscretePhaseSolution{T, P, R}(data, k, s.t)
end

function Base.getindex(s::EnsemblePhaseSolution{T, P, R}, ks::AbstractRange) where {T, P, R}
    EnsemblePhaseSolution{T, P, R}(@view(getfield(s, :_data)[:, :, ks]), s.t)
end

Base.getindex(s::EnsemblePhaseSolution, i, j, k) = getfield(s, :_data)[i, j, k]

function (s::EnsemblePhaseSolution{T, P, R})(t::Integer) where {T, P, R}
    idx = _time_index(s.t, t)
    data = getfield(s, :_data)
    [SVector{P, T}(view(data, :, idx, k)) for k in 1:size(data, 3)]
end
(s::EnsemblePhaseSolution{T, P, R})(t::Real) where {T, P, R} = s(floor(Int, t))

function (s::EnsemblePhaseSolution{T, P, R})(ts::AbstractRange{<:Integer}) where {T, P, R}
    idxs = _time_indices(s.t, ts)
    EnsemblePhaseSolution{T, P, typeof(ts)}(@view(getfield(s, :_data)[:, idxs, :]), ts)
end
function (s::EnsemblePhaseSolution{T, P, R})(ts::AbstractRange) where {T, P, R}
    idxs = _time_indices(s.t, ts)
    EnsemblePhaseSolution{T, P, typeof(ts)}(getfield(s, :_data)[:, idxs, :], ts)
end

Base.Array(s::EnsemblePhaseSolution{T}) where {T} = collect(getfield(s, :_data))


#=================================#
#= DelaySolution                 =#
#=================================#

"""
    DiscreteDelaySolution{T, D, P, R}

Per-trajectory zero-copy view into an [`EnsembleDelaySolution`](@ref). Holds shared
references to the parent 3D arrays and a trajectory index — no data is copied.

Returned by `sol[k]` indexing on an `EnsembleDelaySolution`, and by `solve(prob_disc)`.

# Interface

```julia
s.y             # DiscreteDataSolution — data component for this trajectory
s.z             # DiscretePhaseSolution — phase component for this trajectory
s.t             # time axis
s.u[j]          # vcat(y[:,j], z[:,j]) — for EnsembleAnalysis compat
s(time)         # NamedTuple (y = SVector{D,T}, z = SVector{P,T}, t = time)
s(0.4)          # floor-rounds to s(0)
s(2:8)          # DiscreteDelaySolution time subset (zero-copy for integer ranges)
length(s)       # number of time steps
```
"""
struct DiscreteDelaySolution{T <: AbstractFloat, D, P, R <: AbstractVector} <: DelaySolution
    _y::AbstractArray{T, 3}   # shared y array from parent (D × n_t × n_traj)
    _z::AbstractArray{T, 3}   # shared z array (P × n_t × n_traj)
    _i::Int                   # trajectory index into dim-3
    t::R
    vars::Vector{Int}
end

function Base.getproperty(s::DiscreteDelaySolution{T, D, P, R}, name::Symbol) where {T, D, P, R}
    if name === :y
        return DiscreteDataSolution{T, D, R}(getfield(s, :_y), getfield(s, :_i), getfield(s, :t))
    elseif name === :z
        return DiscretePhaseSolution{T, P, R}(getfield(s, :_z), getfield(s, :_i), getfield(s, :t))
    elseif name === :u
        return DelaySolutionU(s)
    else
        return getfield(s, name)
    end
end
Base.propertynames(::DiscreteDelaySolution) = (:y, :z, :t, :vars, :u)
Base.length(s::DiscreteDelaySolution) = length(s.t)

# `s(time)` — single (y, z) point at the given time.
function (s::DiscreteDelaySolution{T, D, P, R})(time::Integer) where {T, D, P, R}
    idx = _time_index(s.t, time)
    y_arr = getfield(s, :_y)
    z_arr = getfield(s, :_z)
    i = getfield(s, :_i)
    yv = SVector{D, T}(view(y_arr, :, idx, i))
    zv = SVector{P, T}(view(z_arr, :, idx, i))
    return (y = yv, z = zv, t = time)
end
(s::DiscreteDelaySolution{T, D, P, R})(time::Real) where {T, D, P, R} = s(floor(Int, time))

# Time-range callables
function (s::DiscreteDelaySolution{T, D, P, R})(ts::AbstractRange{<:Integer}) where {T, D, P, R}
    _y, _z = getfield(s, :_y), getfield(s, :_z)
    i = getfield(s, :_i)
    idxs = _time_indices(s.t, ts)
    DiscreteDelaySolution{T, D, P, typeof(ts)}(
        @view(_y[:, idxs, i:i]), @view(_z[:, idxs, i:i]), 1, ts, s.vars
    )
end
function (s::DiscreteDelaySolution{T, D, P, R})(ts::AbstractRange) where {T, D, P, R}
    _y, _z = getfield(s, :_y), getfield(s, :_z)
    i = getfield(s, :_i)
    idxs = _time_indices(s.t, ts)
    DiscreteDelaySolution{T, D, P, typeof(ts)}(
        reshape(_y[:, idxs, i], D, length(idxs), 1),
        reshape(_z[:, idxs, i], P, length(idxs), 1),
        1, ts, s.vars
    )
end


#=================================#
#= DelaySolutionU                =#
#=================================#

"""
    DelaySolutionU — lazy `.u[j]` accessor on [`DiscreteDelaySolution`](@ref).

`u[j]` returns `vcat(y[:,j], z[:,j])::Vector{T}` (first `D` components are `y`,
next `P` are `z`) so that `EnsembleAnalysis.EnsembleSummary` receives a plain
numeric vector at each time step.
"""
struct DelaySolutionU{T, D, P, R}
    sol::DiscreteDelaySolution{T, D, P, R}
end

function Base.getindex(u::DelaySolutionU{T, D, P, R}, j::Int) where {T, D, P, R}
    s = u.sol
    y_arr = getfield(s, :_y)
    z_arr = getfield(s, :_z)
    i = getfield(s, :_i)
    return vcat(view(y_arr, :, j, i), view(z_arr, :, j, i))
end
Base.length(u::DelaySolutionU) = length(u.sol.t)
Base.iterate(u::DelaySolutionU, state = 1) =
    state > length(u) ? nothing : (u[state], state + 1)


#=================================#
#= EnsembleDelaySolution         =#
#=================================#

"""
    EnsembleDelaySolution{T, D, P, R}

Collection of independent stochastic realizations from a
[`DelayDynamicalSystem`](@ref). Returned by `trajectory(sys, h; ...)` and
`solve(EnsembleProblem(...); ...)`.

Storage layout (private, `(D, n_t, n_traj)` — dims × time × trajectory):

- `sol._y::AbstractArray{T,3}` — data backing store
- `sol._z::AbstractArray{T,3}` — phase backing store
- `sol.t::R`           — shared time indices (default `0:horizon`)
- `sol.vars`           — which original data dims appear in `y`
- `sol.u`              — `Vector{DiscreteDelaySolution}` per-trajectory views
- `sol.elapsedTime`    — wall-clock seconds (`solve` measures; `trajectory` reports `0.0`)
- `sol.converged`      — always `true`

# Interface

```julia
sol.y                   # EnsembleDataSolution — data component
sol.z                   # EnsemblePhaseSolution — phase component
sol.y[k]                # DiscreteDataSolution — trajectory k (enables sol.y[k](ts))
sol.y[k1:k2]            # EnsembleDataSolution view, trajectory subset (zero-copy)
sol.y(t)                # Vector{SVector{D,T}} — cross-traj slice at t
sol.y(t1:t2)            # EnsembleDataSolution, time subset
sol[k]                  # DiscreteDelaySolution — k-th trajectory (zero-copy)
sol[k1:k2]              # EnsembleDelaySolution — trajectory subset (zero-copy)
sol(t)                  # EnsembleSlice — time slice
sol(t1:t2)              # EnsembleDelaySolution — time subset
Array(sol.y)            # (D, n_t, n_traj) materialized
```

`length(sol)` returns the number of trajectories.
"""
struct EnsembleDelaySolution{T <: AbstractFloat, D, P, R <: AbstractVector} <: DelaySolution
    _y::AbstractArray{T, 3}    # (D, n_t, n_traj)
    _z::AbstractArray{T, 3}    # (P, n_t, n_traj)
    t::R
    vars::Vector{Int}
    u::Vector{DiscreteDelaySolution{T, D, P, R}}
    elapsedTime::Float64
    converged::Bool

    function EnsembleDelaySolution(
            y::AbstractArray{T, 3}, z::AbstractArray{T, 3}, t::R, vars::Vector{Int},
            elapsed::Float64 = 0.0, converged::Bool = true,
        ) where {T <: AbstractFloat, R <: AbstractVector}
        size(y, 2) == size(z, 2) == length(t) || throw(
            DimensionMismatch(
                "y, z, t time dim mismatch: $(size(y, 2)), $(size(z, 2)), $(length(t))"
            )
        )
        size(y, 3) == size(z, 3) || throw(
            DimensionMismatch(
                "y, z trajectory dim mismatch: $(size(y, 3)) vs $(size(z, 3))"
            )
        )
        D = size(y, 1)
        P = size(z, 1)
        n_traj = size(y, 3)
        u = [DiscreteDelaySolution{T, D, P, R}(y, z, k, t, vars) for k in 1:n_traj]
        return new{T, D, P, R}(y, z, t, vars, u, elapsed, converged)
    end
end

function Base.getproperty(sol::EnsembleDelaySolution{T, D, P, R}, name::Symbol) where {T, D, P, R}
    name === :y && return EnsembleDataSolution{T, D, R}(getfield(sol, :_y), getfield(sol, :t))
    name === :z && return EnsemblePhaseSolution{T, P, R}(getfield(sol, :_z), getfield(sol, :t))
    return getfield(sol, name)
end
Base.propertynames(::EnsembleDelaySolution) =
    (:y, :z, :t, :vars, :u, :elapsedTime, :converged)

# Internal raw-array accessors (bypass getproperty for stats/summary functions)
_ydata(sol::EnsembleDelaySolution) = getfield(sol, :_y)
_zdata(sol::EnsembleDelaySolution) = getfield(sol, :_z)

Base.length(sol::EnsembleDelaySolution) = size(getfield(sol, :_y), 3)
Base.eltype(::EnsembleDelaySolution{T}) where {T} = T
Base.iterate(sol::EnsembleDelaySolution, state = 1) =
    state > length(sol) ? nothing : (sol[state], state + 1)
Base.size(sol::EnsembleDelaySolution) = (length(sol.t), length(sol))
Base.size(sol::EnsembleDelaySolution, i::Int) = size(sol)[i]

# Time-index lookup (linear search; the time ranges are tiny in practice).
# Works for any element type: 2 == 2.0 in Julia, so Int time on float axis is fine.
function _time_index(t_axis::AbstractVector, time)
    i = findfirst(==(time), t_axis)
    isnothing(i) && throw(
        ArgumentError(
            "time $time not in saved time axis $(t_axis)"
        )
    )
    return i
end

# Fast path: integer axis + integer range with matching step → UnitRange (zero-copy eligible)
function _time_indices(t_axis::AbstractRange{<:Integer}, ts::AbstractRange{<:Integer})
    i1 = _time_index(t_axis, first(ts))
    i2 = _time_index(t_axis, last(ts))
    step(ts) == step(t_axis) ||
        throw(ArgumentError("Range step $(step(ts)) ≠ saved axis step $(step(t_axis))"))
    return i1:i2
end

# General path: float ranges or non-matching steps → Vector{Int} (may repeat indices)
function _time_indices(t_axis::AbstractVector, ts::AbstractRange)
    if eltype(t_axis) <: Integer
        # Floor-round each queried time to nearest integer in the axis
        [_time_index(t_axis, floor(Int, t)) for t in ts]
    else
        # Float axis: exact lookup (result of a previous float-range call)
        [_time_index(t_axis, t) for t in ts]
    end
end

# Single trajectory: DiscreteDelaySolution
Base.getindex(sol::EnsembleDelaySolution, k::Int) =
    (1 ≤ k ≤ length(sol) || throw(BoundsError(sol, k)); sol.u[k])

# Trajectory range: zero-copy EnsembleDelaySolution view
function Base.getindex(sol::EnsembleDelaySolution{T, D, P, R}, ks::AbstractRange) where {T, D, P, R}
    EnsembleDelaySolution(
        @view(_ydata(sol)[:, :, ks]), @view(_zdata(sol)[:, :, ks]),
        sol.t, sol.vars, 0.0, true
    )
end

# Time-range callable: integer range → zero-copy; float range → allocates
function (sol::EnsembleDelaySolution{T, D, P, R})(ts::AbstractRange{<:Integer}) where {T, D, P, R}
    y_raw, z_raw = _ydata(sol), _zdata(sol)
    idxs = _time_indices(sol.t, ts)
    EnsembleDelaySolution(
        @view(y_raw[:, idxs, :]), @view(z_raw[:, idxs, :]),
        ts, sol.vars, 0.0, true
    )
end
function (sol::EnsembleDelaySolution{T, D, P, R})(ts::AbstractRange) where {T, D, P, R}
    y_raw, z_raw = _ydata(sol), _zdata(sol)
    idxs = _time_indices(sol.t, ts)
    EnsembleDelaySolution(y_raw[:, idxs, :], z_raw[:, idxs, :], ts, sol.vars, 0.0, true)
end


# Time-slice across the ensemble: `sol(time)`
"""
    EnsembleSlice — `sol(time)`. Ensemble of `(y, z)` points across all
    trajectories at a single time.
"""
struct EnsembleSlice{T, D, P}
    y::Vector{SVector{D, T}}
    z::Vector{SVector{P, T}}
    t::Int
end

function (sol::EnsembleDelaySolution{T, D, P, R})(time::Integer) where {T, D, P, R}
    idx = _time_index(sol.t, time)
    y_raw = _ydata(sol)
    z_raw = _zdata(sol)
    n_traj = length(sol)
    y_vec = [SVector{D, T}(view(y_raw, :, idx, k)) for k in 1:n_traj]
    z_vec = [SVector{P, T}(view(z_raw, :, idx, k)) for k in 1:n_traj]
    return EnsembleSlice{T, D, P}(y_vec, z_vec, Int(time))
end
(sol::EnsembleDelaySolution{T, D, P, R})(time::Real) where {T, D, P, R} = sol(floor(Int, time))


#=======================================#
#= DelayEnsembleStatistic             =#
#=======================================#

"""
    DelayEnsembleStatistic{T, D, P, R}

A single ensemble-reduced statistic (e.g. mean, median, a quantile) of an
[`EnsembleDelaySolution`](@ref). Returned by `mean(sol)`, `std(sol)`,
`median(sol)`, `quantile(sol, q)` etc.

```julia
stat.y   # StateSpaceSet{D, T} — timeseries for data dimensions
stat.z   # StateSpaceSet{P, T} — timeseries for phase dimensions
stat.t   # time axis
stat.vars
```
"""
struct DelayEnsembleStatistic{T <: AbstractFloat, D, P, R <: AbstractVector}
    y::StateSpaceSet{D, T}
    z::StateSpaceSet{P, T}
    t::R
    vars::Vector{Int}
end

# Reduce over traj dim (dim=3) and wrap as StateSpaceSet.
# With (D, n_t, n_traj) layout, dropdims gives (D, n_t); SSS needs (n_t, D) → permute.
_stat_sss(arr3d::AbstractArray{T, 3}, f) where {T} =
    StateSpaceSet(permutedims(dropdims(f(arr3d; dims = 3), dims = 3), (2, 1)))

function Statistics.mean(sol::EnsembleDelaySolution)
    return DelayEnsembleStatistic(
        _stat_sss(_ydata(sol), mean), _stat_sss(_zdata(sol), mean),
        sol.t, sol.vars,
    )
end

function Statistics.std(sol::EnsembleDelaySolution; corrected::Bool = true)
    return DelayEnsembleStatistic(
        _stat_sss(_ydata(sol), (a; dims) -> std(a; dims, corrected)),
        _stat_sss(_zdata(sol), (a; dims) -> std(a; dims, corrected)),
        sol.t, sol.vars,
    )
end

function Statistics.var(sol::EnsembleDelaySolution; corrected::Bool = true)
    return DelayEnsembleStatistic(
        _stat_sss(_ydata(sol), (a; dims) -> var(a; dims, corrected)),
        _stat_sss(_zdata(sol), (a; dims) -> var(a; dims, corrected)),
        sol.t, sol.vars,
    )
end

function Statistics.median(sol::EnsembleDelaySolution)
    return DelayEnsembleStatistic(
        _stat_sss(_ydata(sol), median), _stat_sss(_zdata(sol), median),
        sol.t, sol.vars,
    )
end

function StatsBase.mean_and_std(sol::EnsembleDelaySolution; corrected::Bool = true)
    my, sy = StatsBase.mean_and_std(_ydata(sol), 3; corrected)
    mz, sz = StatsBase.mean_and_std(_zdata(sol), 3; corrected)
    t, vars = sol.t, sol.vars
    # dropdims result is (D, n_t); permute to (n_t, D) for StateSpaceSet
    _sss(a) = StateSpaceSet(permutedims(dropdims(a, dims = 3), (2, 1)))
    return (
        mean = DelayEnsembleStatistic(_sss(my), _sss(mz), t, vars),
        std  = DelayEnsembleStatistic(_sss(sy), _sss(sz), t, vars),
    )
end

function StatsBase.mean_and_var(sol::EnsembleDelaySolution; corrected::Bool = true)
    my, vy = StatsBase.mean_and_var(_ydata(sol), 3; corrected)
    mz, vz = StatsBase.mean_and_var(_zdata(sol), 3; corrected)
    t, vars = sol.t, sol.vars
    _sss(a) = StateSpaceSet(permutedims(dropdims(a, dims = 3), (2, 1)))
    return (
        mean = DelayEnsembleStatistic(_sss(my), _sss(mz), t, vars),
        var  = DelayEnsembleStatistic(_sss(vy), _sss(vz), t, vars),
    )
end

function Statistics.quantile(sol::EnsembleDelaySolution{T, D, P}, q::Real) where {T, D, P}
    n_t = length(sol.t)
    y_raw = _ydata(sol)
    z_raw = _zdata(sol)
    yq = Matrix{T}(undef, n_t, D)
    zq = Matrix{T}(undef, n_t, P)
    for ti in 1:n_t
        for vi in 1:D
            yq[ti, vi] = quantile(view(y_raw, vi, ti, :), q)   # (D, n_t, n_traj): vi first
        end
        for vi in 1:P
            zq[ti, vi] = quantile(view(z_raw, vi, ti, :), q)
        end
    end
    return DelayEnsembleStatistic(StateSpaceSet(yq), StateSpaceSet(zq), sol.t, sol.vars)
end

Statistics.quantile(sol::EnsembleDelaySolution, qs::AbstractVector) =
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
    DelayEnsembleSummary{T, D, P, R}

Full summary of an [`EnsembleDelaySolution`](@ref): mean, variance, median, and
two quantile bands for each of the y and z components.

Returned by `EnsembleSummary(sol)`.

# Interface

```julia
summ.y.mean        # StateSpaceSet{D, T} — mean y at each time step
summ.y.var         # variance
summ.y.median
summ.y.qlow        # lower quantile band (q = quantiles[1], default 0.05)
summ.y.qhigh       # upper quantile band (q = quantiles[2], default 0.95)
summ.z.mean        # same for phase coordinates
summ.t             # time axis
summ.num_monte     # number of trajectories
summ.elapsedTime   # wall-clock seconds (from solve; 0 from trajectory)
summ.converged
```
"""
struct DelayEnsembleSummary{T <: AbstractFloat, D, P, R <: AbstractVector}
    y::DelaySummaryStatistics{T, D}
    z::DelaySummaryStatistics{T, P}
    t::R
    num_monte::Int
    elapsedTime::Float64
    converged::Bool
end


#=======================================#
#= EnsembleSummary override           =#
#=======================================#

"""
    EnsembleSummary(sol::EnsembleDelaySolution; quantiles=[0.05, 0.95])
        -> DelayEnsembleSummary

Compute a full summary of the ensemble. Statistics for y and z are computed
directly from the pre-allocated 3D arrays (one vectorised pass each).
"""
function SciMLBase.EnsembleSummary(
        sol::EnsembleDelaySolution{T, D, P, R},
        t = sol.t;
        quantiles::AbstractVector = [0.05, 0.95],
    ) where {T, D, P, R}
    ql, qh = quantiles[1], quantiles[2]
    y_raw = _ydata(sol)
    z_raw = _zdata(sol)

    # Per-element quantile along the trajectory dim (dim 3) of a (nd, n_t, n_traj) array.
    function _qmat(arr3d, q)
        nd, n_t = size(arr3d, 1), size(arr3d, 2)
        out = Matrix{T}(undef, n_t, nd)
        for ti in 1:n_t, vi in 1:nd
            out[ti, vi] = quantile(view(arr3d, vi, ti, :), q)
        end
        return StateSpaceSet(out)
    end

    y = DelaySummaryStatistics{T, D}(
        _stat_sss(y_raw, mean),
        _stat_sss(y_raw, var),
        _stat_sss(y_raw, median),
        _qmat(y_raw, ql), _qmat(y_raw, qh),
    )
    z = DelaySummaryStatistics{T, P}(
        _stat_sss(z_raw, mean),
        _stat_sss(z_raw, var),
        _stat_sss(z_raw, median),
        _qmat(z_raw, ql), _qmat(z_raw, qh),
    )

    return DelayEnsembleSummary{T, D, P, R}(
        y, z, t, length(sol), sol.elapsedTime, sol.converged,
    )
end


#==========================#
#= trajectory()          =#
#==========================#

"""
    trajectory(sys::DelayDynamicalSystem, horizon::Integer; trajectories=length(sys),
               saveat=0:horizon) -> EnsembleDelaySolution

Roll out `horizon` discrete steps starting from the IC. If `trajectories`
differs from `length(sys)`, the system is reinitialized to that many
independent realizations first.

The returned [`EnsembleDelaySolution`](@ref) includes time index `0` (the IC) by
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

    for t in 1:horizon
        step!(sys)
        if t ∈ saveset
            save_idx += 1
            @inbounds for k in 1:n_traj
                y_arr[:, save_idx, k] .= sys.u[k].Y_buf[:, end]
                z_arr[:, save_idx, k] .= sys.u[k].Z_buf[(end - P + 1):end, end]
            end
        end
    end

    return EnsembleDelaySolution(y_arr, z_arr, saveat, collect(1:Di))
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

    # 3D arrays: (D, n_t, n_traj) — dims × time × trajectory
    y_arr = Array{F, 3}(undef, D, n_save, n_traj)
    z_arr = Array{F, 3}(undef, P, n_save, n_traj)

    save_idx = 0
    if 0 ∈ saveset
        save_idx += 1
        @inbounds for k in 1:n_traj
            y_arr[:, save_idx, k] .= sys.u[k].y_last
            z_arr[:, save_idx, k] .= sys.u[k].Z_buf[(end - P + 1):end, end]
        end
    end

    for t in 1:horizon
        step!(sys)
        if t ∈ saveset
            save_idx += 1
            @inbounds for k in 1:n_traj
                y_arr[:, save_idx, k] .= sys.u[k].y_last
                z_arr[:, save_idx, k] .= sys.u[k].Z_buf[(end - P + 1):end, end]
            end
        end
    end

    return EnsembleDelaySolution(y_arr, z_arr, saveat, collect(dynamics.decoder.vars))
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
