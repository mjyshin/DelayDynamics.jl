#===============================#
#= Solution types               =#
#===============================#
#
# All result types returned by `trajectory()` and `solve()`.
#
# Abstract bases:
#   DelaySolution            — single-trajectory (Discrete) or ensemble (Ensemble) delay solutions
#   DataSolution             — single-trajectory (Discrete) or ensemble component for `.y`
#   PhaseSolution            — same for `.z`
#
# Concrete types:
#   DiscreteDelaySolution    — single-trajectory result (from solve(prob_disc) or sol[k])
#   EnsembleDelaySolution    — multi-trajectory result  (from trajectory() / solve(prob_ens))
#   DiscreteDataSolution     — data component view of a single trajectory
#   DiscretePhaseSolution    — phase component view of a single trajectory
#   EnsembleDataSolution     — data component of an ensemble (sol.y)
#   EnsemblePhaseSolution    — phase component of an ensemble (sol.z)
#
# Statistics / summary types:
#   DelayEnsembleStatistic   — single reduced statistic (mean, median, etc.)
#   DelaySummaryStatistics   — five standard statistics bundled together
#   DelayEnsembleSummary     — full EnsembleSummary result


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
    DiscreteDataSolution{T, D, R, A}

Single-trajectory view of the data component (`y`) from a [`DiscreteDelaySolution`](@ref).
Wraps the shared 3D backing array — no data is copied.

```julia
s(5)          # SVector{D,T} at t=5  (floor-rounds for non-integer t)
s(2:8)        # DiscreteDataSolution view for time subset (zero-copy for integer ranges)
s[i]          # SVector{D,T} at saved time step i (1-based); s[end] supported
s.u           # StateSpaceSet{D,T} — n_t × D, each row is a time point
Matrix(s)     # (D × n_t) matrix — dims × time
```
"""
struct DiscreteDataSolution{T <: AbstractFloat, D, R <: AbstractVector{<:Real},
                             A <: AbstractArray{T, 3}} <: DataSolution
    _data::A
    _i::Int
    t::R
end
# Outer constructor: infer T, D, A from the passed array
function DiscreteDataSolution(data::A, i::Int, t::R) where {
        T <: AbstractFloat, A <: AbstractArray{T, 3}, R <: AbstractVector{<:Real}}
    D = size(data, 1)
    DiscreteDataSolution{T, D, R, A}(data, i, t)
end

Base.length(s::DiscreteDataSolution) = length(s.t)
DynamicalSystemsBase.dimension(::DiscreteDataSolution{T, D}) where {T, D} = D

function (s::DiscreteDataSolution{T, D})(t::Integer) where {T, D}
    idx = _time_index(s.t, t)
    SVector{D, T}(view(getfield(s, :_data), :, idx, getfield(s, :_i)))
end
(s::DiscreteDataSolution{T, D, R, A})(t::Real) where {T, D, R, A} = s(floor(Int, t))

function (s::DiscreteDataSolution{T, D})(ts::AbstractRange{<:Integer}) where {T, D}
    idxs = _time_indices(s.t, ts)
    i = getfield(s, :_i)
    DiscreteDataSolution(@view(getfield(s, :_data)[:, idxs, i:i]), 1, ts)
end
function (s::DiscreteDataSolution{T, D})(ts::AbstractRange) where {T, D}
    idxs = _time_indices(s.t, ts)
    i = getfield(s, :_i)
    data = getfield(s, :_data)
    DiscreteDataSolution(reshape(data[:, idxs, i], D, length(idxs), 1), 1, ts)
end

function Base.Matrix(s::DiscreteDataSolution{T, D}) where {T, D}
    return Matrix{T}(@view getfield(s, :_data)[:, :, getfield(s, :_i)])
end

function Base.getproperty(s::DiscreteDataSolution{T, D}, name::Symbol) where {T, D}
    if name === :u
        data = getfield(s, :_data)
        i = getfield(s, :_i)
        return StateSpaceSet([SVector{D, T}(view(data, :, j, i)) for j in axes(data, 2)])
    end
    return getfield(s, name)
end
Base.propertynames(::DiscreteDataSolution) = (:u, :t)

function Base.getindex(s::DiscreteDataSolution{T, D}, i::Int) where {T, D}
    data = getfield(s, :_data)
    1 ≤ i ≤ size(data, 2) || throw(BoundsError(s, i))
    SVector{D, T}(view(data, :, i, getfield(s, :_i)))
end
Base.lastindex(s::DiscreteDataSolution) = size(getfield(s, :_data), 2)

DynamicalSystemsBase.StateSpaceSet(s::DiscreteDataSolution) = s.u


"""
    DiscretePhaseSolution{T, P, R, A}

Single-trajectory view of the phase component (`z`) from a [`DiscreteDelaySolution`](@ref).

```julia
s(5)          # SVector{P,T} at t=5  (floor-rounds for non-integer t)
s(2:8)        # DiscretePhaseSolution view for time subset
s[i]          # SVector{P,T} at saved time step i; s[end] supported
s.u           # StateSpaceSet{P,T} — n_t × P
Matrix(s)     # (P × n_t) matrix — dims × time
```
"""
struct DiscretePhaseSolution{T <: AbstractFloat, P, R <: AbstractVector{<:Real},
                              A <: AbstractArray{T, 3}} <: PhaseSolution
    _data::A
    _i::Int
    t::R
end
function DiscretePhaseSolution(data::A, i::Int, t::R) where {
        T <: AbstractFloat, A <: AbstractArray{T, 3}, R <: AbstractVector{<:Real}}
    P = size(data, 1)
    DiscretePhaseSolution{T, P, R, A}(data, i, t)
end

Base.length(s::DiscretePhaseSolution) = length(s.t)
DynamicalSystemsBase.dimension(::DiscretePhaseSolution{T, P}) where {T, P} = P

function (s::DiscretePhaseSolution{T, P})(t::Integer) where {T, P}
    idx = _time_index(s.t, t)
    SVector{P, T}(view(getfield(s, :_data), :, idx, getfield(s, :_i)))
end
(s::DiscretePhaseSolution{T, P, R, A})(t::Real) where {T, P, R, A} = s(floor(Int, t))

function (s::DiscretePhaseSolution{T, P})(ts::AbstractRange{<:Integer}) where {T, P}
    idxs = _time_indices(s.t, ts)
    i = getfield(s, :_i)
    DiscretePhaseSolution(@view(getfield(s, :_data)[:, idxs, i:i]), 1, ts)
end
function (s::DiscretePhaseSolution{T, P})(ts::AbstractRange) where {T, P}
    idxs = _time_indices(s.t, ts)
    i = getfield(s, :_i)
    data = getfield(s, :_data)
    DiscretePhaseSolution(reshape(data[:, idxs, i], P, length(idxs), 1), 1, ts)
end

function Base.Matrix(s::DiscretePhaseSolution{T, P}) where {T, P}
    return Matrix{T}(@view getfield(s, :_data)[:, :, getfield(s, :_i)])
end

function Base.getproperty(s::DiscretePhaseSolution{T, P}, name::Symbol) where {T, P}
    if name === :u
        data = getfield(s, :_data)
        i = getfield(s, :_i)
        return StateSpaceSet([SVector{P, T}(view(data, :, j, i)) for j in axes(data, 2)])
    end
    return getfield(s, name)
end
Base.propertynames(::DiscretePhaseSolution) = (:u, :t)

function Base.getindex(s::DiscretePhaseSolution{T, P}, i::Int) where {T, P}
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
    EnsembleDataSolution{T, D, R, A}

Ensemble view of the data component (`y`) from an [`EnsembleDelaySolution`](@ref).
Wraps the shared 3D backing array — trajectory/time subsets are zero-copy views.

```julia
s[k]         # DiscreteDataSolution — trajectory k (enables chaining: s[k](ts))
s[k1:k2]     # EnsembleDataSolution view for trajectory subset (zero-copy)
s[end]       # last trajectory
s(t)         # Vector{SVector{D,T}} — cross-trajectory slice at t
s(t1:t2)     # EnsembleDataSolution view for time subset
s.u          # Vector{StateSpaceSet{D,T}} — one StateSpaceSet per trajectory
Array(s)     # (D × n_t × n_traj) — materialized copy
```
"""
struct EnsembleDataSolution{T <: AbstractFloat, D, R <: AbstractVector{<:Real},
                             A <: AbstractArray{T, 3}} <: DataSolution
    _data::A
    t::R
end
function EnsembleDataSolution(data::A, t::R) where {
        T <: AbstractFloat, A <: AbstractArray{T, 3}, R <: AbstractVector{<:Real}}
    D = size(data, 1)
    EnsembleDataSolution{T, D, R, A}(data, t)
end

Base.length(s::EnsembleDataSolution) = size(getfield(s, :_data), 3)
Base.size(s::EnsembleDataSolution) = size(getfield(s, :_data))
Base.size(s::EnsembleDataSolution, i::Int) = size(getfield(s, :_data), i)
Base.lastindex(s::EnsembleDataSolution) = length(s)

# Single trajectory → DiscreteDataSolution (zero-copy, enables sol.y[k](ts) chains)
function Base.getindex(s::EnsembleDataSolution{T, D}, k::Int) where {T, D}
    data = getfield(s, :_data)
    1 ≤ k ≤ size(data, 3) || throw(BoundsError(s, k))
    DiscreteDataSolution(data, k, s.t)
end

# Trajectory range → zero-copy EnsembleDataSolution view
function Base.getindex(s::EnsembleDataSolution, ks::AbstractRange)
    EnsembleDataSolution(@view(getfield(s, :_data)[:, :, ks]), s.t)
end

# 3-arg index: sol.y[v, t, k] or sol.y[:, t, :] patterns
Base.getindex(s::EnsembleDataSolution, i, j, k) = getfield(s, :_data)[i, j, k]

# Time-point call: cross-traj slice
function (s::EnsembleDataSolution{T, D})(t::Integer) where {T, D}
    idx = _time_index(s.t, t)
    data = getfield(s, :_data)
    [SVector{D, T}(view(data, :, idx, k)) for k in 1:size(data, 3)]
end
(s::EnsembleDataSolution{T, D, R, A})(t::Real) where {T, D, R, A} = s(floor(Int, t))

# Integer range → zero-copy view
function (s::EnsembleDataSolution)(ts::AbstractRange{<:Integer})
    idxs = _time_indices(s.t, ts)
    EnsembleDataSolution(@view(getfield(s, :_data)[:, idxs, :]), ts)
end
# General range (float) → allocates
function (s::EnsembleDataSolution)(ts::AbstractRange)
    idxs = _time_indices(s.t, ts)
    EnsembleDataSolution(getfield(s, :_data)[:, idxs, :], ts)
end

# Materialise to a concrete (D, n_t, n_traj) Array
Base.Array(s::EnsembleDataSolution{T}) where {T} = collect(getfield(s, :_data))

# .u → Vector of StateSpaceSets, one per trajectory (each is n_t × D)
function Base.getproperty(s::EnsembleDataSolution, name::Symbol)
    name === :u && return [s[k].u for k in 1:length(s)]
    return getfield(s, name)
end
Base.propertynames(::EnsembleDataSolution) = (:u, :t)


"""
    EnsemblePhaseSolution{T, P, R, A}

Ensemble view of the phase component (`z`) from an [`EnsembleDelaySolution`](@ref).
Same interface as [`EnsembleDataSolution`](@ref).
"""
struct EnsemblePhaseSolution{T <: AbstractFloat, P, R <: AbstractVector{<:Real},
                              A <: AbstractArray{T, 3}} <: PhaseSolution
    _data::A
    t::R
end
function EnsemblePhaseSolution(data::A, t::R) where {
        T <: AbstractFloat, A <: AbstractArray{T, 3}, R <: AbstractVector{<:Real}}
    P = size(data, 1)
    EnsemblePhaseSolution{T, P, R, A}(data, t)
end

Base.length(s::EnsemblePhaseSolution) = size(getfield(s, :_data), 3)
Base.size(s::EnsemblePhaseSolution) = size(getfield(s, :_data))
Base.size(s::EnsemblePhaseSolution, i::Int) = size(getfield(s, :_data), i)
Base.lastindex(s::EnsemblePhaseSolution) = length(s)

function Base.getindex(s::EnsemblePhaseSolution{T, P}, k::Int) where {T, P}
    data = getfield(s, :_data)
    1 ≤ k ≤ size(data, 3) || throw(BoundsError(s, k))
    DiscretePhaseSolution(data, k, s.t)
end

function Base.getindex(s::EnsemblePhaseSolution, ks::AbstractRange)
    EnsemblePhaseSolution(@view(getfield(s, :_data)[:, :, ks]), s.t)
end

Base.getindex(s::EnsemblePhaseSolution, i, j, k) = getfield(s, :_data)[i, j, k]

function (s::EnsemblePhaseSolution{T, P})(t::Integer) where {T, P}
    idx = _time_index(s.t, t)
    data = getfield(s, :_data)
    [SVector{P, T}(view(data, :, idx, k)) for k in 1:size(data, 3)]
end
(s::EnsemblePhaseSolution{T, P, R, A})(t::Real) where {T, P, R, A} = s(floor(Int, t))

function (s::EnsemblePhaseSolution)(ts::AbstractRange{<:Integer})
    idxs = _time_indices(s.t, ts)
    EnsemblePhaseSolution(@view(getfield(s, :_data)[:, idxs, :]), ts)
end
function (s::EnsemblePhaseSolution)(ts::AbstractRange)
    idxs = _time_indices(s.t, ts)
    EnsemblePhaseSolution(getfield(s, :_data)[:, idxs, :], ts)
end

Base.Array(s::EnsemblePhaseSolution{T}) where {T} = collect(getfield(s, :_data))

function Base.getproperty(s::EnsemblePhaseSolution, name::Symbol)
    name === :u && return [s[k].u for k in 1:length(s)]
    return getfield(s, name)
end
Base.propertynames(::EnsemblePhaseSolution) = (:u, :t)


#=================================#
#= DelaySolution                 =#
#=================================#

"""
    DiscreteDelaySolution{T, D, P, R, Ay, Az}

Per-trajectory zero-copy view into an [`EnsembleDelaySolution`](@ref). Holds shared
references to the parent 3D arrays and a trajectory index — no data is copied.

Returned by `sol[k]` indexing on an `EnsembleDelaySolution`, and by `solve(prob_disc)`.

# Interface

```julia
s.y             # DiscreteDataSolution — data component for this trajectory
s.z             # DiscretePhaseSolution — phase component for this trajectory
s.t             # time axis
s(time)         # NamedTuple (y = SVector{D,T}, z = SVector{P,T}, t = time)
s(0.4)          # floor-rounds to s(0)
s(2:8)          # DiscreteDelaySolution time subset (zero-copy for integer ranges)
length(s)       # number of time steps
```
"""
struct DiscreteDelaySolution{T <: AbstractFloat, D, P, R <: AbstractVector{<:Real},
                              Ay <: AbstractArray{T, 3}, Az <: AbstractArray{T, 3}} <: DelaySolution
    _y::Ay
    _z::Az
    _i::Int
    t::R
    vars::Vector{Int}
end
function DiscreteDelaySolution(y::Ay, z::Az, i::Int, t::R, vars::Vector{Int}) where {
        T <: AbstractFloat, Ay <: AbstractArray{T, 3}, Az <: AbstractArray{T, 3},
        R <: AbstractVector{<:Real}}
    D, P = size(y, 1), size(z, 1)
    DiscreteDelaySolution{T, D, P, R, Ay, Az}(y, z, i, t, vars)
end

function Base.getproperty(s::DiscreteDelaySolution{T, D, P}, name::Symbol) where {T, D, P}
    if name === :y
        return DiscreteDataSolution(getfield(s, :_y), getfield(s, :_i), getfield(s, :t))
    elseif name === :z
        return DiscretePhaseSolution(getfield(s, :_z), getfield(s, :_i), getfield(s, :t))
    else
        return getfield(s, name)
    end
end
Base.propertynames(::DiscreteDelaySolution) = (:y, :z, :t, :vars)
Base.length(s::DiscreteDelaySolution) = length(s.t)

# `s(time)` — single (y, z) point at the given time.
function (s::DiscreteDelaySolution{T, D, P})(time::Integer) where {T, D, P}
    idx = _time_index(s.t, time)
    i = getfield(s, :_i)
    yv = SVector{D, T}(view(getfield(s, :_y), :, idx, i))
    zv = SVector{P, T}(view(getfield(s, :_z), :, idx, i))
    return (y = yv, z = zv, t = time)
end
(s::DiscreteDelaySolution{T, D, P, R, Ay, Az})(time::Real) where {T, D, P, R, Ay, Az} = s(floor(Int, time))

# Time-range callables
function (s::DiscreteDelaySolution{T, D, P})(ts::AbstractRange{<:Integer}) where {T, D, P}
    _y, _z = getfield(s, :_y), getfield(s, :_z)
    i = getfield(s, :_i)
    idxs = _time_indices(s.t, ts)
    DiscreteDelaySolution(@view(_y[:, idxs, i:i]), @view(_z[:, idxs, i:i]), 1, ts, s.vars)
end
function (s::DiscreteDelaySolution{T, D, P})(ts::AbstractRange) where {T, D, P}
    _y, _z = getfield(s, :_y), getfield(s, :_z)
    i = getfield(s, :_i)
    idxs = _time_indices(s.t, ts)
    DiscreteDelaySolution(
        reshape(_y[:, idxs, i], D, length(idxs), 1),
        reshape(_z[:, idxs, i], P, length(idxs), 1),
        1, ts, s.vars
    )
end


#=================================#
#= EnsembleDelaySolution         =#
#=================================#

"""
    EnsembleDelaySolution{T, D, P, R, Ay, Az}

Collection of independent stochastic realizations from a
[`DelayDynamicalSystem`](@ref). Returned by `trajectory(sys, h; ...)` and
`solve(EnsembleProblem(...); ...)`.

Storage layout (private, `(D, n_t, n_traj)` — dims × time × trajectory):

- `sol._y::Ay`  — data backing store (type-stable concrete array)
- `sol._z::Az`  — phase backing store
- `sol.t::R`    — shared time indices (default `0:horizon`)
- `sol.vars`    — which original data dims appear in `y`

# Interface

```julia
sol.y                   # EnsembleDataSolution — data component
sol.z                   # EnsemblePhaseSolution — phase component
sol.y[k]                # DiscreteDataSolution — trajectory k (enables sol.y[k](ts))
sol.y[k1:k2]            # EnsembleDataSolution view, trajectory subset (zero-copy)
sol.y[end]              # last trajectory
sol.y(t)                # Vector{SVector{D,T}} — cross-traj slice at t
sol.y(t1:t2)            # EnsembleDataSolution, time subset
sol[k]                  # DiscreteDelaySolution — k-th trajectory (lazy, zero-alloc)
sol[k1:k2]              # EnsembleDelaySolution — trajectory subset (zero-copy)
sol[end]                # last trajectory
sol(t)                  # EnsembleSlice — time slice
sol(t1:t2)              # EnsembleDelaySolution — time subset
Array(sol.y)            # (D, n_t, n_traj) materialized
```

`length(sol)` returns the number of trajectories.
"""
struct EnsembleDelaySolution{T <: AbstractFloat, D, P, R <: AbstractVector{<:Real},
                              Ay <: AbstractArray{T, 3}, Az <: AbstractArray{T, 3}} <: DelaySolution
    _y::Ay
    _z::Az
    t::R
    vars::Vector{Int}
    elapsedTime::Float64
    converged::Bool
end

# Outer constructor: infer T, D, P, Ay, Az from arrays; u vector is no longer pre-built
function EnsembleDelaySolution(y::Ay, z::Az, t::R, vars::Vector{Int},
                                elapsed::Float64 = 0.0, converged::Bool = true) where {
        T <: AbstractFloat, Ay <: AbstractArray{T, 3}, Az <: AbstractArray{T, 3},
        R <: AbstractVector{<:Real}}
    size(y, 2) == size(z, 2) == length(t) || throw(
        DimensionMismatch("y, z, t time dim mismatch: $(size(y,2)), $(size(z,2)), $(length(t))")
    )
    size(y, 3) == size(z, 3) || throw(
        DimensionMismatch("y, z trajectory dim mismatch: $(size(y,3)) vs $(size(z,3))")
    )
    D, P = size(y, 1), size(z, 1)
    EnsembleDelaySolution{T, D, P, R, Ay, Az}(y, z, t, vars, elapsed, converged)
end

function Base.getproperty(sol::EnsembleDelaySolution, name::Symbol)
    name === :y && return EnsembleDataSolution(getfield(sol, :_y), getfield(sol, :t))
    name === :z && return EnsemblePhaseSolution(getfield(sol, :_z), getfield(sol, :t))
    return getfield(sol, name)
end
Base.propertynames(::EnsembleDelaySolution) =
    (:y, :z, :t, :vars, :elapsedTime, :converged)

# Internal raw-array accessors (bypass getproperty for stats/summary functions)
_ydata(sol::EnsembleDelaySolution) = getfield(sol, :_y)
_zdata(sol::EnsembleDelaySolution) = getfield(sol, :_z)

Base.length(sol::EnsembleDelaySolution) = size(getfield(sol, :_y), 3)
Base.lastindex(sol::EnsembleDelaySolution) = length(sol)
Base.eltype(::EnsembleDelaySolution{T}) where {T} = T
Base.iterate(sol::EnsembleDelaySolution, state = 1) =
    state > length(sol) ? nothing : (sol[state], state + 1)
# n_traj is the natural "length"; size(sol) removed to avoid (n_t, n_traj) confusion

# Time-index lookup. For regular ranges, use closed-form arithmetic (avoids
# floating-point equality failures for non-exact values like 0.3 in 0:0.1:1).
# Falls back to approximate linear search for arbitrary AbstractVector axes.
function _time_index(t_axis::AbstractRange, time)
    s = step(t_axis)
    i = round(Int, (time - first(t_axis)) / s) + 1
    checkbounds(Bool, t_axis, i) && t_axis[i] ≈ time && return i
    throw(ArgumentError("time $time not in saved time axis $(t_axis)"))
end
function _time_index(t_axis::AbstractVector, time)
    i = findfirst(t -> t ≈ time, t_axis)
    isnothing(i) && throw(ArgumentError("time $time not in saved time axis $(t_axis)"))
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

# Single trajectory: construct DiscreteDelaySolution lazily (no pre-built u vector)
function Base.getindex(sol::EnsembleDelaySolution, k::Int)
    1 ≤ k ≤ length(sol) || throw(BoundsError(sol, k))
    DiscreteDelaySolution(getfield(sol, :_y), getfield(sol, :_z), k, sol.t, sol.vars)
end

# Trajectory range: zero-copy EnsembleDelaySolution view
function Base.getindex(sol::EnsembleDelaySolution, ks::AbstractRange)
    EnsembleDelaySolution(
        @view(_ydata(sol)[:, :, ks]), @view(_zdata(sol)[:, :, ks]),
        sol.t, sol.vars
    )
end

# Time-range callable: integer range → zero-copy; float range → allocates
function (sol::EnsembleDelaySolution)(ts::AbstractRange{<:Integer})
    y_raw, z_raw = _ydata(sol), _zdata(sol)
    idxs = _time_indices(sol.t, ts)
    EnsembleDelaySolution(@view(y_raw[:, idxs, :]), @view(z_raw[:, idxs, :]), ts, sol.vars)
end
function (sol::EnsembleDelaySolution)(ts::AbstractRange)
    y_raw, z_raw = _ydata(sol), _zdata(sol)
    idxs = _time_indices(sol.t, ts)
    EnsembleDelaySolution(y_raw[:, idxs, :], z_raw[:, idxs, :], ts, sol.vars)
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

function (sol::EnsembleDelaySolution{T, D, P})(time::Integer) where {T, D, P}
    idx = _time_index(sol.t, time)
    y_raw = _ydata(sol)
    z_raw = _zdata(sol)
    n_traj = length(sol)
    y_vec = [SVector{D, T}(view(y_raw, :, idx, k)) for k in 1:n_traj]
    z_vec = [SVector{P, T}(view(z_raw, :, idx, k)) for k in 1:n_traj]
    return EnsembleSlice{T, D, P}(y_vec, z_vec, Int(time))
end
(sol::EnsembleDelaySolution{T, D, P, R, Ay, Az})(time::Real) where {T, D, P, R, Ay, Az} = sol(floor(Int, time))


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
struct DelayEnsembleStatistic{T <: AbstractFloat, D, P, R <: AbstractVector{<:Real}}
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
#= DelaySummaryStatistics             =#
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

