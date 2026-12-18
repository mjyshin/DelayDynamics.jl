## Solution types ##
#
# Results of `trajectory()` and `solve()`:
#   DelaySolution         — one trajectory, or one ensemble statistic over time
#   EnsembleDelaySolution — many trajectories, stored dims × time × trajectory
#   EnsembleDelaySummary  — `EnsembleSummary(sol)`

"""
    AbstractDelaySolution

Supertype of [`DelaySolution`](@ref) and [`EnsembleDelaySolution`](@ref).
"""
abstract type AbstractDelaySolution end

## DelaySolution ##

"""
    DelaySolution{T, D, P, R, Sy, Sz} <: AbstractDelaySolution

One trajectory (from `solve(prob)`, or `sol.u[k]` of an ensemble), or one statistic of an
ensemble over time (`mean(sol)`, `quantile(sol, q)`, …).

```julia
sol.y           # StateSpaceSet{D, T}: the data rows `save_idxs` at each saved time
sol.z           # StateSpaceSet{P, T}: the phase point at each saved time
sol.t           # saved times
sol.save_idxs   # the data rows in `y`
sol.retcode     # SciMLBase.ReturnCode.T
sol(t)          # (; y, z, t) at time t (a non-integer t floor-rounds)
sol(ts)         # DelaySolution on the saved times `ts`
```
"""
struct DelaySolution{T <: AbstractFloat, D, P, R <: AbstractVector{<:Real},
    Sy <: StateSpaceSet{D, T}, Sz <: StateSpaceSet{P, T}} <: AbstractDelaySolution
    y::Sy
    z::Sz
    t::R
    save_idxs::Vector{Int}
    retcode::SciMLBase.ReturnCode.T

    function DelaySolution(y::Sy, z::Sz, t::R, save_idxs::AbstractVector{Int},
            retcode::SciMLBase.ReturnCode.T = SciMLBase.ReturnCode.Success) where {
            T, D, P, R <: AbstractVector{<:Real}, Sy <: StateSpaceSet{D, T},
            Sz <: StateSpaceSet{P, T}}
        length(y) == length(z) == length(t) || throw(DimensionMismatch(
            "y, z and t have $(length(y)), $(length(z)) and $(length(t)) time points"))
        length(save_idxs) == D || throw(DimensionMismatch(
            "save_idxs has $(length(save_idxs)) rows but y has dimension $D"))
        return new{T, D, P, R, Sy, Sz}(y, z, t, Vector{Int}(save_idxs), retcode)
    end
end

# From dims × time matrices
function DelaySolution(Y::AbstractMatrix{T}, Z::AbstractMatrix{T}, t, save_idxs,
        retcode = SciMLBase.ReturnCode.Success) where {T}
    DelaySolution(_cols_sss(Y), _cols_sss(Z), t, save_idxs, retcode)
end

# The columns of a dims × time matrix as the points of a StateSpaceSet
_cols_sss(A::AbstractMatrix) = StateSpaceSet(permutedims(A); warn = false)

Base.eltype(::DelaySolution{T}) where {T} = T

function (s::DelaySolution)(time::Integer)
    i = _time_index(s.t, time)
    return (y = s.y[i], z = s.z[i], t = time)
end
(s::DelaySolution)(time::Real) = s(floor(Int, time))

function (s::DelaySolution)(ts::AbstractRange)
    i = _time_indices(s.t, ts)
    return DelaySolution(s.y[i], s.z[i], ts, s.save_idxs, s.retcode)
end

## EnsembleDelaySolution ##

# The trajectories of an ensemble, built from its 3-D arrays when indexed
struct _Trajectories{T, D, P, R, Ay <: AbstractArray{T, 3}, Az <: AbstractArray{T, 3}} <:
       AbstractVector{DelaySolution{T, D, P, R}}
    Y::Ay
    Z::Az
    t::R
    save_idxs::Vector{Int}
end

Base.size(u::_Trajectories) = (size(u.Y, 3),)
Base.IndexStyle(::Type{<:_Trajectories}) = IndexLinear()
function Base.getindex(u::_Trajectories, k::Int)
    @boundscheck checkbounds(u, k)
    return DelaySolution(u.Y[:, :, k], u.Z[:, :, k], u.t, u.save_idxs)
end

"""
    EnsembleDelaySolution{T, D, P, R, Ay, Az} <: AbstractDelaySolution

Independent realizations of a [`DelayDynamicalSystem`](@ref), returned by
`trajectory(sys, h; …)` and `solve(EnsembleProblem(…); …)`. The field names follow
SciMLBase's `EnsembleSolution`.

```julia
sol.u[k]            # DelaySolution of trajectory k
length(sol.u)       # number of trajectories
sol.t               # saved times
sol.save_idxs       # the data rows in `y`
sol(t)              # (; y, z, t): StateSpaceSets of every trajectory's point at time t
sol(ts)             # EnsembleDelaySolution on the saved times `ts` (a range with the saved step)
Array(sol; var=:y)  # dims × time × trajectory array of `y` (or `:z`)
mean(sol), median(sol), var(sol), std(sol), quantile(sol, q)   # DelaySolution
plot(sol, :y)       # median, quantile ribbons, samples (needs Plots.jl)
```

`sol.u[k]` copies trajectory `k` out of the dims × time × trajectory arrays the rollout
writes, so a rollout pays for no per-trajectory containers. With
`trajectory(…; save_predictive = true)`, the bands of `y` (`median`, `quantile`, `wis`,
`plot`) come from the saved predictives and need fewer trajectories; see [`trajectory`](@ref).

These statistics are the model's forecast moments and quantiles in raw `y` units, at every
horizon; a one-step forecast is the solve of `DiscreteProblem(rule, y0, 1)`. Under the
default randomized quasi-Monte Carlo `sampler`, `mean` and `var` are unbiased estimates,
usually with a lower variance than independent draws give. A draw outside the transform's
image is `NaN` and makes `mean` `NaN`; a `bound` on [`Embedding`](@ref) avoids it.
`quantile` needs no moment estimate.
"""
struct EnsembleDelaySolution{T, D, P, R, Ay, Az, Pr} <: AbstractDelaySolution
    u::_Trajectories{T, D, P, R, Ay, Az}
    t::R
    save_idxs::Vector{Int}
    elapsedTime::Float64
    converged::Bool
    predictive::Pr
end

"""
    _Predictive

Each trajectory's one-step predictive at each saved time, recorded by
`trajectory(…; save_predictive = true)`, for the rows `pos` of `y` (data rows `idxs`):
Normal components with means `μ` and sds `σ`, in transformed units `u`
(components × rows × saved times × trajectories; `NaN` past a trajectory's components and
at times with none). `transform` maps quantiles to raw units.
"""
struct _Predictive{T, A <: AbstractArray{T, 4}, Tr}
    μ::A
    σ::A
    pos::Vector{Int}
    idxs::Vector{Int}
    transform::Tr
end

_saved_times(::Nothing, i) = nothing
function _saved_times(pr::_Predictive, i)
    sub(A) = i isa AbstractRange ? view(A, :, :, i, :) : A[:, :, i, :]
    _Predictive(sub(pr.μ), sub(pr.σ), pr.pos, pr.idxs, pr.transform)
end

function EnsembleDelaySolution(Y::AbstractArray{T, 3}, Z::AbstractArray{T, 3}, t,
        save_idxs::AbstractVector{Int}, elapsed::Real = 0.0,
        converged::Bool = true, predictive = nothing) where {T <: AbstractFloat}
    size(Y, 2) == size(Z, 2) == length(t) || throw(DimensionMismatch(
        "Y, Z and t have $(size(Y, 2)), $(size(Z, 2)) and $(length(t)) time points"))
    size(Y, 3) == size(Z, 3) || throw(DimensionMismatch(
        "Y and Z have $(size(Y, 3)) and $(size(Z, 3)) trajectories"))
    size(Y, 1) == length(save_idxs) || throw(DimensionMismatch(
        "save_idxs has $(length(save_idxs)) rows but Y has $(size(Y, 1))"))
    rows = Vector{Int}(save_idxs)
    u = _Trajectories{T, size(Y, 1), size(Z, 1), typeof(t), typeof(Y), typeof(Z)}(
        Y, Z, t, rows)
    return EnsembleDelaySolution(u, t, rows, Float64(elapsed), converged, predictive)
end

Base.eltype(::EnsembleDelaySolution{T}) where {T} = T

_ydata(sol::EnsembleDelaySolution) = sol.u.Y
_zdata(sol::EnsembleDelaySolution) = sol.u.Z

"""
    Array(sol::EnsembleDelaySolution; var=:y) -> Array{T, 3}

The dims × time × trajectory array of the data `y` (`var=:y`) or the phase point `z`
(`var=:z`).
"""
function Base.Array(sol::EnsembleDelaySolution; var::Symbol = :y)
    var in (:y, :z) || throw(ArgumentError("var must be :y or :z, got :$var"))
    return collect(var === :y ? _ydata(sol) : _zdata(sol))
end

function (sol::EnsembleDelaySolution)(time::Integer)
    i = _time_index(sol.t, time)
    return (y = _cols_sss(view(_ydata(sol), :, i, :)),
        z = _cols_sss(view(_zdata(sol), :, i, :)), t = time)
end
(sol::EnsembleDelaySolution)(time::Real) = sol(floor(Int, time))

function (sol::EnsembleDelaySolution)(ts::AbstractRange)
    i = _time_indices(sol.t, ts)
    Y, Z = _ydata(sol), _zdata(sol)
    sub = i isa AbstractRange ? (view(Y, :, i, :), view(Z, :, i, :)) :
          (Y[:, i, :], Z[:, i, :])
    return EnsembleDelaySolution(sub..., ts, sol.save_idxs, sol.elapsedTime, sol.converged,
        _saved_times(sol.predictive, i))
end

## Time lookup ##

# For regular ranges, closed-form arithmetic, which avoids floating-point equality
# failures for values like 0.3 in 0:0.1:1. Other axes use an approximate linear search.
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

# Integer axis and range with a matching step: a UnitRange (zero-copy views)
function _time_indices(t_axis::AbstractRange{<:Integer}, ts::AbstractRange{<:Integer})
    i1 = _time_index(t_axis, first(ts))
    i2 = _time_index(t_axis, last(ts))
    step(ts) == step(t_axis) ||
        throw(ArgumentError("Range step $(step(ts)) ≠ saved axis step $(step(t_axis))"))
    return i1:i2
end

# Float ranges or non-matching steps: a Vector{Int} (an integer axis floor-rounds each time)
function _time_indices(t_axis::AbstractVector, ts::AbstractRange)
    eltype(t_axis) <: Integer && return [_time_index(t_axis, floor(Int, t)) for t in ts]
    return [_time_index(t_axis, t) for t in ts]
end

## Ensemble statistics ##

# Reduce the trajectory dimension of a dims × time × trajectory array to dims × time
_over_trajectories(f, A::AbstractArray{<:Any, 3}) = dropdims(f(A; dims = 3); dims = 3)

function _quantile_over_trajectories(A::AbstractArray{T, 3}, q::Real) where {T}
    out = Matrix{T}(undef, size(A, 1), size(A, 2))
    for j in axes(A, 2), i in axes(A, 1)

        out[i, j] = quantile(view(A, i, j, :), q)
    end
    return out
end

# A per-time statistic of the ensemble, as a DelaySolution
function _statistic(f, sol::EnsembleDelaySolution)
    DelaySolution(f(_ydata(sol)), f(_zdata(sol)), sol.t, sol.save_idxs)
end

function Statistics.mean(sol::EnsembleDelaySolution)
    _statistic(A -> _over_trajectories(mean, A), sol)
end
function Statistics.median(sol::EnsembleDelaySolution)
    sol.predictive === nothing || return quantile(sol, 0.5)
    _statistic(A -> _over_trajectories(median, A), sol)
end
function Statistics.var(sol::EnsembleDelaySolution; corrected::Bool = true)
    _statistic(A -> _over_trajectories((a; dims) -> var(a; dims, corrected), A), sol)
end
function Statistics.std(sol::EnsembleDelaySolution; corrected::Bool = true)
    _statistic(A -> _over_trajectories((a; dims) -> std(a; dims, corrected), A), sol)
end
function Statistics.quantile(sol::EnsembleDelaySolution, q::Real)
    sol.predictive === nothing &&
        return _statistic(A -> _quantile_over_trajectories(A, q), sol)
    return DelaySolution(_y_quantiles(sol, [q])[:, :, 1],
        _quantile_over_trajectories(_zdata(sol), q), sol.t, sol.save_idxs)
end

## Quantiles from a recorded predictive ##

# Quantiles of `y` at the levels `τ` (rows × saved times × levels): where a predictive was
# recorded, those of the equal-weight mixture over trajectories of each one's predictive;
# elsewhere, those of the trajectories' values
function _y_quantiles(sol::EnsembleDelaySolution{T}, τ::AbstractVector{<:Real}) where {T}
    Y = _ydata(sol)
    Q = Array{T}(undef, size(Y, 1), size(Y, 2), length(τ))
    for j in axes(Y, 2), i in axes(Y, 1)

        Q[i, j, :] .= quantile(view(Y, i, j, :), τ)
    end
    pr = sol.predictive
    pr === nothing && return Q
    for (r, i) in enumerate(pr.pos)
        rising = _rising(pr, r, T)
        for j in axes(Y, 2)
            d = _mixture(view(pr.μ, :, r, j, :), view(pr.σ, :, r, j, :))
            d === nothing && continue
            qu = reshape(T[quantile(d, rising ? p : 1 - p) for p in τ], 1, :)
            Q[i, j, :] .= vec(_inverse!(qu, pr.transform, [pr.idxs[r]]; warn = false))
        end
    end
    return Q
end

# The mixture over trajectories (columns) of each one's finite components, with equal
# weight per trajectory; `nothing` if no trajectory has one
function _mixture(μ::AbstractMatrix{T}, σ::AbstractMatrix{T}) where {T}
    n = count(k -> isfinite(μ[1, k]), axes(μ, 2))
    n == 0 && return nothing
    components, weights = Normal{T}[], T[]
    for k in axes(μ, 2)
        c = count(isfinite, view(μ, :, k))
        for i in 1:c
            push!(components, Normal(μ[i, k], σ[i, k]))
            push!(weights, one(T) / (n * c))
        end
    end
    return MixtureModel(components, weights)
end

# Whether the inverse transform of row `r` increases, probed at the smallest and largest
# recorded means; `true` when they map to one value
function _rising(pr::_Predictive, r::Int, ::Type{T}) where {T}
    m = filter(isfinite, view(pr.μ, :, r, :, :))
    isempty(m) && return true
    A = T[minimum(m) maximum(m)]
    _inverse!(A, pr.transform, [pr.idxs[r]]; warn = false)
    return !(A[1, 2] < A[1, 1])
end

# `f` applied to quantiles at symmetric ascending levels (last dimension), reordered when `f`
# decreases; a non-monotone `f` cannot map quantiles
function _map_quantiles(f, Q::AbstractArray{T, 3}) where {T}
    f === identity && return Q
    out = similar(Q)
    for j in axes(Q, 2), i in axes(Q, 1)

        v = f.(view(Q, i, j, :))
        out[i, j, :] .= issorted(v) ? v :
                        issorted(v; rev = true) ? reverse(v) :
                        throw(ArgumentError("transform must be monotone to map the " *
                                            "quantiles of a recorded predictive"))
    end
    return out
end
function Statistics.quantile(sol::EnsembleDelaySolution, qs::AbstractVector)
    [quantile(sol, q) for q in qs]
end

function StatsBase.mean_and_var(sol::EnsembleDelaySolution; corrected::Bool = true)
    (mean = mean(sol), var = var(sol; corrected))
end
function StatsBase.mean_and_std(sol::EnsembleDelaySolution; corrected::Bool = true)
    (mean = mean(sol), std = std(sol; corrected))
end

## EnsembleDelaySummary ##

"""
    EnsembleDelaySummary{S, R}

Summary of an [`EnsembleDelaySolution`](@ref), returned by `EnsembleSummary(sol)`. The
field names follow SciMLBase's `EnsembleSummary`; each statistic is a
[`DelaySolution`](@ref).

```julia
summ.u       # mean          (summ.u.y, summ.u.z)
summ.v       # variance
summ.med     # median
summ.qlow    # lower quantile (quantiles[1], default 0.05)
summ.qhigh   # upper quantile (quantiles[2], default 0.95)
summ.t, summ.num_monte, summ.elapsedTime, summ.converged
```
"""
struct EnsembleDelaySummary{S <: DelaySolution, R <: AbstractVector}
    t::R
    u::S
    v::S
    med::S
    qlow::S
    qhigh::S
    num_monte::Int
    elapsedTime::Float64
    converged::Bool
end

"""
    EnsembleSummary(sol::EnsembleDelaySolution, t=sol.t; quantiles=[0.05, 0.95])
        -> EnsembleDelaySummary

Summarize the ensemble at the saved times `t` (a range of saved times, or `sol.t`). `med`,
`qlow` and `qhigh` of `y` come from the saved predictives where `sol` has them
(`save_predictive = true` in [`trajectory`](@ref)).
"""
function SciMLBase.EnsembleSummary(
        sol::EnsembleDelaySolution, t = sol.t; quantiles::AbstractVector = [0.05, 0.95])
    length(quantiles) == 2 || throw(ArgumentError(
        "quantiles must have 2 entries (low, high), got $(length(quantiles))"))
    t == sol.t || t isa AbstractRange ||
        throw(ArgumentError("t must be sol.t or a range of saved times, got $(typeof(t))"))
    sub = t == sol.t ? sol : sol(t)
    return EnsembleDelaySummary(t, mean(sub), var(sub), median(sub),
        quantile(sub, quantiles[1]), quantile(sub, quantiles[2]),
        length(sol.u), sol.elapsedTime, sol.converged)
end
