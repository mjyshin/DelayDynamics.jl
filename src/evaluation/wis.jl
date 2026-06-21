#===========================#
#= Weighted interval score =#
#===========================#

"""
    interval_score(y, l, u, α) -> Real

Single-interval score (Bracher et al. 2021): width of the `(1-α)` predictive
interval `[l, u]` plus over/under-coverage penalties. The special case `α=1`
collapses to the median absolute error `|m - y|` with `l = m = u`.
"""
function interval_score(y::Real, l::Real, u::Real, α::Real)
    0 < α ≤ 1 || throw(ArgumentError("α must satisfy 0 < α ≤ 1, got $α"))
    l ≤ u     || throw(ArgumentError("Interval must satisfy l ≤ u."))
    if α == 1
        l == u || throw(ArgumentError("For α = 1 (median), l must equal u."))
        return abs(l - y)
    end
    return (u - l) + 2 / α * ((l - y) * (y ≤ l) + (y - u) * (y > u))
end


"""
    wis_pointwise(y, m, l, u, α, w=α->α/2) -> Real

Weighted interval score at a single (variable, time) cell. `m` is the median
forecast, `l`/`u` are vectors of lower/upper quantile bounds for the `K`
prediction intervals corresponding to `α_k`, and `w` is the weight function.
"""
function wis_pointwise(
        y::Real,
        m::Real,
        l::AbstractVector{<:Real},
        u::AbstractVector{<:Real},
        α::AbstractVector{<:Real},
        w::Function = α -> α / 2,
    )
    length(α) == length(unique(α)) || throw(ArgumentError("Repeated α value(s)."))
    1 ∉ α                          || throw(ArgumentError("Do not include median (α = 1) in α list."))
    length(α) == length(l) == length(u) ||
        throw(DimensionMismatch("α, l, u must have equal length."))

    K = length(α)
    αs = [α; 1]
    ls = [l; m]
    us = [u; m]

    return inv(K + 1 / 2) * sum(w.(αs) .* interval_score.(y, ls, us, αs))
end


#=========================================#
#= Trajectory-aware entry points        =#
#=========================================#

const DEFAULT_SIG = [0.1:0.1:0.9; 0.95; 0.98]

"""
    wis(y_true, traj::EnsembleDelaySolution; what=:y, sig=…, w=…) -> Matrix

Compute WIS against the ensemble in `traj`. `y_true` is a `Do × T` matrix.
`what` selects `:y` (data) or `:z` (phase). Returns a `Do × T` matrix of WIS
scores (one score per variable per time step).
"""
function wis(
        y_true::AbstractMatrix,
        traj::EnsembleDelaySolution;
        what::Symbol = :y,
        sig::AbstractVector{<:Real} = DEFAULT_SIG,
        w::Function = α -> α / 2,
    )
    α = sort(unique(1 .- sig))
    Do, T = size(y_true)
    n_traj = length(traj)
    buf = Vector{Float64}(undef, n_traj)   # pre-allocated; reused each (v, t) cell
    out = Matrix{Float64}(undef, Do, T)
    @inbounds for v in 1:Do, t_idx in 1:T
        _traj_samples!(buf, traj, what, v, t_idx)
        m = quantile(buf, 0.5)
        l = quantile.(Ref(buf), α ./ 2)
        u = quantile.(Ref(buf), 1 .- α ./ 2)
        out[v, t_idx] = wis_pointwise(y_true[v, t_idx], m, l, u, α, w)
    end
    return out
end

"""
    wis(y_true, traj::EnsembleDelaySolution; what=:y, var=1, sig=…, w=…) -> Vector

Single-variable variant. `y_true` is a length-`T` vector; `var` selects which
data/phase dimension to score. Returns a length-`T` vector.
"""
function wis(
        y_true::AbstractVector,
        traj::EnsembleDelaySolution;
        what::Symbol = :y,
        var::Int = 1,
        sig::AbstractVector{<:Real} = DEFAULT_SIG,
        w::Function = α -> α / 2,
    )
    α = sort(unique(1 .- sig))
    T = length(y_true)
    n_traj = length(traj)
    buf = Vector{Float64}(undef, n_traj)
    out = Vector{Float64}(undef, T)
    @inbounds for t_idx in 1:T
        _traj_samples!(buf, traj, what, var, t_idx)
        m = quantile(buf, 0.5)
        l = quantile.(Ref(buf), α ./ 2)
        u = quantile.(Ref(buf), 1 .- α ./ 2)
        out[t_idx] = wis_pointwise(y_true[t_idx], m, l, u, α, w)
    end
    return out
end

# Direct scalar entry — bypasses the trajectory machinery.
wis(
    y::Real, m::Real,
    l::AbstractVector{<:Real}, u::AbstractVector{<:Real},
    α::AbstractVector{<:Real}; w::Function = α -> α / 2
) =
    wis_pointwise(y, m, l, u, α, w)


#==========================#
#= Sample extraction     =#
#==========================#

# Write n_traj samples into pre-allocated `buf` — no allocation in the hot loop.
# Storage layout (D, n_t, n_traj): variable dim is first, time second, traj third.
function _traj_samples!(buf::Vector{Float64}, traj::EnsembleDelaySolution,
                         what::Symbol, var::Int, t_idx::Int)
    arr = what === :y ? _ydata(traj) :
        what === :z ? _zdata(traj) :
        throw(ArgumentError("`what` must be :y or :z, got $what"))
    @inbounds for k in eachindex(buf)
        buf[k] = arr[var, t_idx, k]
    end
end
