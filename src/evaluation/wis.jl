## Weighted interval score ##

"""
    interval_score(y, l, u, α) -> Real

Single-interval score (Bracher et al. 2021): width of the `(1-α)` predictive
interval `[l, u]` plus over/under-coverage penalties. The special case `α=1`
collapses to the median absolute error `|m - y|` with `l = m = u`.
"""
function interval_score(y::Real, l::Real, u::Real, α::Real)
    0 < α ≤ 1 || throw(ArgumentError("α must satisfy 0 < α ≤ 1, got $α"))
    l ≤ u || throw(ArgumentError("Interval must satisfy l ≤ u."))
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
        w::Function = α -> α / 2
)
    length(α) == length(unique(α)) || throw(ArgumentError("Repeated α value(s)."))
    1 ∉ α || throw(ArgumentError("Do not include median (α = 1) in α list."))
    length(α) == length(l) == length(u) ||
        throw(DimensionMismatch("α, l, u must have equal length."))

    K = length(α)
    αs = [α; 1]
    ls = [l; m]
    us = [u; m]

    return inv(K + 1 / 2) * sum(w.(αs) .* interval_score.(y, ls, us, αs))
end

## Trajectory-aware entry points ##

const DEFAULT_SIG = [0.1:0.1:0.9; 0.95; 0.98]

# Normalize any _Input to a StateSpaceSet (T × Do), warning for raw AbstractMatrix
# (treated as T × Do / row-major).
_wis_to_sss(X::StateSpaceSet) = X
_wis_to_sss(X::RowVecs) = StateSpaceSet(X)
_wis_to_sss(X::ColVecs) = StateSpaceSet(X)
_wis_to_sss(X::AbstractVector{<:AbstractVector}) = StateSpaceSet(X)
function _wis_to_sss(X::AbstractMatrix{<:Real})
    @warn "Passing a raw `AbstractMatrix` for x_true is ambiguous. " *
          "Use `StateSpaceSet(X)` (times × dims) or `ColVecs(X)` (dims × times) " *
          "to suppress this warning."
    return StateSpaceSet(X)
end

"""
    wis(x_true, x̂; sig=…, w=…) -> StateSpaceSet

Compute WIS against ensemble forecast `x̂`. `x_true` is any `_Input` in T × Do
orientation (preferably `StateSpaceSet{Do}` of length T). `x_true` can be shorter
than the forecast horizon.

`x̂` is one of:
  - an [`EnsembleDelaySolution`](@ref), scored on `var` (`:y`, the default, or `:z`)
  - `Array(sol; var=:y)`  (D × n_t × n_traj array)
  - a transformed copy:

    y = Array(sol)
    y[2, :, :] .= exp.(y[2, :, :])
    wis(x_true, y)

Returns a `StateSpaceSet{Do}` of length T (each row: WIS scores for all variables).
"""
function wis(
        x_true::_Input,
        x̂::AbstractArray{<:Real, 3};
        sig::AbstractVector{<:Real} = DEFAULT_SIG,
        w::Function = α -> α / 2
)
    x = _wis_to_sss(x_true)
    α = sort(unique(1 .- sig))
    T = length(x)
    Do = length(first(x))
    size(x̂, 1) == Do ||
        throw(DimensionMismatch("x̂ dim 1 (D=$(size(x̂,1))) ≠ Do=$Do from x_true"))
    size(x̂, 2) >= T ||
        throw(DimensionMismatch("x̂ has $(size(x̂,2)) time steps but x_true has $T"))
    out = Matrix{Float64}(undef, T, Do)
    @inbounds for t_idx in 1:T, v in 1:Do

        s = @view x̂[v, t_idx, :]
        m = median(s)
        # A single vectorized quantile() call sorts s once and extracts all K=length(α)
        # order statistics for l and u together, instead of 2K independent scalar
        # quantile() calls each re-sorting s from scratch.
        K = length(α)
        qs = quantile(s, vcat(α ./ 2, 1 .- α ./ 2))
        l = qs[1:K]
        u = qs[(K + 1):end]
        out[t_idx, v] = wis_pointwise(x[t_idx][v], m, l, u, α, w)
    end
    return StateSpaceSet(out)
end

function wis(
        x_true::_Input,
        x̂::EnsembleDelaySolution;
        var::Symbol = :y,
        sig::AbstractVector{<:Real} = DEFAULT_SIG,
        w::Function = α -> α / 2
)
    var in (:y, :z) || throw(ArgumentError("var must be :y or :z, got :$var"))
    wis(x_true, var === :y ? _ydata(x̂) : _zdata(x̂); sig, w)
end

"""
    wis(x_true, x̂; sig=…, w=…) -> Vector{Float64}

Single-variable variant. `x_true` is a length-T vector. `x̂` is the (n_t, n_traj)
slice for one variable (e.g. `Array(sol)[v, :, :]`).
`x_true` can be shorter than n_t. Returns a length-T `Vector{Float64}`.
"""
function wis(
        x_true::AbstractVector{<:Real},
        x̂::AbstractMatrix{<:Real};
        sig::AbstractVector{<:Real} = DEFAULT_SIG,
        w::Function = α -> α / 2
)
    ws = wis(
        StateSpaceSet(reshape(collect(x_true), :, 1)),
        reshape(x̂, 1, size(x̂, 1), size(x̂, 2));
        sig, w
    )
    return getindex.(vec(ws), 1)
end

# Direct scalar entry — bypasses the trajectory machinery.
function wis(
        y::Real, m::Real,
        l::AbstractVector{<:Real}, u::AbstractVector{<:Real},
        α::AbstractVector{<:Real}; w::Function = α -> α / 2
)
    wis_pointwise(y, m, l, u, α, w)
end
