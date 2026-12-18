## Consensus metric spec ##

"""
    AbstractConsensusStatistic

Spec selecting the consensus metric used by [`procrustes`](@ref) /
[`Consensus`](@ref): [`GeometricMedian`](@ref) (default,
robust to an outlier *run*) or [`ArithmeticMean`](@ref).
"""
abstract type AbstractConsensusStatistic end

"""
    GeometricMedian

Selects the Frobenius geometric median (via [`frobenius_median`](@ref)) as the consensus
metric for [`procrustes`](@ref)/[`Consensus`](@ref) — the
default, robust to a single outlier run (an entire embedding whose overall residual disagrees
with the rest). Reflection already handles the more common "mirrored solution" case; see
[`procrustes`](@ref)'s docstring.
"""
struct GeometricMedian <: AbstractConsensusStatistic end

"""
    ArithmeticMean

Selects the arithmetic mean as the consensus metric for
[`procrustes`](@ref)/[`Consensus`](@ref) — fastest, but not
robust to outlier runs.
"""
struct ArithmeticMean <: AbstractConsensusStatistic end

## Spatial (geometric / L1) median ##

"""
    spatial_median(pts; init=mean(pts), maxiter=200, tol=1e-9) -> Vector

Geometric median (L1 median, spatial median) of a collection of equal-length vectors in
ℝⁿ, computed via the Weiszfeld algorithm (Weiszfeld 1937; Ostresh 1978 modification for
iterates that land exactly on a data point). The geometric median minimises the sum of
Euclidean distances ∑ ‖pᵢ − m‖₂. It has a breakdown point of 0.5: it is robust to up
to half the points being arbitrarily far outliers.

`init` seeds the iteration (default: the arithmetic mean). Pass the previous answer when
calling this repeatedly on slowly-changing inputs (e.g. inside an outer fixed-point
iteration) to converge in a handful of steps instead of restarting from scratch each time.

Returns the median as a `Vector{T}` of the same length as each input vector.
`Float16`/`Float32` input is iterated in `Float64`, so the default `tol` stays reachable
for points far from the origin.
"""
function spatial_median(
        pts::AbstractVector{<:AbstractVector{T}};
        init::AbstractVector{T} = mean(pts),
        maxiter::Int = 200,
        tol::Real = 1.0e-9
) where {T <: AbstractFloat}
    isempty(pts) && throw(ArgumentError("pts must be non-empty"))
    # Concrete `Vector{T}` so the loop variable infers
    M = Vector{T}(init)
    for _ in 1:maxiter
        ws = [one(T) / max(norm(p .- M), eps(T)) for p in pts]
        Σw = sum(ws)
        # An explicit loop: a generator `sum` allocated ~5x more here (measured with `@allocated`)
        M_new = zeros(T, length(M))
        for (w, p) in zip(ws, pts)
            M_new .+= w .* p
        end
        M_new ./= Σw
        norm(M_new .- M) < tol && return M_new
        M = M_new
    end
    return M
end

# Float32 spacing at |x| ≳ 100 exceeds the default `tol`, so the iterates never settle.
function spatial_median(pts::AbstractVector{<:AbstractVector{T}};
        init::AbstractVector{T} = mean(pts), kwargs...) where {T <: Union{Float16, Float32}}
    return T.(spatial_median([Float64.(p) for p in pts]; init = Float64.(init), kwargs...))
end

## Frobenius (matrix) median ##

"""
    frobenius_median(Xs; init=mean(Xs), maxiter=200, tol=1e-9) -> Matrix

Geometric median of a set of equal-shape matrices under the Frobenius norm. Each
matrix is treated as a single point in `ℝ^{d⋅n}` and Weiszfeld is applied directly.

`init` seeds the iteration (default: the arithmetic mean); see [`spatial_median`](@ref).
"""
function frobenius_median(Xs::AbstractVector{<:AbstractMatrix{T}};
        init::AbstractMatrix{T} = mean(Xs), maxiter::Int = 200, tol::Real = 1.0e-9) where {T <:
                                                                                           Real}
    M = Matrix{T}(init)    # see spatial_median's identical conversion; same rationale
    d, n = size(M)
    for _ in 1:maxiter
        ws = [one(T) / max(sqrt(sum(abs2, X .- M)), eps(T)) for X in Xs]
        Σw = sum(ws)
        # An explicit loop, as in `spatial_median`
        M_new = zeros(T, d, n)
        for (w, X) in zip(ws, Xs)
            M_new .+= w .* X
        end
        M_new ./= Σw
        norm(M_new .- M) < tol && return M_new
        M = M_new
    end
    return M
end

_consensus_fn(::GeometricMedian) = frobenius_median
_consensus_fn(::ArithmeticMean) = (Xs; init = nothing) -> Statistics.mean(Xs)
