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

Selects the Frobenius geometric median (each embedding is one point) as the consensus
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

## Geometric median ##

# Geometric median of equal-shape arrays (vectors or matrices; a matrix is one point in
# ℝ^{d⋅n}, so the norm is Frobenius), by the Weiszfeld algorithm (Weiszfeld 1937), with
# Ostresh's (1978) floor for an iterate on a data point. It minimizes ∑ ‖Xᵢ − M‖ and is
# robust to up to half the points being outliers. `init` seeds it: pass the previous
# answer inside an outer fixed-point loop to converge in a few steps. It runs in the
# element type of `Xs`; `procrustes` promotes Float32 data to Float64 before the call.
function _geometric_median(Xs::AbstractVector{<:AbstractArray{T, N}};
        init::AbstractArray{T, N} = mean(Xs), maxiter::Int = 200,
        tol::Real = 1.0e-9) where {T <: Real, N}
    isempty(Xs) && throw(ArgumentError("Xs must be non-empty"))
    length(Xs) == 2 && return Array{T, N}(mean(Xs))    # every point between two is a median
    M = Array{T, N}(init)    # concrete, so the loop variable infers
    for _ in 1:maxiter
        ws = [one(T) / max(sqrt(sum(abs2, X .- M)), eps(T)) for X in Xs]
        Σw = sum(ws)
        # An explicit loop: a generator `sum` allocated ~5x more (measured with `@allocated`)
        M_new = zeros(T, size(M))
        for (w, X) in zip(ws, Xs)
            M_new .+= w .* X
        end
        M_new ./= Σw
        norm(M_new .- M) < tol && return M_new
        M = M_new
    end
    return M
end

# The consensus of aligned embeddings under each statistic
_consensus(::GeometricMedian, Xs; init = mean(Xs)) = _geometric_median(Xs; init)
_consensus(::ArithmeticMean, Xs; init = nothing) = mean(Xs)
