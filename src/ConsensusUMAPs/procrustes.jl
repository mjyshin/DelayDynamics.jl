## Consensus metric spec ##

"""
    ConsensusMetric

Spec selecting the consensus metric used by [`procrustes`](@ref) /
`fit(ConsensusUMAP, …)`: [`GeometricMedian`](@ref) (default, robust) or
[`ArithmeticMean`](@ref).
"""
abstract type ConsensusMetric end

"""
    GeometricMedian

Selects the Frobenius geometric median (via [`frobenius_median`](@ref)) as the consensus
metric for [`procrustes`](@ref)/`fit(ConsensusUMAP, …)` — the default, robust to a single
outlier run.
"""
struct GeometricMedian <: ConsensusMetric end

"""
    ArithmeticMean

Selects the arithmetic mean as the consensus metric for
[`procrustes`](@ref)/`fit(ConsensusUMAP, …)` — fastest, but not robust to outlier runs.
"""
struct ArithmeticMean <: ConsensusMetric end

# Resolved lazily so `frobenius_median` (defined below) is in scope at call time.
_consensus_fn(::GeometricMedian) = frobenius_median
_consensus_fn(::ArithmeticMean) = Statistics.mean

## Spatial (geometric / L1) median ##

"""
    spatial_median(pts; maxiter=200, tol=1e-9) -> Vector

Geometric median (L1 median, spatial median) of a collection of equal-length vectors in
ℝⁿ, computed via the Weiszfeld algorithm. The geometric median minimises the sum of
Euclidean distances ∑ ‖pᵢ − m‖₂. It has a breakdown point of 0.5: it is robust to up
to half the points being arbitrarily far outliers.

Returns the median as a `Vector{T}` of the same length as each input vector.
"""
function spatial_median(
        pts::AbstractVector{<:AbstractVector{T}};
        maxiter::Int = 200,
        tol::Real = 1.0e-9
) where {T <: AbstractFloat}
    isempty(pts) && throw(ArgumentError("pts must be non-empty"))
    M = mean(pts)
    for _ in 1:maxiter
        ws = [one(T) / max(norm(p .- M), eps(T)) for p in pts]
        Σw = sum(ws)
        M_new = sum(w .* p for (w, p) in zip(ws, pts)) ./ Σw
        norm(M_new .- M) < tol && return M_new
        M = M_new
    end
    return M
end

## Procrustes alignment ##

"""
    align(X_src, X_tgt) -> Matrix

Optimal orthogonal Procrustes rotation of `X_src` onto `X_tgt`. Reflection (improper
rotation) is suppressed by flipping the last singular axis when `det(R) < 0`. The two
embeddings must share the same shape.
"""
function align(X_src::AbstractMatrix{T}, X_tgt::AbstractMatrix{T}) where {T <: Real}
    F = svd(X_tgt * X_src')
    R = F.U * F.V'
    if det(R) < 0
        U = copy(F.U)
        U[:, end] .*= -1
        R = U * F.V'
    end
    return R * X_src
end

"""
    frobenius_median(Xs; maxiter=200, tol=1e-9) -> Matrix

Geometric median of a set of equal-shape matrices under the Frobenius norm. Each
matrix is treated as a single point in `ℝ^{d⋅n}` and Weiszfeld is applied directly.
"""
function frobenius_median(Xs::AbstractVector{<:AbstractMatrix{T}};
        maxiter::Int = 200, tol::Real = 1.0e-9) where {T <: Real}
    M = mean(Xs)
    for _ in 1:maxiter
        ws = [one(T) / max(sqrt(sum(abs2, X .- M)), eps(T)) for X in Xs]
        Σw = sum(ws)
        M_new = sum(w .* X for (w, X) in zip(ws, Xs)) ./ Σw
        norm(M_new .- M) < tol && return M_new
        M = M_new
    end
    return M
end

"""
    procrustes(X; iterations=1_000, tol=1e-9, metric=GeometricMedian()) -> (consensus, stability)

Generalized Procrustes analysis (Gower 1975, Goodall 1991) of a collection `X` of
equal-shape embeddings. Each `X[i]` is centered and scale-normalized. The iteration
aligns every embedding to a running reference, then updates the reference to the
*consensus* of the aligned embeddings, until convergence. Scale is then restored via
the **geometric mean of `σᵢ`** (Dryden–Mardia §7.2). This is robust to a single
outlier large-spread run, unlike the arithmetic `mean(σᵢ)`.

Physical scale matters here. The consensus is consumed as the fixed reference
embedding inside `UMAP.transform`'s SGD optimizer, whose gradient clip (±4) and
membership-function `(a, b)` are calibrated to UMAP's natural coordinate spread.
A unit-norm consensus would be dwarfed by the per-step updates and produce noise.

- `metric = GeometricMedian()` (default, recommended): Frobenius geometric median.
  Robust to a single fit landing in a basin-swapped or mirrored solution (Fletcher
  et al. 2009).
- `metric = ArithmeticMean()`: arithmetic mean. Fastest, but breakdown 0. Only safe
  when all fits land in the same basin.

Returns:
- `consensus`: consensus embedding at physical UMAP scale (`geomean(σᵢ) · M_shape
  + mean(μᵢ)` where `M_shape` is the unit-norm Procrustes mean).
- `stability`: length-`n` vector of per-point RMS displacements (in physical
  UMAP units, scaled the same as `consensus`).
"""
function procrustes(
        X::AbstractVector{<:AbstractMatrix{T}};
        iterations::Int = 1_000,
        tol::Real = 1.0e-9,
        metric::ConsensusMetric = GeometricMedian()
) where {T <: Real}
    all(size.(X) .== Ref(size(X[1]))) || throw(
        DimensionMismatch(
        "All embeddings must have the same shape; got sizes $(unique(size.(X)))"
    )
    )

    # (1) Center + scale-normalize each embedding (the standard Procrustes "shape"
    #     preprocessing — Dryden-Mardia §7.2)
    μ = mean.(X, dims = 2)
    Xc = [x .- m for (x, m) in zip(X, μ)]
    σ = norm.(Xc)
    Xn = [x ./ s for (x, s) in zip(Xc, σ)]

    consensus = _consensus_fn(metric)

    # (2) GPA iteration to convergence (works in unit-norm "shape space")
    X_ref = copy(Xn[1])
    for _ in 1:iterations
        X_aln = align.(Xn, Ref(X_ref))
        X_ref′ = consensus(X_aln)
        X_ref′ ./= norm(X_ref′)
        Δ = norm(X_ref′ .- X_ref)
        X_ref = X_ref′
        Δ < tol && break
    end

    # (3) Final alignment + unit-norm shape consensus
    X_aln = align.(Xn, Ref(X_ref))
    M_shape = consensus(X_aln)
    M_shape ./= norm(M_shape)

    # (4) Restore physical scale & translation
    #     - σ_consensus = geomean(σᵢ): robust to outlier large-spread runs (Dryden-Mardia)
    #     - μ_consensus = mean(μᵢ): UMAP centers don't have heavy-tailed variation
    σ_cons = exp(mean(log.(σ)))
    μ_cons = mean(μ)    # (d × 1) vector of column means
    X_cons = σ_cons .* M_shape .+ μ_cons

    # (5) Per-point stability: RMS displacement across aligned runs, expressed in
    #     physical units (same scale as X_cons). The aligned X_aln live in unit-norm
    #     shape space, so we rescale before measuring displacement.
    d, n = size(M_shape)
    stability = Vector{T}(undef, n)
    @inbounds for j in 1:n
        s = zero(T)
        for x in X_aln
            for i in 1:d
                s += (x[i, j] - M_shape[i, j])^2
            end
        end
        stability[j] = σ_cons * sqrt(s / length(X_aln))
    end

    return X_cons, stability
end
