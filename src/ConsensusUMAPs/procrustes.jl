#==========================#
#= Procrustes alignment   =#
#==========================#

"""
    align(X_src, X_tgt) -> Matrix

Optimal orthogonal Procrustes rotation of `X_src` onto `X_tgt`. Reflection (improper
rotation) is suppressed by flipping the last singular axis when `det(R) < 0`. The two
embeddings must share the same shape.
"""
function align(X_src::AbstractMatrix{T}, X_tgt::AbstractMatrix{T}) where {T<:Real}
    F = svd(X_tgt * X_src')
    R = F.V * F.U'
    if det(R) < 0
        V = copy(F.V)
        V[:, end] .*= -1
        R = V * F.U'
    end
    return R * X_src
end

"""
    spatial_median(samples; maxiter=200, tol=1e-9) -> Vector

Weiszfeld iteration for the geometric (spatial) L1-median of a set of points in
`ℝᵈ`. `samples` is a `Vector{<:AbstractVector{T}}`; returns the unique minimizer of
`Σᵢ ‖y − xᵢ‖₂`. Breakdown point 0.5 (vs. 0 for the arithmetic mean).
"""
function spatial_median(samples::AbstractVector{V}; maxiter::Int=200, tol::Real=1e-9) where {T<:Real, V<:AbstractVector{T}}
    y = mean(samples)
    for _ ∈ 1:maxiter
        ws = [one(T) / max(norm(s .- y), eps(T)) for s ∈ samples]
        Σw = sum(ws)
        y_new = sum(w .* s for (w, s) ∈ zip(ws, samples)) ./ Σw
        norm(y_new .- y) < tol && return y_new
        y = y_new
    end
    return y
end

"""
    frobenius_median(Xs; maxiter=200, tol=1e-9) -> Matrix

Geometric median of a set of equal-shape matrices under the Frobenius norm. Each
matrix is treated as a single point in `ℝ^{d⋅n}` and Weiszfeld is applied directly.
"""
function frobenius_median(Xs::AbstractVector{<:AbstractMatrix{T}}; maxiter::Int=200, tol::Real=1e-9) where {T<:Real}
    M = mean(Xs)
    for _ ∈ 1:maxiter
        ws = [one(T) / max(sqrt(sum(abs2, X .- M)), eps(T)) for X ∈ Xs]
        Σw = sum(ws)
        M_new = sum(w .* X for (w, X) ∈ zip(ws, Xs)) ./ Σw
        norm(M_new .- M) < tol && return M_new
        M = M_new
    end
    return M
end

"""
    procrustes(X; iterations=1_000, tol=1e-9, op=:median) -> (consensus, stability)

Generalized Procrustes analysis (Gower 1975, Goodall 1991) of a collection `X` of
equal-shape embeddings. Each `X[i]` is centered and scale-normalized; the iteration
aligns every embedding to a running reference and updates the reference to the
*consensus* of the aligned embeddings until convergence. Scale is then restored via
the **geometric mean of `σᵢ`** (Dryden–Mardia §7.2 — robust to a single outlier
large-spread run, unlike the arithmetic `mean(σᵢ)`).

Physical scale matters here: the consensus is consumed as the fixed reference
embedding inside `UMAP.transform`'s SGD optimizer, whose gradient clip (±4) and
membership-function `(a, b)` are calibrated to UMAP's natural coordinate spread.
A unit-norm consensus would be dwarfed by the per-step updates and produce noise.

- `op = :median` (default, recommended): Frobenius geometric median — robust to a
  single fit landing in a basin-swapped / mirrored solution (Fletcher et al. 2009).
- `op = :mean`: arithmetic mean — fastest, but breakdown 0; only safe when all fits
  land in the same basin.

Returns:
- `consensus`: consensus embedding at physical UMAP scale (`geomean(σᵢ) · M_shape
  + mean(μᵢ)` where `M_shape` is the unit-norm Procrustes mean).
- `stability`: length-`n` vector of per-point RMS displacements (in physical
  UMAP units, scaled the same as `consensus`).
"""
function procrustes(
    X::AbstractVector{<:AbstractMatrix{T}};
    iterations::Int=1_000,
    tol::Real=1e-9,
    op::Symbol=:median,
) where {T<:Real}
    all(size.(X) .== Ref(size(X[1]))) || throw(DimensionMismatch(
        "All embeddings must have the same shape; got sizes $(unique(size.(X)))"
    ))
    op ∈ (:mean, :median) || throw(ArgumentError("op must be :mean or :median, got $op"))

    # (1) Center + scale-normalize each embedding (the standard Procrustes "shape"
    #     preprocessing — Dryden-Mardia §7.2)
    μ = mean.(X, dims=2)
    Xc = [x .- m for (x, m) ∈ zip(X, μ)]
    σ = norm.(Xc)
    Xn = [x ./ s for (x, s) ∈ zip(Xc, σ)]

    consensus = op === :median ? frobenius_median : Statistics.mean

    # (2) GPA iteration to convergence (works in unit-norm "shape space")
    X_ref = copy(Xn[1])
    for _ ∈ 1:iterations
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
    @inbounds for j ∈ 1:n
        s = zero(T)
        for x ∈ X_aln
            for i ∈ 1:d
                s += (x[i, j] - M_shape[i, j])^2
            end
        end
        stability[j] = σ_cons * sqrt(s / length(X_aln))
    end

    return X_cons, stability
end
