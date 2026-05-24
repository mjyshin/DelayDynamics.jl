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
        ws = [one(T) / max(norm(X .- M), eps(T)) for X ∈ Xs]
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
    @assert all(size.(X) .== Ref(size(X[1])))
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


#==================#
#= ConsensusUMAP  =#
#==================#

"""
    ConsensusUMAP{T, U}

A consensus UMAP model: an ensemble of UMAP fits, Procrustes-aligned and summarized
into a single embedding. Wraps an underlying `UMAP.UMAPResult` whose `embedding`
field has been replaced by the consensus; this lets `UMAP.transform` continue to
work unchanged (it only consults `data`, `config`, `embedding`, `knns_dists` —
all of which remain consistent after the swap; see notes in `predict`).

# Fields
- `base`: the underlying `UMAP.UMAPResult` with its `embedding` set to the consensus
- `n_consensus`: number of independent UMAP fits combined
- `n_median`: number of `UMAP.transform` calls medianed per `predict` invocation
- `stability`: per-training-point RMS displacement across the aligned ensemble (a
  diagnostic; length-`n` vector, all zeros when `n_consensus == 1`)
"""
struct ConsensusUMAP{T<:AbstractFloat, U<:UMAP.UMAPResult}
    base::U
    n_consensus::Int
    n_median::Int
    stability::Vector{T}

    function ConsensusUMAP{T}(base::U, n_consensus::Int, n_median::Int, stability::Vector{T}) where {T<:AbstractFloat, U<:UMAP.UMAPResult}
        n_consensus ≥ 1 || throw(ArgumentError("n_consensus must be ≥ 1, got $n_consensus"))
        n_median ≥ 1    || throw(ArgumentError("n_median must be ≥ 1, got $n_median"))
        length(stability) == length(base.embedding) || throw(DimensionMismatch(
            "stability has length $(length(stability)) but base has $(length(base.embedding)) training points"
        ))
        new{T, U}(base, n_consensus, n_median, stability)
    end
end


#====================#
#= Query interface  =#
#====================#

Base.eltype(::ConsensusUMAP{T}) where {T} = T
MultivariateStats.indim(c::ConsensusUMAP) = size(c.base.data, 1)
MultivariateStats.outdim(c::ConsensusUMAP) = length(c.base.embedding[1])

Base.size(c::ConsensusUMAP) = (indim(c), outdim(c))
Base.size(c::ConsensusUMAP, i::Int) = size(c)[i]

function Base.show(io::IO, c::ConsensusUMAP{T}) where {T}
    n = length(c.base.embedding)
    s = round(mean(c.stability); sigdigits=3)
    print(io, "ConsensusUMAP{$T} $(indim(c)) → $(outdim(c)) components ",
        "(n=$n training points, n_consensus=$(c.n_consensus), n_median=$(c.n_median), ",
        "mean stability=$s)")
end


#==================#
#= Fit            =#
#==================#

"""
    fit_consensus_umap(X, n_components=2; n_consensus=1, n_median=1, op=:median, kwargs...)

Fit a [`ConsensusUMAP`](@ref) on data `X` (`D × n`).

# Stochasticity controls
- `n_consensus::Int=1`: number of independent UMAP fits to combine via Procrustes
  consensus (Wang & Mahadevan 2008, Scoccola et al. 2024). Each fit gets a fresh
  random init, so the consensus averages out the basin-to-basin variance.
- `n_median::Int=1`: number of `UMAP.transform` calls medianed per `predict`
  invocation. Smooths the per-call SGD (negative-sampling) noise.
- `op::Symbol=:median`: consensus operator across the `n_consensus` fits. `:median`
  uses the Frobenius geometric median (50% breakdown — recommended); `:mean` uses
  the arithmetic mean.

Remaining kwargs are forwarded to `UMAP.fit`.
"""
function fit_consensus_umap(
    X::AbstractMatrix{<:Real},
    n_components::Int=2;
    n_consensus::Int=1,
    n_median::Int=1,
    op::Symbol=:median,
    kwargs...,
)
    n_consensus ≥ 1 || throw(ArgumentError("n_consensus must be ≥ 1"))
    n_median ≥ 1    || throw(ArgumentError("n_median must be ≥ 1"))

    # Fast path: a single fit with no transform-denoising is just plain UMAP.
    # We wrap it in a ConsensusUMAP shell but keep `umap.embedding` EXACTLY as
    # UMAP.fit returned it — any rescaling here would desynchronize the embedding
    # from UMAP.transform's internal calibration (gradient clip ±4, membership
    # params a,b) and produce noise.
    if n_consensus == 1 && n_median == 1
        u = UMAP.fit(X, n_components; kwargs...)
        T = eltype(u.embedding[1])
        return ConsensusUMAP{T}(u, 1, 1, zeros(T, length(u.embedding)))
    end

    # (1) Run n_consensus independent fits
    umaps = [UMAP.fit(X, n_components; kwargs...) for _ ∈ 1:n_consensus]

    # The element type we'll use for the consensus + stability outputs is whatever
    # UMAP picks for its embedding (currently always Float64 due to spectral init).
    T = eltype(umaps[1].embedding[1])

    # (2) Build a representative matrix-form embedding for each fit. For
    #     `n_median == 1` this is just the trained embedding; for `n_median > 1`
    #     we denoise SGD noise by medianing several transform-style refinements.
    #     Both forms live at UMAP's natural coordinate scale.
    embeddings = if n_median > 1
        [_median_predict_matrix(u, X, n_median) for u ∈ umaps]
    else
        [reduce(hcat, u.embedding) for u ∈ umaps]
    end

    # (3) Consensus across fits. When there's only one fit (n_consensus == 1 but
    #     n_median > 1), skip Procrustes entirely — the median-of-transforms is
    #     already in the fit's natural frame.
    consensus, stability = if n_consensus == 1
        copy(embeddings[1]), zeros(T, size(embeddings[1], 2))
    else
        procrustes(embeddings; op=op)
    end

    # (4) Swap the consensus embedding into a UMAPResult (using umaps[1] as the
    #     carrier — its `data`, `config`, `knns_dists` are read by `UMAP.transform`
    #     and are all consistent with the consensus; `fs_sets` and `graph` are
    #     stored but not consulted by transform).
    #
    # `UMAP.initialize_embedding` does `embed = V[]; push!(embed, …)` and the
    # pushed point is a freshly-built `Vector{T}`. We MUST materialize each column
    # into `Vector{T}` rather than handing over `SubArray` views, or the inner
    # push will fail to convert. (Same root cause as the SubArray issue we hit on
    # `UMAP.transform` dispatch earlier — UMAP's element type must be concrete.)
    consensus_vov = [Vector{T}(emb) for emb ∈ eachcol(consensus)]
    base = UMAP.UMAPResult(
        umaps[1].data,
        consensus_vov,
        umaps[1].config,
        umaps[1].knns_dists,
        umaps[1].fs_sets,
        umaps[1].graph,
    )
    return ConsensusUMAP{T}(base, n_consensus, n_median, stability)
end

"""
    fit(ConsensusUMAP, X; n_components=2, kwargs...) -> ConsensusUMAP

MultivariateStats-compatible entry point. Equivalent to [`fit_consensus_umap`](@ref).

```julia
c = fit(ConsensusUMAP, X; n_components=3, n_consensus=5, n_median=3)
Z = predict(c, X)
```
"""
function MultivariateStats.fit(
    ::Type{ConsensusUMAP},
    X::AbstractMatrix{<:Real};
    n_components::Int=2,
    kwargs...,
)
    return fit_consensus_umap(X, n_components; kwargs...)
end

# One pass of "median of n transforms" on the training data — used by fit only.
function _median_predict_matrix(u::UMAP.UMAPResult, X::AbstractMatrix, n_median::Int)
    stack = [hcat(UMAP.transform(u, _match_umap_dtype(u, X)).embedding...) for _ ∈ 1:n_median]
    # column-wise spatial median
    d, n = size(stack[1])
    out = similar(stack[1])
    samples_buf = Vector{Vector{eltype(stack[1])}}(undef, n_median)
    @inbounds for j ∈ 1:n
        for k ∈ 1:n_median
            samples_buf[k] = stack[k][:, j]
        end
        out[:, j] = spatial_median(samples_buf)
    end
    return out
end

_match_umap_dtype(u::UMAP.UMAPResult, X::AbstractMatrix) =
    X isa typeof(u.data) ? X : convert(typeof(u.data), X)


#==========================#
#= MultivariateStats hook =#
#==========================#

"""
    predict(c::ConsensusUMAP, X) -> Matrix
    predict(c::ConsensusUMAP, x) -> Vector

Embed `X` into the consensus space. With `n_median > 1`, runs `UMAP.transform`
`n_median` times and returns the per-column spatial median to suppress the SGD
negative-sampling noise. With `n_median == 1`, a single transform.

Note that `UMAP.transform` is stochastic even on training data — successive calls
on identical input give slightly different coordinates. The spatial median (per
query column) is a rotation-equivariant L1 estimator of the stationary noise,
strictly more robust than the arithmetic mean (Fletcher et al. 2009).
"""
function MultivariateStats.predict(c::ConsensusUMAP, X::AbstractMatrix{<:Real})
    Xq = _match_umap_dtype(c.base, X)
    if c.n_median == 1
        return reduce(hcat, UMAP.transform(c.base, Xq).embedding)
    end
    return _median_predict_matrix(c.base, Xq, c.n_median)
end

function MultivariateStats.predict(c::ConsensusUMAP, x::AbstractVector{<:Real})
    Xq = _match_umap_dtype(c.base, reshape(x, :, 1))
    if c.n_median == 1
        return UMAP.transform(c.base, Xq).embedding[1]
    end
    samples = [UMAP.transform(c.base, Xq).embedding[1] for _ ∈ 1:c.n_median]
    return spatial_median(samples)
end


#==================================#
#= Backward-compat for raw UMAP   =#
#==================================#
# Kept so direct users of `UMAP.UMAPResult` (e.g. one-shot UMAP.fit then predict)
# still work; the encoder pipeline now always goes through ConsensusUMAP.

function MultivariateStats.predict(umap::UMAP.UMAPResult, X::AbstractMatrix{<:Real})
    Xq = _match_umap_dtype(umap, X)
    return reduce(hcat, UMAP.transform(umap, Xq).embedding)
end
function MultivariateStats.predict(umap::UMAP.UMAPResult, x::AbstractVector{<:Real})
    Xq = _match_umap_dtype(umap, reshape(x, :, 1))
    return UMAP.transform(umap, Xq).embedding[1]
end


#====================================#
#= Encoder helpers (ConsensusUMAP)  =#
#====================================#
# encoder.jl defined these helpers for `UMAP.UMAPResult` already; extend them here
# so the encoder's typed pipeline can carry a `ConsensusUMAP` reducer.

_reducer_outdim(c::ConsensusUMAP) = outdim(c)
_stage_uses_umap(::VarReducer{T, <:ConsensusUMAP}) where {T} = true
_stage_uses_umap(::PhaseReducer{T, <:ConsensusUMAP}) where {T} = true
