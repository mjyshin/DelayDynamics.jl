#======================#
#= Fit / predict      =#
#======================#

"""
    fit(ConsensusUMAP, X, n_components=2; n_consensus=1, n_median=1, op=:median, kwargs...)

Fit a [`ConsensusUMAP`](@ref) on data `X` (`D × n`). MultivariateStats-style entry
point — analogous to `fit(PCA, X)` and `fit(DiffusionMap, X)`.

`n_components` is a positional argument with default 2.

# Stochasticity controls
- `n_consensus::Int=1`: number of independent UMAP fits to combine via Procrustes
  consensus (Wang & Mahadevan 2008, ICML). Each fit gets a fresh random init, so the
  consensus averages out basin-to-basin variance.
- `n_median::Int=1`: number of `UMAP.transform` calls medianed per `transform`
  invocation. Smooths the per-call SGD (negative-sampling) noise.
- `op::Symbol=:median`: consensus operator across the `n_consensus` fits. `:median`
  uses the Frobenius geometric median (50% breakdown — recommended); `:mean` uses
  the arithmetic mean.

Remaining kwargs are forwarded to `UMAP.fit`.

```julia
c = fit(ConsensusUMAP, X)                        # 2 components (default)
c = fit(ConsensusUMAP, X, 3; n_consensus=5, n_median=3)
Z = transform(c, X)
```
"""
function fit(
    ::Type{ConsensusUMAP},
    X::AbstractMatrix{<:Real},
    n_components::Int=2;
    n_consensus::Int=1,
    n_median::Int=1,
    op::Symbol=:median,
    kwargs...,
)
    n_consensus ≥ 1 || throw(ArgumentError("n_consensus must be ≥ 1"))
    n_median    ≥ 1 || throw(ArgumentError("n_median must be ≥ 1"))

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
    # push will fail to convert.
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

# One pass of "median of n transforms" on the training data — used by fit only.
function _median_predict_matrix(u::UMAP.UMAPResult, X::AbstractMatrix, n_median::Int)
    stack = [hcat(UMAP.transform(u, _match_umap_dtype(u, X)).embedding...) for _ ∈ 1:n_median]
    # column-wise spatial median
    n = size(stack[1], 2)
    out = similar(stack[1])
    samples_buf = Vector{Vector{eltype(stack[1])}}(undef, n_median)
    @inbounds for j ∈ 1:n
        for k ∈ 1:n_median
            samples_buf[k] = view(stack[k], :, j)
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
function predict(c::ConsensusUMAP, X::AbstractMatrix{<:Real})
    Xq = _match_umap_dtype(c.base, X)
    if c.n_median == 1
        return reduce(hcat, UMAP.transform(c.base, Xq).embedding)
    end
    return _median_predict_matrix(c.base, Xq, c.n_median)
end

function predict(c::ConsensusUMAP, x::AbstractVector{<:Real})
    Xq = _match_umap_dtype(c.base, reshape(x, :, 1))
    if c.n_median == 1
        return UMAP.transform(c.base, Xq).embedding[1]
    end
    samples = [UMAP.transform(c.base, Xq).embedding[1] for _ ∈ 1:c.n_median]
    return spatial_median(samples)
end

#=========================#
#= transform — primary API =#
#=========================#

"""
    transform(c::ConsensusUMAP, X) -> Matrix
    transform(c::ConsensusUMAP, x) -> Vector

Primary out-of-sample embedding method. Equivalent to [`predict`](@ref) and follows
the MLJ / UMAP.jl convention for unsupervised dimensionality reduction.
"""
transform(c::ConsensusUMAP, X::AbstractMatrix{<:Real}) = predict(c, X)
transform(c::ConsensusUMAP, x::AbstractVector{<:Real}) = predict(c, x)
