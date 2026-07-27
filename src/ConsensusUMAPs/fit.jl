## fit ##

"""
    fit(ConsensusUMAP, X, n_components=2; n_consensus=1, n_median=1, metric=GeometricMedian(), kwargs...)

Fit a [`ConsensusUMAP`](@ref) on data `X` (`D × n`). MultivariateStats-style entry
point — analogous to `fit(PCA, X)` and `fit(DiffusionMap, X)`.

`n_components` is a positional argument with default 2.

# Stochasticity controls
- `n_consensus::Int=1`: number of independent UMAP fits to combine via Procrustes
  consensus (Wang & Mahadevan 2008, ICML). Each fit gets a fresh random init, so the
  consensus averages out basin-to-basin variance.
- `n_median::Int=1`: number of `UMAP.transform` calls medianed per `predict`
  invocation. Smooths the per-call SGD (negative-sampling) noise.
- `metric::`[`ConsensusMetric`](@ref)`=GeometricMedian()`: consensus metric across the
  `n_consensus` fits. `GeometricMedian()` uses the Frobenius geometric median (50%
  breakdown — recommended). `ArithmeticMean()` uses the arithmetic mean.

Remaining kwargs are forwarded to `UMAP.fit`.

```julia
c = fit(ConsensusUMAP, X)                        # 2 components (default)
c = fit(ConsensusUMAP, X, 3; n_consensus=5, n_median=3)
Z = predict(c, X)
```
"""
function fit(
        ::Type{ConsensusUMAP},
        X::AbstractMatrix{<:Real},
        n_components::Int = 2;
        n_consensus::Int = 1,
        n_median::Int = 1,
        metric::ConsensusMetric = GeometricMedian(),
        kwargs...
)
    n_consensus ≥ 1 || throw(ArgumentError("n_consensus must be ≥ 1"))
    n_median ≥ 1 || throw(ArgumentError("n_median must be ≥ 1"))

    # Materialize to a plain Matrix. UMAP.jl's `transform` requires future queries to have
    # the *exact* concrete type of the fitted `result.data` (see `_match_umap_dtype` in
    # predict.jl). Fitting directly on whatever AbstractMatrix the caller passed in (often
    # a SubArray view from the encoder's zero-copy predict path) would bake that view's
    # specific type into every future `predict` call. Most such calls pass a different
    # concrete array type, and would then fail to dispatch into `UMAP.transform` at all.
    Xm = Matrix(X)

    # Fast path: a single fit. `umap.embedding` IS the converged training embedding.
    # UMAP.fit runs hundreds of SGD epochs (move_ref=true). Transform runs 30 at lr/4
    # with the reference frozen. There is no benefit to running transform n_median times
    # here. n_median is stored and applied at predict time only.
    if n_consensus == 1
        u = UMAP.fit(Xm, n_components; kwargs...)
        T = eltype(u.embedding[1])
        return ConsensusUMAP{T}(u, 1, n_median, zeros(T, length(u.embedding)))
    end

    # (1) Run n_consensus independent fits
    umaps = [UMAP.fit(Xm, n_components; kwargs...) for _ in 1:n_consensus]

    # The element type we'll use for the consensus + stability outputs is whatever
    # UMAP picks for its embedding (currently always Float64 due to spectral init).
    T = eltype(umaps[1].embedding[1])

    # (2) Use the converged trained embedding for each fit. n_median only applies
    #     at predict time. Transform jitters around umap.embedding, so the fit
    #     embedding itself is already the right representative.
    embeddings = [reduce(hcat, u.embedding) for u in umaps]

    # (3) GPA consensus across fits.
    consensus, stability = procrustes(embeddings; metric = metric)

    # (4) Swap the consensus embedding into a UMAPResult (using umaps[1] as the
    #     carrier). Its `data`, `config`, `knns_dists` are read by `UMAP.transform`
    #     and are all consistent with the consensus. `fs_sets` and `graph` are
    #     stored but not consulted by transform.
    #
    # `UMAP.initialize_embedding` does `embed = V[]; push!(embed, …)`, and the
    # pushed point is a freshly-built `Vector{T}`. Each column MUST be materialized
    # into `Vector{T}` rather than handing over `SubArray` views, or the inner
    # push will fail to convert.
    consensus_vov = [Vector{T}(emb) for emb in eachcol(consensus)]
    base = UMAP.UMAPResult(
        umaps[1].data,
        consensus_vov,
        umaps[1].config,
        umaps[1].knns_dists,
        umaps[1].fs_sets,
        umaps[1].graph
    )
    return ConsensusUMAP{T}(base, n_consensus, n_median, stability)
end
