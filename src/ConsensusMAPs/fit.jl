## fit ##

"""
    fit(ConsensusUMAP, X, n_components=2; n_embeddings=1, n_transforms=1, consensus=GeometricMedian(), kwargs...)

Fit a [`ConsensusUMAP`](@ref) on data `X` (`D × n`). MultivariateStats-style entry
point — analogous to `fit(PCA, X)` and `fit(DiffusionMap, X)`.

`n_components` is a positional argument with default 2.

# Stochasticity controls
- `n_embeddings::Int=1`: number of independent UMAP fits to combine via Procrustes
  consensus (Wang & Mahadevan 2008, ICML). Each fit gets a fresh random init, so the
  consensus averages out basin-to-basin variance.
- `n_transforms::Int=1`: number of `UMAP.transform` calls medianed per `predict`
  invocation. Smooths the per-call SGD (negative-sampling) noise.
- `consensus::`[`AbstractConsensus`](@ref)`=GeometricMedian()`: consensus statistic across the
  `n_embeddings` fits. `GeometricMedian()` uses the Frobenius geometric median (50%
  breakdown — recommended). `ArithmeticMean()` uses the arithmetic mean.

Remaining kwargs are forwarded to `UMAP.fit`.

```julia
model = fit(ConsensusUMAP, X)                        # 2 components (default)
model = fit(ConsensusUMAP, X, 3; n_embeddings=5, n_transforms=3)
Z = predict(model, X)
```
"""
function fit(
        ::Type{ConsensusUMAP},
        X::AbstractMatrix{<:Real},
        n_components::Int = 2;
        n_embeddings::Int = 1,
        n_transforms::Int = 1,
        consensus::AbstractConsensus = GeometricMedian(),
        kwargs...
)
    n_embeddings ≥ 1 || throw(ArgumentError("n_embeddings must be ≥ 1"))
    n_transforms ≥ 1 || throw(ArgumentError("n_transforms must be ≥ 1"))

    # Materialize to a plain Matrix. UMAP.jl's `transform` requires future queries to have
    # the *exact* concrete type of the fitted `result.data` (see `_match_umap_dtype` in
    # predict.jl). Fitting directly on whatever AbstractMatrix the caller passed in (often
    # a SubArray view from the encoder's zero-copy predict path) would bake that view's
    # specific type into every future `predict` call. Most such calls pass a different
    # concrete array type, and would then fail to dispatch into `UMAP.transform` at all.
    Xm = Matrix(X)

    # Fast path: a single fit. `model.embedding` IS the converged training embedding.
    # UMAP.fit runs hundreds of SGD epochs (move_ref=true). Transform runs 30 at lr/4
    # with the reference frozen. There is no benefit to running transform n_transforms times
    # here. n_transforms is stored and applied at predict time only.
    if n_embeddings == 1
        model = UMAP.fit(Xm, n_components; kwargs...)
        T = eltype(model.embedding)
        return ConsensusUMAP{T}(model, 1, n_transforms, zeros(T, size(model.embedding, 2)))
    end

    # (1) Run n_embeddings independent fits
    models = [UMAP.fit(Xm, n_components; kwargs...) for _ in 1:n_embeddings]

    # The element type we'll use for the consensus + stability outputs is whatever
    # UMAP picks for its embedding (Float32 as of UMAP.jl 0.3).
    T = eltype(models[1].embedding)

    # (2) Use the converged trained embedding for each fit. n_transforms only applies
    #     at predict time. Transform jitters around model.embedding, so the fit
    #     embedding itself is already the right representative. `UMAPResult.embedding` is
    #     already an `n_components × n` Matrix (UMAP.jl ≥0.3 — 0.2's Vector-of-Vectors
    #     representation, which needed `reduce(hcat, ...)` here, is gone); `Matrix(...)`
    #     below only guards against a non-concrete wrapper type, not a shape change.
    embeddings = [Matrix(model.embedding) for model in models]

    # (3) GPA consensus across fits.
    Y_consensus, stability = procrustes(embeddings; consensus)

    # (4) Swap the consensus embedding into a UMAPResult (using models[1] as the
    #     carrier). Its `data`, `config`, `knns_dists` are read by `UMAP.transform`
    #     and are all consistent with the consensus. `fs_sets` and `graph` are
    #     stored but not consulted by transform. `consensus` is already the `n_components
    #     × n` Matrix `UMAPResult.embedding` expects — no reshaping needed.
    base = UMAP.UMAPResult(
        models[1].data,
        Matrix{T}(Y_consensus),
        models[1].config,
        models[1].knns_dists,
        models[1].fs_sets,
        models[1].graph
    )
    return ConsensusUMAP{T}(base, n_embeddings, n_transforms, stability)
end

"""
    fit(ConsensusPaCMAP, X, n_components=2; n_embeddings=1, consensus=GeometricMedian(), kwargs...)

Fit a [`ConsensusPaCMAP`](@ref) on data `X` (`D × n`). MultivariateStats-style entry
point — analogous to `fit(PCA, X)` and `fit(ConsensusUMAP, X)`.

`n_components` is a positional argument with default 2.

# Stochasticity controls
- `n_embeddings::Int=1`: number of independent PaCMAP fits to combine via Procrustes
  consensus (Wang & Mahadevan 2008, ICML). With PaCMAP's default `init=PCAInit()`, each
  fit's diversity comes entirely from its mid-near/further-point pair *sampling* — unlike
  UMAP's SGD, PaCMAP's optimization is deterministic full-batch gradient descent given a
  fixed pair set, so successive `fit(PaCMAP, …)` calls here diverge only because each one
  draws fresh pairs from `Random.default_rng()` (or whatever `rng=` is forwarded).
- `consensus::`[`AbstractConsensus`](@ref)`=GeometricMedian()`: as in `fit(ConsensusUMAP, …)`.

Remaining kwargs are forwarded to `fit(PaCMAP, …)`.

```julia
model = fit(ConsensusPaCMAP, X)                        # 2 components (default)
model = fit(ConsensusPaCMAP, X, 3; n_embeddings=5)
Z = predict(model, X)
```
"""
function fit(
        ::Type{ConsensusPaCMAP},
        X::AbstractMatrix{<:Real},
        n_components::Int = 2;
        n_embeddings::Int = 1,
        consensus::AbstractConsensus = GeometricMedian(),
        kwargs...
)
    n_embeddings ≥ 1 || throw(ArgumentError("n_embeddings must be ≥ 1"))

    T0 = float(eltype(X))
    Xm = X isa Matrix{T0} ? X : Matrix{T0}(X)

    # Fast path: a single fit — no alignment/consensus needed.
    if n_embeddings == 1
        model = fit(PaCMAP, Xm, n_components; kwargs...)
        T = eltype(model)
        return ConsensusPaCMAP{T}(model, 1, zeros(T, size(model.Y, 2)))
    end

    if haskey(kwargs, :pairs) && !isnothing(kwargs[:pairs])
        throw(ArgumentError(
            "pairs=<...> pins every one of the n_embeddings=$n_embeddings fits to an " *
            "identical graph — including identical mid-near/further pairs, the one thing " *
            "that's supposed to differ per fit — producing n_embeddings identical " *
            "embeddings; omit pairs= (or use n_embeddings=1) for a genuine consensus."
        ))
    end
    # Unlike the n_embeddings==1 fast path above (which forwards `kwargs...` straight into
    # `fit(PaCMAP, ...)` and lets ITS signature reject an unrecognized keyword), this branch
    # picks individual keywords out of `kwargs` by name below rather than splatting the whole
    # bag into one call — so an unrecognized keyword here would otherwise be silently dropped
    # instead of erroring. Check every key against the full set `fit(PaCMAP, ...)` accepts
    # (minus `pairs`, already handled above) before proceeding.
    _valid_pacmap_kwargs = (
        :n_neighbors, :MN_ratio, :FP_ratio, :lr, :num_iters, :apply_pca, :init,
        :rng, :distance, :backend, :snapshots
    )
    for k in keys(kwargs)
        k === :pairs || k in _valid_pacmap_kwargs ||
            throw(ArgumentError(
                "unrecognized keyword `$k` — fit(ConsensusPaCMAP, ...) forwards keywords to " *
                "fit(PaCMAP, ...), whose valid keywords are $(_valid_pacmap_kwargs)"
            ))
    end

    # (1) Build the neighbor graph ONCE — deterministic given (X, n_neighbors, MN_ratio,
    #     FP_ratio, apply_pca), no RNG involved anywhere in it (see
    #     `PaCMAPs._pacmap_graph_prep`'s own docstring) — and reuse it across all
    #     `n_embeddings` fits below, instead of rebuilding it (the dominant cost of a PaCMAP
    #     fit — k-NN tree construction and search) `n_embeddings` times over for a result
    #     that's provably identical every time.
    n_neighbors = get(kwargs, :n_neighbors, 10)
    MN_ratio = get(kwargs, :MN_ratio, 0.5)
    FP_ratio = get(kwargs, :FP_ratio, 2.0)
    apply_pca = get(kwargs, :apply_pca, true)
    distance = get(kwargs, :distance, :euclidean)
    prep = PaCMAPs._pacmap_graph_prep(
        Xm, n_components; n_neighbors, MN_ratio, FP_ratio, apply_pca, distance
    )

    # (2) Run n_embeddings independent optimizations against the shared graph — cross-fit
    #     diversity still comes entirely from each call's own fresh mid-near/further-point
    #     draw (via `rng`, threaded through exactly as `fit(PaCMAP, ...)` itself would),
    #     matching this function's own docstring claim about where diversity comes from.
    #     `n_neighbors`/`apply_pca`/`distance` are consumed by `prep` above, not forwarded
    #     again here — `_pacmap_optimize` has no use for them (they don't affect anything it
    #     does).
    optimize_kwargs = NamedTuple(
        k => v
    for (k, v) in pairs(kwargs)
    if k in (:init, :MN_ratio, :FP_ratio, :lr, :num_iters, :backend, :snapshots, :rng)
    )
    models = [PaCMAPs._pacmap_optimize(prep; optimize_kwargs...) for _ in 1:n_embeddings]
    T = eltype(models[1])

    # (2) GPA consensus across fits' training embeddings.
    embeddings = [copy(model.Y) for model in models]
    Y_consensus, stability = procrustes(embeddings; consensus)

    # (3) Swap the consensus embedding into a PaCMAP (using models[1] as the carrier —
    #     X/tree/center/xmin/xmax/basis/proj/pairs/hyperparameters are all training-preprocessing
    #     artifacts, unaffected by which Y is stored, so PaCMAPs.predict keeps working
    #     unmodified on the swapped struct).
    model1 = models[1]
    base = PaCMAP(
        Y_consensus, model1.X, model1.center, model1.xmin, model1.xmax, model1.basis,
        model1.proj, model1.tree, model1.σ, model1.pairs, model1.n_in, model1.n_neighbors, model1.n_MN,
        model1.n_FP, model1.MN_ratio, model1.FP_ratio, model1.lr, model1.num_iters,
        model1.apply_pca, model1.loss, model1.snapshot_iters, model1.snapshots
    )
    return ConsensusPaCMAP{T}(base, n_embeddings, stability)
end
