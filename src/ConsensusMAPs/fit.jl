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

    # A plain Matrix: `UMAP.transform` needs queries of the fitted data's exact type
    Xm = Matrix(X)

    # One fit: `model.embedding` is the converged embedding; `n_transforms` acts at predict
    if n_embeddings == 1
        model = UMAP.fit(Xm, n_components; kwargs...)
        T = eltype(model.embedding)
        return ConsensusUMAP{T}(model, 1, n_transforms, zeros(T, size(model.embedding, 2)))
    end

    models = [UMAP.fit(Xm, n_components; kwargs...) for _ in 1:n_embeddings]

    T = eltype(models[1].embedding)

    # Each fit's converged embedding represents it (transform only jitters around it)
    embeddings = [Matrix(model.embedding) for model in models]

    Y_consensus, stability = procrustes(embeddings; consensus)

    # Carry the consensus in models[1]; `UMAP.transform` reads only its data, config and
    # knns_dists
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
    # Keywords are picked by name below, so check them all here (an unknown one would be
    # dropped silently)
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

    # The neighbour graph has no randomness: build it once for all fits
    n_neighbors = get(kwargs, :n_neighbors, 10)
    MN_ratio = get(kwargs, :MN_ratio, 0.5)
    FP_ratio = get(kwargs, :FP_ratio, 2.0)
    apply_pca = get(kwargs, :apply_pca, true)
    distance = get(kwargs, :distance, :euclidean)
    prep = ManifoldApproximations._pacmap_graph_prep(
        Xm, n_components; n_neighbors, MN_ratio, FP_ratio, apply_pca, distance
    )

    # Independent optimizations on the shared graph; diversity comes from each `rng` draw
    optimize_kwargs = NamedTuple(
        k => v
    for (k, v) in pairs(kwargs)
    if k in (:init, :MN_ratio, :FP_ratio, :lr, :num_iters, :backend, :snapshots, :rng)
    )
    models = [ManifoldApproximations._pacmap_optimize(prep; optimize_kwargs...)
              for _ in 1:n_embeddings]
    T = eltype(models[1])

    embeddings = [copy(model.Y) for model in models]
    Y_consensus, stability = procrustes(embeddings; consensus)

    # Carry the consensus in models[1]; its preprocessing state does not depend on `Y`
    model1 = models[1]
    base = PaCMAP(
        Y_consensus, model1.X, model1.center, model1.xmin, model1.xmax, model1.basis,
        model1.proj, model1.tree, model1.σ, model1.pairs, model1.n_in, model1.n_neighbors, model1.n_MN,
        model1.n_FP, model1.MN_ratio, model1.FP_ratio, model1.lr, model1.num_iters,
        model1.apply_pca, model1.loss, model1.snapshot_iters, model1.snapshots
    )
    return ConsensusPaCMAP{T}(base, n_embeddings, stability)
end
