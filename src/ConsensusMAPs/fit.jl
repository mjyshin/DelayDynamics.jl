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
- `consensus::`[`AbstractConsensusStatistic`](@ref)`=GeometricMedian()`: consensus statistic across the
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
        consensus::AbstractConsensusStatistic = GeometricMedian(),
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

    Y_consensus, stability = procrustes(embeddings; statistic = consensus)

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
