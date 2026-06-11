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
- `n_median::Int=1`: number of `UMAP.transform` calls medianed per `predict`
  invocation. Smooths the per-call SGD (negative-sampling) noise.
- `op::Symbol=:median`: consensus operator across the `n_consensus` fits. `:median`
  uses the Frobenius geometric median (50% breakdown — recommended); `:mean` uses
  the arithmetic mean.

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
        op::Symbol = :median,
        kwargs...,
    )
    n_consensus ≥ 1 || throw(ArgumentError("n_consensus must be ≥ 1"))
    n_median ≥ 1 || throw(ArgumentError("n_median must be ≥ 1"))

    # Fast path: a single fit. `umap.embedding` IS the converged training embedding —
    # UMAP.fit runs hundreds of SGD epochs (move_ref=true); transform runs 30 at lr/4
    # with the reference frozen. No benefit to running transform n_median times here;
    # n_median is stored and applied at predict time only.
    if n_consensus == 1
        u = UMAP.fit(X, n_components; kwargs...)
        T = eltype(u.embedding[1])
        return ConsensusUMAP{T}(u, 1, n_median, zeros(T, length(u.embedding)))
    end

    # (1) Run n_consensus independent fits
    umaps = [UMAP.fit(X, n_components; kwargs...) for _ in 1:n_consensus]

    # The element type we'll use for the consensus + stability outputs is whatever
    # UMAP picks for its embedding (currently always Float64 due to spectral init).
    T = eltype(umaps[1].embedding[1])

    # (2) Use the converged trained embedding for each fit. n_median only applies
    #     at predict time — transform jitters around umap.embedding, so the fit
    #     embedding itself is already the right representative.
    embeddings = [reduce(hcat, u.embedding) for u in umaps]

    # (3) GPA consensus across fits.
    consensus, stability = procrustes(embeddings; op = op)

    # (4) Swap the consensus embedding into a UMAPResult (using umaps[1] as the
    #     carrier — its `data`, `config`, `knns_dists` are read by `UMAP.transform`
    #     and are all consistent with the consensus; `fs_sets` and `graph` are
    #     stored but not consulted by transform).
    #
    # `UMAP.initialize_embedding` does `embed = V[]; push!(embed, …)` and the
    # pushed point is a freshly-built `Vector{T}`. We MUST materialize each column
    # into `Vector{T}` rather than handing over `SubArray` views, or the inner
    # push will fail to convert.
    consensus_vov = [Vector{T}(emb) for emb in eachcol(consensus)]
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

function _median_predict_matrix(u::UMAP.UMAPResult, X::AbstractMatrix, n_median::Int)
    stack = cat(
        [hcat(UMAP.transform(u, _match_umap_dtype(u, X)).embedding...) for _ in 1:n_median]...,
        dims = 3,
    )
    return dropdims(median(stack; dims = 3), dims = 3)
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
`n_median` times and returns the coordinate-wise median across those runs to
suppress SGD negative-sampling noise. With `n_median == 1`, a single call.
"""
function predict(c::ConsensusUMAP, X::AbstractMatrix{<:Real})
    Xq = _match_umap_dtype(c.base, X)
    if c.n_median == 1
        return reduce(hcat, UMAP.transform(c.base, Xq).embedding)
    end
    return _median_predict_matrix(c.base, Xq, c.n_median)
end

predict(c::ConsensusUMAP, x::AbstractVector{<:Real}) =
    vec(predict(c, reshape(x, :, 1)))
