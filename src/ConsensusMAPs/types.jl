## ConsensusUMAP ##

"""
    ConsensusUMAP{T, U}

A consensus UMAP model. It is an ensemble of UMAP fits, Procrustes-aligned and
summarized into a single embedding. Wraps an underlying `UMAP.UMAPResult` whose
`embedding` field has been replaced by the consensus. This lets `UMAP.transform`
continue to work unchanged: it only consults `data`, `config`, `embedding`,
`knns_dists`, all of which remain consistent after the swap (see notes in `predict`).

# Type parameters
- `T`: floating-point precision of the embedding.
- `U`: concrete `UMAP.UMAPResult` type carried inside.

# Fields
- `base`: the underlying `UMAP.UMAPResult` with its `embedding` set to the consensus
- `n_embeddings`: number of independent UMAP fits combined
- `n_transforms`: number of `UMAP.transform` calls medianed per `predict` invocation
- `stability`: per-training-point RMS displacement across the aligned ensemble (a
  diagnostic; length-`n` vector, all zeros when `n_embeddings == 1`)
"""
struct ConsensusUMAP{T <: AbstractFloat, U <: UMAP.UMAPResult}
    base::U
    n_embeddings::Int
    n_transforms::Int
    stability::Vector{T}

    function ConsensusUMAP{T}(base::U, n_embeddings::Int, n_transforms::Int,
            stability::Vector{T}) where {T <: AbstractFloat, U <: UMAP.UMAPResult}
        n_embeddings ≥ 1 ||
            throw(ArgumentError("n_embeddings must be ≥ 1, got $n_embeddings"))
        n_transforms ≥ 1 ||
            throw(ArgumentError("n_transforms must be ≥ 1, got $n_transforms"))
        length(stability) == size(base.embedding, 2) || throw(
            DimensionMismatch(
            "stability has length $(length(stability)) but base has $(size(base.embedding, 2)) training points"
        )
        )
        return new{T, U}(base, n_embeddings, n_transforms, stability)
    end
end

## Query interface ##

Base.eltype(::ConsensusUMAP{T}) where {T} = T

"""
    indim(model::ConsensusUMAP) -> Int

Ambient input dimension (number of rows in the training data).
"""
indim(model::ConsensusUMAP) = size(model.base.data, 1)

"""
    outdim(model::ConsensusUMAP) -> Int

Number of embedding components produced by `predict`.
"""
outdim(model::ConsensusUMAP) = size(model.base.embedding, 1)

Base.size(model::ConsensusUMAP) = (indim(model), outdim(model))
Base.size(model::ConsensusUMAP, i::Int) = size(model)[i]

function Base.show(io::IO, model::ConsensusUMAP{T}) where {T}
    n = size(model.base.embedding, 2)
    s = round(mean(model.stability); sigdigits = 3)
    return print(
        io, "ConsensusUMAP{$T} $(indim(model)) → $(outdim(model)) components ",
        "(n=$n training points, n_embeddings=$(model.n_embeddings), n_transforms=$(model.n_transforms), ",
        "mean stability=$s)"
    )
end
