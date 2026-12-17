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

## ConsensusPaCMAP ##

"""
    ConsensusPaCMAP{T, K}

A consensus PaCMAP model. It is an ensemble of PaCMAP fits, Procrustes-aligned and
summarized into a single embedding. Wraps an underlying `PaCMAP` whose `Y` field has been
replaced by the consensus. `predict` reuses `ManifoldApproximations.predict` on `base` unchanged: it only
consults `X`, `tree`, `center`/`xmin`/`xmax`/`basis`, `pairs`, and the hyperparameter fields,
none of which are affected by swapping `Y`.

Unlike [`ConsensusUMAP`](@ref), there is no `n_transforms` field. `ManifoldApproximations.predict` re-optimizes
via deterministic full-batch Adam against a fixed (non-random) neighbor-pair set, so repeated
calls on the same input are bit-identical — there is no per-call noise to median away. All of
this type's stochasticity control is at *fit* time, via `n_embeddings` (each independent fit's
diversity comes from its mid-near/further-point pair *sampling*, not from the optimization
itself — see `fit(ConsensusPaCMAP, …)`'s docstring).

# Type parameters
- `T`: floating-point precision of the embedding.
- `K`: the k-NN tree type carried inside the wrapped `PaCMAP`.

# Fields
- `base`: the underlying `PaCMAP` with its `Y` set to the consensus.
- `n_embeddings`: number of independent PaCMAP fits combined.
- `stability`: per-training-point RMS displacement across the aligned ensemble (a
  diagnostic; length-`n` vector, all zeros when `n_embeddings == 1`).
"""
struct ConsensusPaCMAP{T <: AbstractFloat, K}
    base::PaCMAP{T, K}
    n_embeddings::Int
    stability::Vector{T}

    function ConsensusPaCMAP{T}(base::PaCMAP{T, K}, n_embeddings::Int,
            stability::Vector{T}) where {T <: AbstractFloat, K}
        n_embeddings ≥ 1 ||
            throw(ArgumentError("n_embeddings must be ≥ 1, got $n_embeddings"))
        length(stability) == size(base.Y, 2) || throw(
            DimensionMismatch(
            "stability has length $(length(stability)) but base has $(size(base.Y, 2)) training points"
        )
        )
        return new{T, K}(base, n_embeddings, stability)
    end
end

## Query interface ##

Base.eltype(::ConsensusPaCMAP{T}) where {T} = T

"""
    indim(model::ConsensusPaCMAP) -> Int

Ambient input dimension of the wrapped [`PaCMAP`](@ref) fit.
"""
indim(model::ConsensusPaCMAP) = size(model.base, 1)

"""
    outdim(model::ConsensusPaCMAP) -> Int

Number of embedding components produced by `predict`.
"""
outdim(model::ConsensusPaCMAP) = size(model.base, 2)

Base.size(model::ConsensusPaCMAP) = (indim(model), outdim(model))
Base.size(model::ConsensusPaCMAP, i::Int) = size(model)[i]

function Base.show(io::IO, model::ConsensusPaCMAP{T}) where {T}
    n = size(model.base.Y, 2)
    s = round(mean(model.stability); sigdigits = 3)
    return print(
        io, "ConsensusPaCMAP{$T} $(indim(model)) → $(outdim(model))  ",
        "(n=$n, n_embeddings=$(model.n_embeddings), mean stability=$s)"
    )
end
