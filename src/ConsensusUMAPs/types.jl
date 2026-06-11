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

# Type parameters
- `T`: floating-point precision of the embedding.
- `U`: concrete `UMAP.UMAPResult` type carried inside.

# Fields
- `base`: the underlying `UMAP.UMAPResult` with its `embedding` set to the consensus
- `n_consensus`: number of independent UMAP fits combined
- `n_median`: number of `UMAP.transform` calls medianed per `predict` invocation
- `stability`: per-training-point RMS displacement across the aligned ensemble (a
  diagnostic; length-`n` vector, all zeros when `n_consensus == 1`)
"""
struct ConsensusUMAP{T <: AbstractFloat, U <: UMAP.UMAPResult}
    base::U
    n_consensus::Int
    n_median::Int
    stability::Vector{T}

    function ConsensusUMAP{T}(base::U, n_consensus::Int, n_median::Int, stability::Vector{T}) where {T <: AbstractFloat, U <: UMAP.UMAPResult}
        n_consensus ≥ 1 || throw(ArgumentError("n_consensus must be ≥ 1, got $n_consensus"))
        n_median ≥ 1    || throw(ArgumentError("n_median must be ≥ 1, got $n_median"))
        length(stability) == length(base.embedding) || throw(
            DimensionMismatch(
                "stability has length $(length(stability)) but base has $(length(base.embedding)) training points"
            )
        )
        return new{T, U}(base, n_consensus, n_median, stability)
    end
end


#====================#
#= Query interface  =#
#====================#

Base.eltype(::ConsensusUMAP{T}) where {T} = T

"""
    indim(c::ConsensusUMAP) -> Int

Ambient input dimension (number of rows in the training data).
"""
indim(c::ConsensusUMAP) = size(c.base.data, 1)

"""
    outdim(c::ConsensusUMAP) -> Int

Number of embedding components produced by `predict`.
"""
outdim(c::ConsensusUMAP) = length(c.base.embedding[1])

Base.size(c::ConsensusUMAP) = (indim(c), outdim(c))
Base.size(c::ConsensusUMAP, i::Int) = size(c)[i]

function Base.show(io::IO, c::ConsensusUMAP{T}) where {T}
    n = length(c.base.embedding)
    s = round(mean(c.stability); sigdigits = 3)
    return print(
        io, "ConsensusUMAP{$T} $(indim(c)) → $(outdim(c)) components ",
        "(n=$n training points, n_consensus=$(c.n_consensus), n_median=$(c.n_median), ",
        "mean stability=$s)"
    )
end
