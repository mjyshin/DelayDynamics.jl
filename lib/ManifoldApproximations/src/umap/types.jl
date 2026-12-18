## The method ##

"""
    UMAP(; n_components=2, n_neighbors=15, min_dist=0.1, spread=1.0, n_epochs=nothing,
         learning_rate=1.0, negative_sample_rate=5, repulsion_strength=1.0,
         local_connectivity=1.0, set_op_mix_ratio=1.0, a=nothing, b=nothing,
         init=SpectralInit())

The UMAP method [1], as the reference `umap-learn` package (0.5.12) implements it. Fit it with
`fit(UMAP(; kwargs...), X; rng)`.

# Keyword arguments
- `n_components`: embedding dimension.
- `n_neighbors`: k-NN graph size, self included (as in the reference).
- `min_dist`, `spread`: the low-dimensional curve `1 / (1 + a d^(2b))`. `a` and `b` are fitted
  to them by least squares, unless both are given.
- `n_epochs`: SGD epochs; `nothing` gives 500 for `n ≤ 10000`, else 200.
- `learning_rate`: initial SGD step size, decayed linearly to 0.
- `negative_sample_rate`: negative samples per positive edge sample (`0` turns repulsion off).
- `repulsion_strength`: weight `γ` of the negative samples.
- `local_connectivity`: number of nearest neighbors assumed connected (`ρ`).
- `set_op_mix_ratio`: `1` gives the fuzzy union of the two directed graphs, `0` the
  intersection.
- `init`: [`SpectralInit`](@ref) (default), [`PCAInit`](@ref), [`RandomInit`](@ref) (uniform
  in `[-10, 10]`) or [`GivenInit`](@ref). The start layout is then scaled to `[0, 10]`, as
  in the reference.

The k-NN graph is exact (Euclidean). `predict` on new points follows the reference
`transform` and reads `rng` for its negative samples.

[1] - L. McInnes, J. Healy, J. Melville. "UMAP: Uniform Manifold Approximation and
Projection for Dimension Reduction". arXiv:1802.03426, 2018.
"""
struct UMAP{I <: AbstractInit} <: AbstractMethod
    n_components::Int
    n_neighbors::Int
    min_dist::Float64
    spread::Float64
    n_epochs::Union{Nothing, Int}
    learning_rate::Float64
    negative_sample_rate::Float64
    repulsion_strength::Float64
    local_connectivity::Float64
    set_op_mix_ratio::Float64
    a::Union{Nothing, Float64}
    b::Union{Nothing, Float64}
    init::I
end

function UMAP(;
        n_components::Integer = 2,
        n_neighbors::Integer = 15,
        min_dist::Real = 0.1,
        spread::Real = 1.0,
        n_epochs::Union{Nothing, Integer} = nothing,
        learning_rate::Real = 1.0,
        negative_sample_rate::Real = 5,
        repulsion_strength::Real = 1.0,
        local_connectivity::Real = 1.0,
        set_op_mix_ratio::Real = 1.0,
        a::Union{Nothing, Real} = nothing,
        b::Union{Nothing, Real} = nothing,
        init::AbstractInit = SpectralInit()
)
    n_components ≥ 1 || throw(ArgumentError("n_components must be ≥ 1, got $n_components"))
    n_neighbors ≥ 2 || throw(ArgumentError("n_neighbors must be ≥ 2, got $n_neighbors"))
    spread > 0 || throw(ArgumentError("spread must be positive, got $spread"))
    0 ≤ min_dist ≤ spread ||
        throw(ArgumentError("min_dist must be in [0, spread], got $min_dist"))
    isnothing(n_epochs) || n_epochs ≥ 0 ||
        throw(ArgumentError("n_epochs must be ≥ 0, got $n_epochs"))
    learning_rate > 0 ||
        throw(ArgumentError("learning_rate must be positive, got $learning_rate"))
    negative_sample_rate ≥ 0 ||
        throw(ArgumentError("negative_sample_rate must be ≥ 0, got $negative_sample_rate"))
    repulsion_strength ≥ 0 ||
        throw(ArgumentError("repulsion_strength must be ≥ 0, got $repulsion_strength"))
    local_connectivity ≥ 0 ||
        throw(ArgumentError("local_connectivity must be ≥ 0, got $local_connectivity"))
    0 ≤ set_op_mix_ratio ≤ 1 ||
        throw(ArgumentError("set_op_mix_ratio must be in [0, 1], got $set_op_mix_ratio"))
    isnothing(a) == isnothing(b) || throw(ArgumentError("give both a and b, or neither"))
    init isa ReferenceInit &&
        throw(ArgumentError("UMAP does not take ReferenceInit; use GivenInit"))
    return UMAP(
        Int(n_components), Int(n_neighbors), Float64(min_dist), Float64(spread),
        isnothing(n_epochs) ? nothing : Int(n_epochs), Float64(learning_rate),
        Float64(negative_sample_rate), Float64(repulsion_strength), Float64(local_connectivity),
        Float64(set_op_mix_ratio), isnothing(a) ? nothing : Float64(a),
        isnothing(b) ? nothing : Float64(b), init
    )
end

function Base.show(io::IO, m::UMAP)
    print(io, "UMAP(n_components=", m.n_components, ", n_neighbors=", m.n_neighbors,
        ", min_dist=", m.min_dist, ")")
end

## The prepared graph ##

"""
    UMAPGraph{T, K}

The result of [`prepare`](@ref)`(::UMAP, X)`: everything a UMAP fit computes before it reads
random numbers. All members of a [`Consensus`](@ref) share it.

# Fields
- `X`: the training data, `D × n` (for `predict`).
- `tree`: the k-NN tree over `X`.
- `n_neighbors`: the k-NN graph size (self included).
- `knn_idx`, `knn_dist`: `n_neighbors × n`, self in row 1.
- `σ`, `ρ`: the smooth k-NN bandwidth and the distance to the nearest neighbor.
- `graph`: the symmetric fuzzy graph (`n × n`), before pruning.
- `a`, `b`: the curve parameters.
- `n_epochs`: the resolved epoch count.
- `head`, `tail`, `weight`, `epochs_per_sample`: the pruned edges, in the reference's order
  (sorted by head, then tail).
- `layout`: the deterministic start layout (`n_components × n`, `Float64`; spectral or PCA), or
  `nothing` for random and given starts.
"""
struct UMAPGraph{T <: AbstractFloat, K}
    X::Matrix{T}
    tree::K
    n_neighbors::Int
    knn_idx::Matrix{Int32}
    knn_dist::Matrix{T}
    σ::Vector{T}
    ρ::Vector{T}
    graph::SparseMatrixCSC{T, Int}
    a::Float64
    b::Float64
    n_epochs::Int
    head::Vector{Int32}
    tail::Vector{Int32}
    weight::Vector{T}
    epochs_per_sample::Vector{Float64}
    layout::Union{Nothing, Matrix{Float64}}
end

_indim(g::UMAPGraph) = size(g.X, 1)
