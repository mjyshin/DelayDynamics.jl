## Graph components ##

"""
    PaCMAPPairs(neighbors, mn, fp, n)

Neighbor, mid-near and further pairs as `k × n` `Int32` arrays of 1-based indices: column `i`
holds point `i`'s partners. Column-major order matches the reference's pair order, which
[`_pacmap_grad!`](@ref) needs for bit-exact parity. Pass as `fit(PaCMAP(), X; pairs=)` to
skip pair sampling.

# Fields
- `neighbors`: `n_neighbors × n`.
- `mn`: `n_MN × n`.
- `fp`: `n_FP × n`.
- `n`: number of points the column indices range over (`1:n`).
"""
struct PaCMAPPairs
    neighbors::Matrix{Int32}
    mn::Matrix{Int32}
    fp::Matrix{Int32}
    n::Int

    function PaCMAPPairs(neighbors::Matrix{Int32}, mn::Matrix{Int32}, fp::Matrix{Int32}, n::Int)
        n > 0 || throw(ArgumentError("n must be positive, got $n"))
        for (name, arr) in (("neighbors", neighbors), ("mn", mn), ("fp", fp))
            size(arr, 2) == n || throw(DimensionMismatch(
                "$name has $(size(arr, 2)) columns, expected n=$n"
            ))
            isempty(arr) && continue
            minimum(arr) ≥ 1 || throw(ArgumentError("$name has an index below 1"))
            maximum(arr) ≤ n ||
                throw(ArgumentError("$name has an index above n=$n"))
        end
        return new(neighbors, mn, fp, n)
    end
end

function Base.show(io::IO, p::PaCMAPPairs)
    print(
        io, "PaCMAPPairs(n=$(p.n): $(size(p.neighbors, 1)) neighbor + ",
        "$(size(p.mn, 1)) mid-near + $(size(p.fp, 1)) further pairs/point)"
    )
end

## The method ##

"""
    PaCMAP(; n_components=2, n_neighbors=10, MN_ratio=0.5, FP_ratio=2.0, lr=1.0,
           num_iters=(100, 100, 250), apply_pca=true, init=PCAInit(),
           backend=SerialBackend(), distance=:euclidean)

The PaCMAP method [1], as the reference `pacmap` package (0.9.1) implements it. Fit it with
`fit(PaCMAP(; kwargs...), X; rng)`.

# Keyword arguments
- `n_components`: embedding dimension.
- `n_neighbors`: neighbor pairs per point; `nothing` uses the reference's rule for
  `n > 10000`.
- `MN_ratio`, `FP_ratio`: mid-near and further pair counts, as `round(n_neighbors * ratio)`.
- `lr`: Adam learning rate.
- `num_iters`: iterations per phase; an `Int k` means `(100, 100, k)`, as in the reference.
- `apply_pca`: allow the `D > 100` branch (center, then SVD to 100 dims).
- `init`: an [`AbstractInit`](@ref): [`PCAInit`](@ref) (default), [`RandomInit`](@ref),
  [`GivenInit`](@ref) or [`ReferenceInit`](@ref).
- `backend`: an [`AbstractGradientBackend`](@ref).
- `distance`: only `:euclidean` is implemented.

`fit(m::PaCMAP, X; rng, pairs=nothing, snapshots=nothing)` also takes:
- `pairs`: a [`PaCMAPPairs`](@ref) graph to use instead of sampling one. The pair counts
  are then read from `pairs`, and `n_neighbors`, `MN_ratio` and `FP_ratio` are unused.
- `snapshots`: 0-based iterations at which to store the embedding.

`rng` drives the mid-near and further pair sampling and [`RandomInit`](@ref).

!!! note
    When `n_neighbors + n_MN + n_FP ≥ n`, all three counts are reduced to
    `⌊n/(1+MN_ratio+FP_ratio)⌋`-based values with a warning, as the reference's
    `decide_num_pairs` does (e.g. `n=30` gives `(8, 4, 17)`, not `(10, 5, 19)`).

[1] - Y. Wang, H. Huang, C. Rudin, Y. Shaposhnik. "Understanding How Dimension Reduction
Tools Work: An Empirical Approach to Deciphering t-SNE, UMAP, TriMap, and PaCMAP for Data
Visualization". Journal of Machine Learning Research 22(201):1–73, 2021.
"""
struct PaCMAP{I <: AbstractInit, B <: AbstractGradientBackend} <: AbstractMethod
    n_components::Int
    n_neighbors::Union{Nothing, Int}
    MN_ratio::Float64
    FP_ratio::Float64
    lr::Float64
    num_iters::NTuple{3, Int}
    apply_pca::Bool
    init::I
    backend::B
    distance::Symbol
end

function PaCMAP(;
        n_components::Integer = 2,
        n_neighbors::Union{Nothing, Integer} = 10,
        MN_ratio::Real = 0.5,
        FP_ratio::Real = 2.0,
        lr::Real = 1.0,
        num_iters::Union{Integer, NTuple{3, Integer}} = (100, 100, 250),
        apply_pca::Bool = true,
        init::AbstractInit = PCAInit(),
        backend::AbstractGradientBackend = SerialBackend(),
        distance::Symbol = :euclidean
)
    n_components ≥ 1 || throw(ArgumentError("n_components must be ≥ 1, got $n_components"))
    isnothing(n_neighbors) || n_neighbors ≥ 1 ||
        throw(ArgumentError("n_neighbors must be ≥ 1, got $n_neighbors"))
    MN_ratio > 0 || throw(ArgumentError("MN_ratio must be positive, got $MN_ratio"))
    FP_ratio > 0 || throw(ArgumentError("FP_ratio must be positive, got $FP_ratio"))
    lr > 0 || throw(ArgumentError("lr must be positive, got $lr"))
    iters = num_iters isa Integer ? (100, 100, Int(num_iters)) : Int.(num_iters)
    all(≥(0), iters) || throw(ArgumentError("num_iters entries must be ≥ 0"))
    distance === :euclidean ||
        throw(ArgumentError("only distance=:euclidean is implemented, got :$distance"))
    return PaCMAP(
        Int(n_components), isnothing(n_neighbors) ? nothing : Int(n_neighbors),
        Float64(MN_ratio), Float64(FP_ratio), Float64(lr), iters, apply_pca, init, backend,
        distance
    )
end

function Base.show(io::IO, m::PaCMAP)
    print(io, "PaCMAP(n_components=", m.n_components, ", n_neighbors=", m.n_neighbors, ")")
end

## The prepared graph ##

"""
    PaCMAPGraph{T, K}

The result of [`prepare`](@ref)`(::PaCMAP, X)`: everything a PaCMAP fit computes before it
reads random numbers. All members of a [`Consensus`](@ref) share it.

# Fields
- `D`, `n`: raw input dimension and number of points.
- `n_neighbors`, `n_MN`, `n_FP`: the resolved pair counts.
- `Xp`: the preprocessed training data (`min(100, D) × n` on the `D > 100` branch).
- `center`, `xmin`, `xmax`: preprocessing values for new points (`xmin`/`xmax` unused if
  `D > 100`).
- `basis`: the PCA init basis (`n_components × D`), or `nothing` on the `D > 100` branch.
- `proj`: the SVD projection (`size(Xp, 1) × D`) on the `D > 100` branch, or `nothing`.
- `tree`: the k-NN tree over `Xp`, for `predict`.
- `σ`: per-point distance scale, the mean distance to the 4th–6th nearest neighbors.
- `neighbors`: the `n_neighbors × n` neighbor pairs.
- `pairs`: a fixed [`PaCMAPPairs`](@ref) graph (the `pairs=` path), or `nothing`, in which
  case [`embed`](@ref) samples the mid-near and further pairs.
"""
struct PaCMAPGraph{T <: AbstractFloat, K}
    D::Int
    n::Int
    n_neighbors::Int
    n_MN::Int
    n_FP::Int
    Xp::Matrix{T}
    center::Vector{T}
    xmin::T
    xmax::T
    basis::Union{Nothing, Matrix{T}}
    proj::Union{Nothing, Matrix{T}}
    tree::K
    σ::Vector{T}
    neighbors::Matrix{Int32}
    pairs::Union{Nothing, PaCMAPPairs}
end

_indim(g::PaCMAPGraph) = g.D
