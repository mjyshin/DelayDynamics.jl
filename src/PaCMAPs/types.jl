## Graph components ##

"""
    PaCMAPPairs(neighbors, mn, fp, n)

The three graph-component index arrays PaCMAP's loss sums over: neighbor pairs, mid-near
(MN) pairs, and further (FP) pairs. Each is stored as `k × n` `Int32` adjacency (**1-based**
Julia indices) — column `i` holds point `i`'s `k` partners for that pair type — not as the
reference Python package's `(n·k) × 2` coordinate-list form. This layout makes the natural
Julia traversal order (`for i in 1:n, r in 1:k`) match the reference's own flat pair order
exactly (`t = (i-1)*k + r`), which is what makes [`_pacmap_grad!`](@ref)'s accumulation order
reproducible bit-for-bit against the reference given identical inputs.

Passed as `pairs=` to `fit(PaCMAP, X, ...)` to bypass PaCMAPs' own graph construction and
inject a precomputed (or reference-dumped) graph — the mechanism the parity tests use to
isolate the optimizer from k-NN backend differences.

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

## Initialization specs ##

"""
    PaCMAPInit

Spec selecting how `fit(PaCMAP, ...)` initializes the embedding `Y`, passed as `init=…`:
[`PCAInit`](@ref) (default), [`RandomInit`](@ref), [`GivenInit`](@ref), or
[`ReferenceInit`](@ref).
"""
abstract type PaCMAPInit end

"""
    PCAInit()

Initialize `Y` from the leading `n_components` columns of the preprocessed data, scaled by
`0.01` — the reference package's default (`Yinit=None`/`Yinit="pca"`). This is the default
`init` for `fit(PaCMAP, ...)`.
"""
struct PCAInit <: PaCMAPInit end

"""
    RandomInit()

Initialize `Y` from `N(0, 1)` samples scaled by `1e-4`, matching the reference's
`Yinit="random"`. Draws from the same `rng=`/`Random.default_rng()` that `fit(PaCMAP, ...)`
uses for pair sampling — passing the same `rng=` twice gives a bit-identical fit end to end,
including this draw, not just the pair graph.
"""
struct RandomInit <: PaCMAPInit end

"""
    GivenInit(Y0)

Initialize `Y` from `Y0` **verbatim** — no scaling, no z-scoring. `Y0` is `n_components × n`.

This is deliberately a different type from [`ReferenceInit`](@ref): the reference package's
own `Yinit=<array>` constructor argument z-scores and rescales a user-supplied array before
use (see [`ReferenceInit`](@ref)), but the parity tests need to inject an *already-scaled*
embedding dumped from a Python run (e.g. its own snapshot-0 output) completely unchanged —
running that through a second transform would silently optimize the wrong trajectory. Use
`GivenInit` for that, and for the general "I already have the coordinates I want to start
from" case; use `ReferenceInit` only to reproduce the reference's `Yinit=<array>` behavior.
"""
struct GivenInit{T <: AbstractFloat} <: PaCMAPInit
    Y0::Matrix{T}
end

"""
    ReferenceInit(Y0)

Initialize `Y` by reproducing the reference package's `Yinit=<array>` transform: z-score
each row of `Y0` (population standard deviation, `ddof=0` — **not** Julia's `std` default of
`ddof=1`) via `(Y0 .- mean(Y0; dims=2)) ./ std(Y0; dims=2, corrected=false)`, then scale by
`1e-4`. `Y0` is `n_components × n`.

See [`GivenInit`](@ref) for why this is a separate type from a verbatim pass-through.
"""
struct ReferenceInit{T <: AbstractFloat} <: PaCMAPInit
    Y0::Matrix{T}
end

## Gradient-accumulation backend ##

"""
    GradientBackend

Spec selecting how `_pacmap_grad!` accumulates the gradient over pairs, passed as
`backend=…` to `fit(PaCMAP, ...)`. [`SerialBackend`](@ref) is the only implementation and the
default; the abstract type exists as a documented extension seam for a future threaded
accumulator, not because a second implementation exists today — floating-point addition is
not associative, so any such accumulator would need its own accuracy/tolerance story (see
`SerialBackend`'s docstring) rather than being a drop-in.
"""
abstract type GradientBackend end

"""
    SerialBackend()

Accumulate the gradient in one pass, in the exact order the reference package uses (neighbor
pairs, then mid-near, then further, each in column-then-row order over
[`PaCMAPPairs`](@ref)). The default, and the only backend implemented — floating-point
addition is not associative, so a different accumulation order cannot claim bit-parity with
the reference regardless of correctness, which is why this one is written to match the
reference's order exactly rather than, say, parallelizing across pairs.
"""
struct SerialBackend <: GradientBackend end

## The fitted model ##

"""
    PaCMAP{T<:AbstractFloat, K}

A fitted PaCMAP embedding — see [`fit`](@ref)`(PaCMAP, X, n_components; kwargs...)`.

# Fields
- `Y`: the embedding, `n_components × n`.
- `X`: the *preprocessed* training data (`indim(model) × n` on the D≤100 branch; `min(100,D) × n`
  if the D>100 branch fired — see `_preprocess`). Retained for `predict` on new points.
- `center`, `xmin`, `xmax`: preprocessing artifacts needed to preprocess new points the same
  way (`xmin`/`xmax` are meaningless placeholders when the D>100 branch fired).
- `basis`: the PCA component basis (`n_components × D`) used to build `PCAInit`'s embedding
  on the D≤100 branch, or `nothing` on the D>100 branch (`X` is already the reduced data
  there).
- `proj`: the D>100 branch's SVD projection (`size(X, 1) × D`), retained for `predict`, or
  `nothing` on the D≤100 branch.
- `tree`: the k-NN tree over `X`, retained for `predict`.
- `σ`: per-point distance scale (`n`), the mean of each point's 4th–6th nearest-neighbor
  distances.
- `pairs`: the neighbor/mid-near/further-point graph actually optimized against.
- `n_in`: the **raw** ambient dimension (`length(center)`, not `size(X,1)` — those differ
  when the D>100 branch fired).
- `n_out`: `n_components`.
- `n_neighbors`, `n_MN`, `n_FP`: the resolved (not necessarily user-supplied) pair counts.
- `MN_ratio`, `FP_ratio`, `lr`, `num_iters`: the hyperparameters used.
- `apply_pca`: whether the D>100 branch was allowed to fire.
- `loss`: `3 × sum(num_iters)`, the (NB, MN, FP) loss components per iteration — always
  `Float64` regardless of `T` (the reference's own `Float32` accumulator loses precision at
  scale; this is diagnostic-only and never fed back into the optimization).
- `snapshot_iters`, `snapshots`: embedding checkpoints, if `snapshots=` was requested.
"""
struct PaCMAP{T <: AbstractFloat, K}
    Y::Matrix{T}
    X::Matrix{T}
    center::Vector{T}
    xmin::T
    xmax::T
    basis::Union{Nothing, Matrix{T}}
    proj::Union{Nothing, Matrix{T}}
    tree::K
    σ::Vector{T}
    pairs::PaCMAPPairs
    n_in::Int
    n_out::Int
    n_neighbors::Int
    n_MN::Int
    n_FP::Int
    MN_ratio::T
    FP_ratio::T
    lr::T
    num_iters::NTuple{3, Int}
    apply_pca::Bool
    loss::Matrix{Float64}
    snapshot_iters::Vector{Int}
    snapshots::Vector{Matrix{T}}

    function PaCMAP{T}(
            Y::Matrix{T}, X::Matrix{T}, center::Vector{T}, xmin::T, xmax::T,
            basis::Union{Nothing, Matrix{T}}, proj::Union{Nothing, Matrix{T}}, tree::K,
            σ::Vector{T}, pairs::PaCMAPPairs,
            n_in::Int, n_neighbors::Int, n_MN::Int, n_FP::Int,
            MN_ratio::T, FP_ratio::T, lr::T, num_iters::NTuple{3, Int},
            apply_pca::Bool,
            loss::Matrix{Float64}, snapshot_iters::Vector{Int},
            snapshots::Vector{Matrix{T}}
    ) where {T <: AbstractFloat, K}
        n_out, n = size(Y)
        size(X, 2) == n ||
            throw(DimensionMismatch("X has $(size(X, 2)) columns but Y has $n"))
        length(center) == n_in ||
            throw(DimensionMismatch("center has length $(length(center)) but n_in=$n_in"))
        length(σ) == n || throw(DimensionMismatch("σ has length $(length(σ)) but n=$n"))
        pairs.n == n || throw(DimensionMismatch("pairs.n=$(pairs.n) but n=$n"))
        isnothing(proj) || size(proj) == (size(X, 1), n_in) ||
            throw(DimensionMismatch(
                "proj has size $(size(proj)), expected $((size(X, 1), n_in))"
            ))
        n_out ≥ 1 || throw(ArgumentError("n_components must be ≥ 1, got $n_out"))
        n_out ≤ 100 || throw(ArgumentError("n_components must be ≤ 100, got $n_out"))
        n_neighbors ≥ 1 || throw(ArgumentError("n_neighbors must be ≥ 1, got $n_neighbors"))
        n_MN ≥ 0 || throw(ArgumentError("n_MN must be ≥ 0, got $n_MN"))
        n_FP ≥ 0 || throw(ArgumentError("n_FP must be ≥ 0, got $n_FP"))
        n ≥ n_MN + 6 ||
            throw(ArgumentError("n=$n is too small for n_MN=$n_MN (need n ≥ n_MN + 6)"))
        n ≥ 7 || throw(ArgumentError(
            "n=$n is too small: σ needs at least 6 other points (n ≥ 7)"
        ))
        MN_ratio > zero(T) || throw(ArgumentError("MN_ratio must be positive"))
        FP_ratio > zero(T) || throw(ArgumentError("FP_ratio must be positive"))
        lr > zero(T) || throw(ArgumentError("lr must be positive"))
        all(≥(0), num_iters) || throw(ArgumentError("num_iters entries must be ≥ 0"))
        size(loss, 1) == 3 || throw(DimensionMismatch("loss must have 3 rows"))
        length(snapshot_iters) == length(snapshots) ||
            throw(DimensionMismatch("snapshot_iters and snapshots must have equal length"))
        return new{T, K}(
            Y, X, center, xmin, xmax, basis, proj, tree, σ, pairs, n_in, n_out,
            n_neighbors, n_MN, n_FP, MN_ratio, FP_ratio, lr, num_iters,
            apply_pca, loss, snapshot_iters, snapshots
        )
    end
end

function PaCMAP(
        Y::Matrix{T}, X::Matrix{T}, center::Vector{T}, xmin::T, xmax::T,
        basis::Union{Nothing, Matrix{T}}, proj::Union{Nothing, Matrix{T}}, tree,
        σ::Vector{T}, pairs::PaCMAPPairs,
        n_in::Int, n_neighbors::Int, n_MN::Int, n_FP::Int,
        MN_ratio::T, FP_ratio::T, lr::T, num_iters::NTuple{3, Int},
        apply_pca::Bool,
        loss::Matrix{Float64}, snapshot_iters::Vector{Int},
        snapshots::Vector{Matrix{T}}
) where {T <: AbstractFloat}
    return PaCMAP{T}(
        Y, X, center, xmin, xmax, basis, proj, tree, σ, pairs, n_in, n_neighbors, n_MN, n_FP,
        MN_ratio, FP_ratio, lr, num_iters, apply_pca, loss, snapshot_iters,
        snapshots
    )
end

indim(model::PaCMAP) = model.n_in
outdim(model::PaCMAP) = model.n_out
Base.eltype(::PaCMAP{T}) where {T} = T
Base.size(model::PaCMAP) = (model.n_in, model.n_out)
Base.size(model::PaCMAP, i::Int) = size(model)[i]

function Base.show(io::IO, model::PaCMAP{T}) where {T}
    print(
        io, "PaCMAP{$T} $(model.n_in) → $(model.n_out)  ",
        "(n=$(size(model.Y, 2)), n_neighbors=$(model.n_neighbors), n_MN=$(model.n_MN), ",
        "n_FP=$(model.n_FP), iters=$(sum(model.num_iters)))"
    )
end
