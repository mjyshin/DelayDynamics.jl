## Graph components ##

"""
    PaCMAPPairs(neighbors, mn, fp, n)

Neighbor, mid-near and further pairs as `k × n` `Int32` arrays of 1-based indices: column `i`
holds point `i`'s partners. Column-major order matches the reference's pair order, which
[`_pacmap_grad!`](@ref) needs for bit-exact parity. Pass as `fit(PaCMAP, X; pairs=)` to skip
graph construction.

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
    AbstractPaCMAPInit

Spec selecting how `fit(PaCMAP, ...)` initializes the embedding `Y`, passed as `init=…`:
[`PCAInit`](@ref) (default), [`RandomInit`](@ref), [`GivenInit`](@ref), or
[`ReferenceInit`](@ref).
"""
abstract type AbstractPaCMAPInit end

"""
    PCAInit()

Initialize `Y` as `0.01 ×` the PCA scores of the preprocessed data (reference default).
"""
struct PCAInit <: AbstractPaCMAPInit end

"""
    RandomInit()

Initialize `Y` as `1e-4 × N(0, 1)` draws from `fit`'s `rng` (reference `Yinit="random"`).
"""
struct RandomInit <: AbstractPaCMAPInit end

"""
    GivenInit(Y0)

Initialize `Y` from `Y0` (`n_components × n`) unchanged. Use [`ReferenceInit`](@ref) to
reproduce the reference's `Yinit=<array>`, which rescales `Y0`.
"""
struct GivenInit{T <: AbstractFloat} <: AbstractPaCMAPInit
    Y0::Matrix{T}
end

"""
    ReferenceInit(Y0)

Initialize `Y` as the reference's `Yinit=<array>` does: z-score each row of `Y0` with the
population std (`corrected=false`), then scale by `1e-4`. A constant row becomes zeros.
"""
struct ReferenceInit{T <: AbstractFloat} <: AbstractPaCMAPInit
    Y0::Matrix{T}
end

## Gradient-accumulation backend ##

"""
    AbstractGradientBackend

Gradient accumulation strategy, passed as `fit(PaCMAP, ...; backend=)`.
[`SerialBackend`](@ref) is the only implementation.
"""
abstract type AbstractGradientBackend end

"""
    SerialBackend()

Accumulate the gradient in the reference's pair order, which bit-exact parity needs.
"""
struct SerialBackend <: AbstractGradientBackend end

## The fitted model ##

"""
    PaCMAP{T<:AbstractFloat, K}

A fitted PaCMAP embedding — see [`fit`](@ref)`(PaCMAP, X, n_components; kwargs...)`.

# Fields
- `Y`: the embedding, `n_components × n`.
- `X`: the preprocessed training data (`min(100, D) × n` on the D>100 branch).
- `center`, `xmin`, `xmax`: preprocessing values for new points (`xmin`/`xmax` unused if D>100).
- `basis`: the PCA init basis (`n_components × D`), or `nothing` on the D>100 branch.
- `proj`: the SVD projection (`size(X, 1) × D`) on the D>100 branch, or `nothing`.
- `tree`: the k-NN tree over `X`, for `predict`.
- `σ`: per-point distance scale, the mean distance to the 4th–6th nearest neighbors.
- `pairs`: the [`PaCMAPPairs`](@ref) graph that was optimized.
- `n_in`: the raw input dimension `D`.
- `n_out`: `n_components`.
- `n_neighbors`, `n_MN`, `n_FP`: the resolved pair counts.
- `MN_ratio`, `FP_ratio`, `lr`, `num_iters`: the hyperparameters used.
- `apply_pca`: whether the D>100 branch was allowed.
- `loss`: `3 × sum(num_iters)` (NB, MN, FP) loss per iteration, `Float64` for any `T`.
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
