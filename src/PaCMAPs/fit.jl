## Embedding initialization ##

"""
    _init_embedding(init, Xp, basis, n_components, rng) -> Matrix{T}

Build the initial `n_components × n` embedding per `init` (see [`AbstractPaCMAPInit`](@ref)). Only
[`RandomInit`](@ref) reads `rng`.
"""
function _init_embedding(
        ::PCAInit, Xp::Matrix{T}, basis::Union{Nothing, Matrix{T}},
        n_components::Int, ::AbstractRNG
) where {T <: AbstractFloat}
    # D>100 branch: Xp is already the SVD scores.
    scores = isnothing(basis) ? Xp[1:n_components, :] : basis * Xp
    return T(0.01) .* scores
end

function _init_embedding(
        ::RandomInit, Xp::Matrix{T}, ::Union{Nothing, Matrix{T}},
        n_components::Int, rng::AbstractRNG
) where {T <: AbstractFloat}
    n = size(Xp, 2)
    return T(1e-4) .* randn(rng, T, n_components, n)
end

function _init_embedding(
        init::GivenInit{T}, ::Matrix{T}, ::Union{Nothing, Matrix{T}},
        n_components::Int, ::AbstractRNG
) where {T <: AbstractFloat}
    size(init.Y0, 1) == n_components ||
        throw(DimensionMismatch("GivenInit's Y0 has $(size(init.Y0, 1)) rows, expected $n_components"))
    return copy(init.Y0)
end

function _init_embedding(
        init::ReferenceInit{T}, ::Matrix{T}, ::Union{Nothing, Matrix{T}},
        n_components::Int, ::AbstractRNG
) where {T <: AbstractFloat}
    size(init.Y0, 1) == n_components ||
        throw(DimensionMismatch("ReferenceInit's Y0 has $(size(init.Y0, 1)) rows, expected $n_components"))
    Y = copy(init.Y0)
    for d in axes(Y, 1)
        row = view(Y, d, :)
        μ = mean(row)
        σ = std(row; corrected = false)    # population std (ddof=0), NOT Julia's default
        σ = iszero(σ) ? one(σ) : σ         # sklearn `_handle_zeros_in_scale`
        row .= (row .- μ) ./ σ
    end
    return T(1e-4) .* Y
end

## Graph construction (shared across an ensemble) ##

"""
    _pacmap_graph_prep(X, n_components; n_neighbors=10, MN_ratio=0.5, FP_ratio=2.0,
                        apply_pca=true, distance=:euclidean) -> NamedTuple

Build the deterministic part of a fit: preprocessing, k-NN tree, σ and neighbor pairs.
[`_pacmap_optimize`](@ref) adds the random pairs and optimizes; `ConsensusPaCMAP` reuses one
result for all ensemble members.
"""
function _pacmap_graph_prep(
        X::AbstractMatrix{<:AbstractFloat},
        n_components::Int;
        n_neighbors::Union{Nothing, Int} = 10,
        MN_ratio::Real = 0.5,
        FP_ratio::Real = 2.0,
        apply_pca::Bool = true,
        distance::Symbol = :euclidean
)
    distance === :euclidean ||
        throw(ArgumentError("only distance=:euclidean is implemented, got :$distance"))

    T = eltype(X)
    Xm = X isa Matrix{T} ? X : Matrix{T}(X)
    D, n = size(Xm)

    n_components ≥ 1 || throw(ArgumentError("n_components must be ≥ 1, got $n_components"))
    # The reference silently truncates n_components > 100 on the D>100 branch.
    n_components ≤ min(100, D, n) || throw(ArgumentError(
        "n_components ($n_components) must be ≤ min(100, D, n) = $(min(100, D, n))"
    ))

    n_neighbors_r = if isnothing(n_neighbors)
        n ≤ 10_000 ? 10 : round(Int, 10 + 15 * (log10(n) - 4))
    else
        n_neighbors ≥ 1 || throw(ArgumentError("n_neighbors must be ≥ 1, got $n_neighbors"))
        n_neighbors
    end
    n_neighbors_r < n ||
        throw(ArgumentError("n_neighbors ($n_neighbors_r) must be < n = $n"))
    n_MN = round(Int, n_neighbors_r * MN_ratio)
    n_FP = round(Int, n_neighbors_r * FP_ratio)
    # decide_num_pairs's clamp; it makes the FP rejection sampler terminate.
    n_FP = min(n_FP, n - 1 - n_neighbors_r)
    # Reference `decide_num_pairs`: Python `int()` truncation, same association order.
    if n_neighbors_r + n_MN + n_FP ≥ n
        @warn "n=$n is smaller than the total pair count " *
              "($n_neighbors_r + $n_MN + $n_FP); reducing all three pair counts as the " *
              "reference does."
        q = n / (1 + MN_ratio + FP_ratio)
        n_neighbors_r = floor(Int, q)
        n_MN = floor(Int, q * MN_ratio)
        n_FP = floor(Int, q * FP_ratio)
    end
    n_MN == 0 &&
        @warn "n_MN=0 (n_neighbors=$n_neighbors_r, MN_ratio=$MN_ratio rounds to " *
              "zero mid-near pairs) — the paper identifies this as PaCMAP's one " *
              "sharp failure mode: without mid-near pairs, global structure is " *
              "not preserved (Wang et al. 2021, §8.3, Fig. 14). Raise n_neighbors " *
              "or MN_ratio unless this is deliberate."
    n_FP ≥ 1 || throw(ArgumentError(
        "n=$n, n_neighbors=$n_neighbors_r leave no room for further pairs (n_FP would be " *
        "$n_FP) — without further pairs there is no repulsive force and the embedding " *
        "collapses; use fewer neighbors or more data"
    ))
    n ≥ n_MN + 6 || throw(ArgumentError(
        "n=$n is too small for n_MN=$n_MN (need n ≥ n_MN + 6 for the mid-near sampler)"
    ))
    # σ needs 6 other points; the n_MN + 6 check misses this when n_MN = 0.
    n ≥ 7 ||
        throw(ArgumentError("n=$n is too small: σ needs at least 6 other points (n ≥ 7)"))

    Xp, center, xmin, xmax, basis, proj = _preprocess(Xm, apply_pca, n_components)

    idx, dist, tree = _knn_extra(Xp, n_neighbors_r)
    σ = _sigma(dist)
    neighbors = _sample_neighbor_pairs(idx, dist, σ, n_neighbors_r)

    return (;
        D, n, n_components, n_neighbors_r, n_MN, n_FP, apply_pca,
        Xp, center, xmin, xmax, basis, proj, tree, σ, neighbors
    )
end

## Adam loop (shared by both of fit(PaCMAP,...)'s paths) ##

"""
    _pacmap_run!(Y, pairs, n_components, n, lr, n_iters_t, backend, snapshots)
        -> (loss_history, snap_iters, snaps)

Run the three-phase Adam loop in place on `Y` for `sum(n_iters_t)` iterations. Return the
`3 × iters` loss history and the requested snapshots.
"""
function _pacmap_run!(
        Y::Matrix{T}, pairs::PaCMAPPairs, n_components::Int, n::Int, lr::Real,
        n_iters_t::NTuple{3, Int}, backend::AbstractGradientBackend,
        snapshots::Union{Nothing, AbstractVector{Int}}
) where {T <: AbstractFloat}
    total_iters = sum(n_iters_t)
    state = _adam_state(Y, T(lr))
    grad = zeros(T, n_components, n)
    loss_step = zeros(Float64, 3)
    loss_history = zeros(Float64, 3, total_iters)

    snap_iters_r = isnothing(snapshots) ? Int[] : sort(collect(snapshots))
    snaps = Vector{Matrix{T}}()
    snap_pos = 1
    if snap_pos ≤ length(snap_iters_r) && snap_iters_r[snap_pos] == 0
        push!(snaps, copy(Y))
        snap_pos += 1
    end

    for itr in 0:(total_iters - 1)
        # Float32 weights, as the reference; widened for T = Float64.
        w_NB, w_MN, w_FP = T.(_phase_weights(itr, n_iters_t))
        _pacmap_grad!(grad, loss_step, Y, pairs, w_NB, w_MN, w_FP, backend)
        loss_history[:, itr + 1] .= loss_step
        state = _adam_step!(Y, grad, state, itr + 1)
        if snap_pos ≤ length(snap_iters_r) && snap_iters_r[snap_pos] == itr + 1
            push!(snaps, copy(Y))
            snap_pos += 1
        end
    end

    return loss_history, (snap_pos > 1 ? snap_iters_r[1:(snap_pos - 1)] : Int[]), snaps
end

## Per-member optimization (the one part of a PaCMAP fit that needs fresh randomness) ##

"""
    _pacmap_optimize(prep; init=PCAInit(), MN_ratio=0.5, FP_ratio=2.0, lr=1.0,
                      num_iters=(100,100,250), backend=SerialBackend(), snapshots=nothing,
                      rng=Random.default_rng()) -> PaCMAP

Draw mid-near and further pairs from `rng`, initialize `Y`, and run the Adam loop on an
[`_pacmap_graph_prep`](@ref) result. Keywords and defaults match `fit(PaCMAP, ...)`, so
`ConsensusPaCMAP` can forward its keywords and call this once per ensemble member.
"""
function _pacmap_optimize(
        prep::NamedTuple;
        init::AbstractPaCMAPInit = PCAInit(),
        MN_ratio::Real = 0.5,
        FP_ratio::Real = 2.0,
        lr::Real = 1.0,
        num_iters::Union{Int, NTuple{3, Int}} = (100, 100, 250),
        backend::AbstractGradientBackend = SerialBackend(),
        snapshots::Union{Nothing, AbstractVector{Int}} = nothing,
        rng::AbstractRNG = Random.default_rng()
)
    n_iters_t = num_iters isa NTuple{3, Int} ? num_iters : (100, 100, num_iters)
    all(≥(0), n_iters_t) || throw(ArgumentError("num_iters entries must be ≥ 0"))
    T = eltype(prep.Xp)

    mn = _sample_mn_pairs(prep.Xp, prep.n_MN, rng)
    fp = _sample_fp_pairs(prep.neighbors, prep.n_FP, rng)
    pairs_ = PaCMAPPairs(prep.neighbors, mn, fp, prep.n)

    Y = _init_embedding(init, prep.Xp, prep.basis, prep.n_components, rng)

    loss_history, snap_iters_final, snaps = _pacmap_run!(
        Y, pairs_, prep.n_components, prep.n, lr, n_iters_t, backend, snapshots
    )

    return PaCMAP(
        Y, prep.Xp, prep.center, T(prep.xmin), T(prep.xmax), prep.basis, prep.proj,
        prep.tree, prep.σ, pairs_, prep.D, prep.n_neighbors_r, prep.n_MN, prep.n_FP,
        T(MN_ratio), T(FP_ratio), T(lr), n_iters_t, prep.apply_pca,
        loss_history, snap_iters_final, snaps
    )
end

## fit ##

"""
    fit(::Type{PaCMAP}, X, n_components=2; kwargs...) -> PaCMAP{T}

Fit a PaCMAP embedding [1] to `X` (`D × n`), as the reference `pacmap` package does.

```julia
fit(PaCMAP, X, n_components = 2; n_neighbors = 10, MN_ratio = 0.5, FP_ratio = 2.0, lr = 1.0,
    num_iters = (100, 100, 250), apply_pca = true, init = PCAInit(), pairs = nothing,
    rng = Random.default_rng(), distance = :euclidean, backend = SerialBackend(),
    snapshots = nothing)
```

# Keyword arguments
- `n_neighbors`: neighbor pairs per point; `nothing` uses the reference's rule for `n > 10000`.
- `MN_ratio`, `FP_ratio`: mid-near and further pair counts, as `round(n_neighbors * ratio)`.
- `lr`: Adam learning rate.
- `num_iters`: iterations per phase; an `Int k` means `(100, 100, k)`, as in the reference.
- `apply_pca`: allow the `D > 100` branch (center, then SVD to 100 dims).
- `init`: a [`AbstractPaCMAPInit`](@ref).
- `pairs`: a [`PaCMAPPairs`](@ref) graph to use instead of building one. The pair counts are
  then read from `pairs`, and `n_neighbors`, `MN_ratio` and `FP_ratio` are unused.
- `rng`: randomness for pair sampling and [`RandomInit`](@ref).
- `distance`: only `:euclidean` is implemented.
- `backend`: a [`AbstractGradientBackend`](@ref).
- `snapshots`: 0-based iterations at which to store the embedding.

!!! note
    When `n_neighbors + n_MN + n_FP ≥ n`, all three counts are reduced to
    `⌊n/(1+MN_ratio+FP_ratio)⌋`-based values with a warning, as the reference's
    `decide_num_pairs` does (e.g. `n=30` gives `(8, 4, 17)`, not `(10, 5, 19)`).

[1] - Y. Wang, H. Huang, C. Rudin, Y. Shaposhnik. "Understanding How Dimension Reduction
Tools Work: An Empirical Approach to Deciphering t-SNE, UMAP, TriMap, and PaCMAP for Data
Visualization". Journal of Machine Learning Research 22(201):1–73, 2021.
"""
function fit(
        ::Type{PaCMAP},
        X::AbstractMatrix{<:AbstractFloat},
        n_components::Int = 2;
        n_neighbors::Union{Nothing, Int} = 10,
        MN_ratio::Real = 0.5,
        FP_ratio::Real = 2.0,
        lr::Real = 1.0,
        num_iters::Union{Int, NTuple{3, Int}} = (100, 100, 250),
        apply_pca::Bool = true,
        init::AbstractPaCMAPInit = PCAInit(),
        pairs::Union{Nothing, PaCMAPPairs} = nothing,
        rng::AbstractRNG = Random.default_rng(),
        distance::Symbol = :euclidean,
        backend::AbstractGradientBackend = SerialBackend(),
        snapshots::Union{Nothing, AbstractVector{Int}} = nothing
)
    if isnothing(pairs)
        prep = _pacmap_graph_prep(
            X, n_components; n_neighbors, MN_ratio, FP_ratio, apply_pca, distance
        )
        return _pacmap_optimize(
            prep; init, MN_ratio, FP_ratio, lr, num_iters, backend, snapshots, rng
        )
    end

    n_iters_t = num_iters isa NTuple{3, Int} ? num_iters : (100, 100, num_iters)

    # `pairs=` path: σ and the tree (for `predict`) only; no pair selection.
    distance === :euclidean ||
        throw(ArgumentError("only distance=:euclidean is implemented, got :$distance"))
    all(≥(0), n_iters_t) || throw(ArgumentError("num_iters entries must be ≥ 0"))

    T = eltype(X)
    Xm = X isa Matrix{T} ? X : Matrix{T}(X)
    D, n = size(Xm)

    n_components ≥ 1 || throw(ArgumentError("n_components must be ≥ 1, got $n_components"))
    n_components ≤ min(100, D, n) || throw(ArgumentError(
        "n_components ($n_components) must be ≤ min(100, D, n) = $(min(100, D, n))"
    ))
    n ≥ 7 ||
        throw(ArgumentError("n=$n is too small: σ needs at least 6 other points (n ≥ 7)"))

    Xp, center, xmin, xmax, basis, proj = _preprocess(Xm, apply_pca, n_components)
    dist, tree = _knn_for_sigma(Xp)
    σ = _sigma(dist)

    # Counts come from `pairs`, so the model matches what was optimized.
    n_neighbors_r = size(pairs.neighbors, 1)
    n_MN = size(pairs.mn, 1)
    n_FP = size(pairs.fp, 1)

    Y = _init_embedding(init, Xp, basis, n_components, rng)

    loss_history, snap_iters_final, snaps = _pacmap_run!(
        Y, pairs, n_components, n, lr, n_iters_t, backend, snapshots
    )

    return PaCMAP(
        Y, Xp, center, T(xmin), T(xmax), basis, proj, tree, σ, pairs,
        D, n_neighbors_r, n_MN, n_FP, T(MN_ratio), T(FP_ratio), T(lr), n_iters_t,
        apply_pca, loss_history, snap_iters_final, snaps
    )
end
