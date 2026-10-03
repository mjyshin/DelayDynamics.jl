## Embedding initialization ##

"""
    _init_embedding(init, Xp, basis, n_components, rng) -> Matrix{T}

Build the initial `n_components × n` embedding per `init` — see [`PaCMAPInit`](@ref)'s
concrete subtypes for what each one does. `rng` is threaded through for [`RandomInit`](@ref)
alone (the only stochastic case); the other three methods ignore it — accepting it uniformly
across all four methods, rather than only where it's used, is what lets the call site pass
one `rng` without a special case, and is what makes `RandomInit` actually honor
`fit`'s `rng=` kwarg (see [`RandomInit`](@ref)'s docstring for why this matters).
"""
function _init_embedding(
        ::PCAInit, Xp::Matrix{T}, basis::Union{Nothing, Matrix{T}},
        n_components::Int, ::AbstractRNG
) where {T <: AbstractFloat}
    # Branch A already reduced Xp to (≤100) dims via SVD — its leading rows serve as the
    # PCA-init directly. Branch B keeps Xp at full ambient dimensionality, so `basis`
    # (computed separately by `_preprocess`) projects it down.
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

# Split out of `fit(PaCMAP, ...)` so `ConsensusMAPs.fit(ConsensusPaCMAP, ...; n_embeddings>1)`
# can build the neighbor graph ONCE and reuse it across all `n_embeddings` independent fits,
# instead of paying for it `n_embeddings` times over. This split is a pure refactor of what
# `fit(PaCMAP, ...)` already computed in the `pairs===nothing` case — see `_pacmap_optimize`
# for the other half, and `fit`'s own body below for how the two are recombined for ordinary
# single-fit use.
#
# The split is safe to share across an ensemble because every field this computes is fully
# determined by `(X, n_neighbors, MN_ratio, FP_ratio, apply_pca)` alone, with NO randomness
# involved anywhere in this function: `_preprocess`'s SVD is exact (`svd`), not the reference
# package's randomized `TruncatedSVD` (see `_svd_reduce`'s own docstring — this exactness is
# precisely what makes repeated calls on the same `X` bit-identical, verified directly), and
# `_knn_extra`/`_sigma`/`_sample_neighbor_pairs` take no RNG at all. The only per-fit
# stochasticity in PaCMAP — mid-near/further-point pair *sampling* — happens entirely in
# `_pacmap_optimize`, which is exactly what `ConsensusPaCMAP`'s own docstring already claims
# is the sole source of cross-fit diversity; sharing everything computed here changes nothing
# about that.
"""
    _pacmap_graph_prep(X, n_components; n_neighbors=10, MN_ratio=0.5, FP_ratio=2.0,
                        apply_pca=true, distance=:euclidean) -> NamedTuple

Build everything about a PaCMAP fit that depends only on `X`/`n_neighbors`/`MN_ratio`/
`FP_ratio`/`apply_pca` and involves no randomness: preprocessing, the k-NN tree, σ, and
neighbor-pair selection. Returns a `NamedTuple` consumed by [`_pacmap_optimize`](@ref), which
adds the one thing this doesn't compute — fresh mid-near/further-point pairs — and runs the
optimization. Internal; reachable by qualified name (`PaCMAPs._pacmap_graph_prep`) for
`ConsensusMAPs.fit(ConsensusPaCMAP, ...)` to call once per ensemble rather than once per
member. See this file's header comment for why sharing this across an ensemble is safe.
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
    # min(100,D): Branch A's Y=0.01*X[:,1:n_dims] silently truncates the PCA-init basis past
    # 100 dims in the reference — so n_components above 100 there would silently produce an
    # embedding using fewer components than requested, rather than the requested count; this
    # check turns that into an explicit error instead. min(...,n): a well-defined SVD/PCA
    # reduction needs at least n_components points to begin with, regardless of ambient
    # dimension.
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
    # The stronger of the reference's two n_FP clamps (decide_num_pairs's, not
    # generate_pair's weaker one) — this is what guarantees the FP rejection sampler
    # terminates.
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
    # Independent of n_MN: σ (needed regardless of whether pairs= bypasses sampling) reads
    # each point's 4th-6th nearest *other*-point distance, which needs ≥6 candidates, i.e.
    # n ≥ 7 — the n_MN+6 check above is insufficient on its own when n_MN=0 (n=6 would pass
    # it). See `_sigma`.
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

# Factored out so the `pairs===nothing` path (via `_pacmap_optimize` below) and the
# `pairs=<given>` bypass path (in `fit`'s own body, which does not go through
# `_pacmap_optimize` — see that branch's comment for why the two paths' *graph* handling
# stays separate) run the *exact same* iteration loop rather than two independently
# maintained copies. Before this split, the two copies were identical by construction because
# there was only one `fit` body; a prior refactor pass reintroduced a second copy of this loop
# with no test exercising both paths at non-trivial iteration counts for equivalence — this
# closes that gap structurally instead of relying on a test to catch future drift.
"""
    _pacmap_run!(Y, pairs, n_components, n, lr, n_iters_t, backend, snapshots)
        -> (loss_history, snap_iters, snaps)

Run the three-phase Adam optimization loop in place on `Y` (already initialized) against a
fully-built `pairs::PaCMAPPairs`, for `sum(n_iters_t)` total iterations. `n_iters_t` must
already be resolved to an `NTuple{3,Int}` (callers validate `num_iters` themselves, before any
RNG-consuming work, so an invalid `num_iters` fails fast rather than after pair sampling).
Returns the per-iteration loss history and any requested snapshots.
"""
function _pacmap_run!(
        Y::Matrix{T}, pairs::PaCMAPPairs, n_components::Int, n::Int, lr::Real,
        n_iters_t::NTuple{3, Int}, backend::GradientBackend,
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
        # `_phase_weights` always returns Float32 (matching the reference's own Float32
        # weights, load-bearing for T=Float32 parity — see its docstring); widen to T here
        # for a T=Float64 fit, which has no parity claim to preserve.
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

The stochastic half of a PaCMAP fit, given an already-built [`_pacmap_graph_prep`](@ref)
result `prep`: draws fresh mid-near/further-point pairs from `rng`, initializes `Y` (also
from `rng`, for [`RandomInit`](@ref)), and runs the Adam loop. Keyword names/defaults
deliberately mirror `fit(PaCMAP, ...)`'s own for the parameters they share — not merely for
consistency, but so `ConsensusMAPs.fit(ConsensusPaCMAP, ...)` can forward a filtered subset of
its own `kwargs...` straight through without re-stating any default value (a default stated
in two places is a default that can silently drift out of sync; the keyword *names* still
have to be listed in the filter, but never their values — see that file's call site).
`MN_ratio`/`FP_ratio` are stored on the returned struct as-is (the resolved `n_MN`/`n_FP`
counts already live in `prep`) — passed separately because [`PaCMAP`](@ref) keeps the ratio
and the resolved count as distinct fields. Calling this repeatedly on the same `prep` with
different `rng`s is exactly what `ConsensusMAPs.fit(ConsensusPaCMAP, ...; n_embeddings>1)` does
to build an ensemble without repeating `prep`'s (much more expensive) graph-construction work.
"""
function _pacmap_optimize(
        prep::NamedTuple;
        init::PaCMAPInit = PCAInit(),
        MN_ratio::Real = 0.5,
        FP_ratio::Real = 2.0,
        lr::Real = 1.0,
        num_iters::Union{Int, NTuple{3, Int}} = (100, 100, 250),
        backend::GradientBackend = SerialBackend(),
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

Fit a PaCMAP embedding to `X` (`D × n`). MultivariateStats-style entry point.

# Keyword arguments
- `n_neighbors::Union{Nothing,Int}=10`: number of neighbor pairs per point. `nothing` opts
  into the reference's `n>10000` adaptive rule (`10 + 15·(log10(n)-4)`) — this rule is **not**
  the default, matching the reference package's own default (`n_neighbors=10` unconditionally
  unless the caller explicitly asks for `nothing`).
- `MN_ratio::Real=0.5`, `FP_ratio::Real=2.0`: mid-near/further pair counts, as a ratio of
  `n_neighbors` (`round(Int, n_neighbors*ratio)`).
- `lr::Real=1.0`: Adam learning rate.
- `num_iters::Union{Int,NTuple{3,Int}}=(100,100,250)`: iterations per phase. An `Int k` gives
  `(100, 100, k)` (total `200+k`), matching the reference's own int-to-tuple rule exactly —
  **not** `(100, 100, k-200)`.
- `apply_pca::Bool=true`: whether the `D>100` preprocessing branch may fire.
- `init::PaCMAPInit=PCAInit()`: see [`PaCMAPInit`](@ref).
- `pairs::Union{Nothing,PaCMAPPairs}=nothing`: bypass graph construction with a precomputed
  (or reference-dumped) graph. The k-NN tree/`σ` are still computed regardless (needed for
  `predict`), only pair *selection* is skipped. The returned model's `n_neighbors`/`n_MN`/
  `n_FP` are read back from `pairs`' own shapes, not from `n_neighbors`/`MN_ratio`/`FP_ratio`
  above — those three kwargs are simply unused on this path.
- `rng::AbstractRNG=Random.default_rng()`: the source of randomness for pair sampling AND
  for `init=`[`RandomInit`](@ref)'s draw (the only stochastic `init`). Passing the same
  `rng=` to two otherwise-identical calls gives a bit-identical fit end to end, regardless of
  `init`.
- `distance::Symbol=:euclidean`: only `:euclidean` is implemented; anything else throws.
- `backend::GradientBackend=SerialBackend()`: see [`GradientBackend`](@ref).
- `snapshots::Union{Nothing,AbstractVector{Int}}=nothing`: 0-based iteration numbers at which
  to checkpoint the embedding (stored in the returned model's `snapshot_iters`/`snapshots`).

!!! note
    When `n_neighbors + n_MN + n_FP ≥ n`, all three counts are reduced to
    `⌊n/(1+MN_ratio+FP_ratio)⌋`-based values with a warning, as the reference's
    `decide_num_pairs` does (e.g. `n=30` gives `(8, 4, 17)`, not `(10, 5, 19)`).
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
        init::PaCMAPInit = PCAInit(),
        pairs::Union{Nothing, PaCMAPPairs} = nothing,
        rng::AbstractRNG = Random.default_rng(),
        distance::Symbol = :euclidean,
        backend::GradientBackend = SerialBackend(),
        snapshots::Union{Nothing, AbstractVector{Int}} = nothing
)
    if isnothing(pairs)
        # The common case: build the graph fresh, then optimize. Delegating to the same two
        # functions `ConsensusMAPs.fit(ConsensusPaCMAP, ...)` calls directly is what
        # guarantees a single ordinary `fit(PaCMAP, ...)` call and one member of an ensemble
        # produce identical distributions given identical inputs — there is only one
        # implementation of "build a graph, then optimize against it," not two that could
        # drift apart.
        prep = _pacmap_graph_prep(
            X, n_components; n_neighbors, MN_ratio, FP_ratio, apply_pca, distance
        )
        return _pacmap_optimize(
            prep; init, MN_ratio, FP_ratio, lr, num_iters, backend, snapshots, rng
        )
    end

    n_iters_t = num_iters isa NTuple{3, Int} ? num_iters : (100, 100, num_iters)

    # `pairs=` bypass: the caller supplies the whole graph, so none of `_pacmap_graph_prep`'s
    # neighbor-selection work applies — only `_preprocess` and a minimal σ-only k-NN query
    # are still needed (the k-NN tree is retained for `predict` regardless of `pairs=`).
    # Deliberately NOT unified with `_pacmap_graph_prep`/`_pacmap_optimize` for GRAPH
    # construction: this path's validation needs (no `n_neighbors`/`MN_ratio`/`FP_ratio`
    # resolution at all, since `pairs`' own shapes are authoritative) are different enough
    # that forcing it through those two functions would mean threading a `pairs` override
    # through both, for a path only `fit` itself (never `ConsensusMAPs`) uses. The Adam
    # OPTIMIZE loop itself, below, still goes through the shared `_pacmap_run!` — there is
    # no second copy of that.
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

    # `pairs=` bypasses graph construction entirely, so the pair counts the model is actually
    # optimized against — and that `predict` later uses to build new points' own neighbor
    # sets — are whatever `pairs` holds, not whatever `n_neighbors`/`MN_ratio`/`FP_ratio`
    # resolved to (which are simply unused on this path). Deriving rather than validating
    # means the stored model's `n_neighbors`/`n_MN`/`n_FP` fields cannot silently disagree
    # with what was actually optimized.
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
