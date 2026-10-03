## Preprocessing ##

# The reference has two genuinely different preprocessing branches, selected by
# `D > 100 && apply_pca && distance == :euclidean` (not by `apply_pca` alone):
#
#   Branch A (D>100): center (per-column mean), reduce to min(100,D) dims via SVD (the
#     reference uses sklearn's randomized TruncatedSVD; this package uses an exact SVD
#     instead — a deliberate, documented divergence, see `_svd_reduce`'s docstring). The
#     reduced data becomes the working `X` for k-NN.
#   Branch B (D≤100 — the branch every fixture in this package's test suite exercises):
#     subtract a GLOBAL SCALAR min(X), divide by a GLOBAL SCALAR max(X-min) (both matrix-
#     wide, not per-column), THEN per-column center. `apply_pca` does NOT make this branch
#     a no-op. The data stays at its full ambient dimensionality for k-NN; PCA fires
#     separately, only to build the init embedding.
#
# `xmin`/`xmax` are meaningless placeholders (`0`) on Branch A, matching the reference.

"""
    _preprocess(X, apply_pca) -> (Xp, center, xmin, xmax, basis, proj)

Preprocess `X` (`D × n`) exactly as the reference package's `preprocess_X` does. See this
file's header comment for the two branches. `basis` is the PCA components (`n_components ×
D`) used only to build [`PCAInit`](@ref)'s embedding on Branch B, or `nothing` on Branch A
(where the leading rows of the already-reduced `Xp` serve that role directly). `proj` is the
Branch A projection (`r × D`, `Xp = proj * Xc`) that `predict` applies to new points, or
`nothing` on Branch B.
"""
function _preprocess(
        X::AbstractMatrix{T}, apply_pca::Bool, n_components::Int
) where {T <: AbstractFloat}
    D = size(X, 1)
    if D > 100 && apply_pca
        center = vec(mean(X; dims = 2))
        Xc = X .- center
        Xp, proj = _svd_reduce(Xc, min(100, D, size(Xc, 2)))
        return Xp, center, zero(T), zero(T), nothing, proj
    else
        xmin = minimum(X)
        X1 = X .- xmin
        xmax = maximum(X1)
        xmax > zero(T) || throw(ArgumentError(
            "X is constant (every entry equals $xmin) — PaCMAP has no meaningful embedding " *
            "for data with zero spread; dividing by xmax=0 would silently produce NaN"
        ))
        X2 = X1 ./ xmax
        center = vec(mean(X2; dims = 2))
        Xp = X2 .- center
        basis = _svd_reduce_basis(Xp, n_components)
        return Xp, center, xmin, xmax, basis, nothing
    end
end

# Exact (not randomized) SVD-based dimensionality reduction, replacing the reference's
# sklearn `TruncatedSVD` (a randomized algorithm with its own RNG — a third, independent
# source of stochasticity in the reference that this package does not attempt to reproduce).
# Verified inconsequential, not just assumed: on a 5000x300 fixture, randomized TruncatedSVD
# vs. this exact SVD agree to ~1e-6 relative error on the leading components PCA-init actually
# uses, diverge only in the numerically-uninteresting trailing ~2 components (which carry
# ~1e-5 of the total variance), and the resulting embeddings' Random Triplet Accuracy differ
# by 0.0001. Applies sklearn's own
# `svd_flip` sign convention (largest-magnitude entry of each left singular vector made
# positive) so results are at least sign-deterministic and comparable up to that convention,
# mirroring the `fix_signs!` precedent in `DiffusionMaps/fit.jl`.
function _svd_reduce(Xc::AbstractMatrix{T}, r::Int) where {T <: AbstractFloat}
    F = svd(Xc)
    U, S, V = F.U[:, 1:r], F.S[1:r], F.V[:, 1:r]
    _svd_flip!(U, V)
    # r × n scores (= U'Xc), and the r × D projection for new points (sklearn `transform`).
    return Diagonal(S) * V', Matrix(U')
end

# Same SVD, returning only the component basis (n_components × D), for Branch B's
# init-only PCA (the working data `Xp` itself is NOT replaced by this reduction). `U`
# (D × D, the AMBIENT-space left singular vectors) holds the component directions — not `V`
# (n × n, the sample-space right singular vectors `_svd_reduce` uses for scores).
function _svd_reduce_basis(Xp::AbstractMatrix{T}, n_components::Int) where {T <:
                                                                            AbstractFloat}
    F = svd(Xp)
    U, V = F.U[:, 1:n_components], F.V[:, 1:n_components]
    _svd_flip!(U, V)
    return Matrix(U')    # n_components × D
end

# sklearn's `svd_flip(u, v, u_based_decision=False)`: for each component, find the row of `U`
# with the largest absolute value and force that entry positive, flipping the matching column
# of `V` to compensate. In place on both. `u_based_decision=False` (not `=True`) is the
# correct citation here: both callers pass `U` as the AMBIENT-space singular vectors (see
# `_svd_reduce`'s and `_svd_reduce_basis`'s own comments on which of `F.U`/`F.V` plays that
# role for each), which is the orientation sklearn's own `PCA`/`TruncatedSVD` use internally
# (checked against sklearn 1.6.1's `_pca.py`/`_truncated_svd.py`, both of which call
# `svd_flip(..., u_based_decision=False)`) — not the sample-space orientation `=True` denotes.
# Mathematically the flip is harmless either way (PaCMAP's loss depends only on pairwise
# distances in Y, invariant to any orthogonal reflection of the PCA init), so this is a
# citation-accuracy fix, not a behavior change.
function _svd_flip!(U::AbstractMatrix{T}, V::AbstractMatrix{T}) where {T <: AbstractFloat}
    for j in axes(U, 2)
        col = view(U, :, j)
        idx = argmax(i -> abs(col[i]), eachindex(col))
        if col[idx] < zero(T)
            U[:, j] .*= -one(T)
            V[:, j] .*= -one(T)
        end
    end
    return U, V
end

## k-NN backend ##

# House convention (confirmed with the user: v1 targets ≤~100K points, well inside where
# exact search is practical — no approximate backend). Tree choice by ambient dimension:
# `KDTree` vs `BallTree`, measured head-to-head (`allknn(k=60)`, n=10,000, build+query) across
# Gaussian blobs, swiss-roll-lifted-into-D, and uniform-cube data. `KDTree` won everywhere
# from D=5 up to D=50 (up to 2.2x at D=20-30); the crossover to `BallTree` being competitive
# only appears around D≈50-100, and even then only on data whose intrinsic dimension is much
# lower than its ambient one. A one-line comment can't safely generalize past what was
# measured, so the threshold below is set where `KDTree` is unambiguously still winning
# rather than at the (data-dependent, harder-to-pin-down) true crossover.
function _build_tree(X::AbstractMatrix{<:AbstractFloat})
    D = size(X, 1)
    return D ≤ 50 ? KDTree(X) : BallTree(X)
end

"""
    _knn_extra(X, n_neighbors) -> (idx, dist, tree)

The candidate pool for neighbor-pair selection: each point's `min(n_neighbors+50, n-1)`
nearest *other* points (self excluded by index, not by assuming it sorts first — see
`allknn`'s own convention), Euclidean, exact.
"""
function _knn_extra(X::AbstractMatrix{<:AbstractFloat}, n_neighbors::Int)
    n = size(X, 2)
    n_extra = min(n_neighbors + 50, n - 1)
    tree = _build_tree(X)
    idx, dist = allknn(tree, n_extra, true)
    return idx, dist, tree
end

"""
    _knn_for_sigma(X) -> (dist, tree)

Just enough of a k-NN query to compute [`_sigma`](@ref) (each point's 4th-6th nearest
*other* point) — used on the `fit(PaCMAP, ...; pairs=)` bypass path, where the full
`n_neighbors+50`-candidate pool [`_knn_extra`](@ref) builds for neighbor-pair *selection* is
wasted work: selection itself is skipped whenever `pairs` is supplied, and σ never reads past
index 6 of each point's candidate list regardless of how many were fetched.
"""
function _knn_for_sigma(X::AbstractMatrix{<:AbstractFloat})
    n = size(X, 2)
    n_extra = min(6, n - 1)
    tree = _build_tree(X)
    _, dist = allknn(tree, n_extra, true)
    return dist, tree
end

"""
    _sigma(dist) -> Vector{T}

Per-point distance scale: the mean of the 4th-6th nearest (self-excluded) neighbor
distances, floored at `1e-10`. `dist` is the per-point vector-of-vectors from `allknn`
(`dist[i]` sorted ascending, `dist[i][1]` the nearest genuine neighbor). Requires each
`dist[i]` to hold at least 6 candidates — callers must ensure `n ≥ 7` (`_knn_extra`'s
`n_extra = min(n_neighbors+50, n-1)` collapses below 6 once `n ≤ 6`); this is deliberately
NOT `@inbounds` — the read is 3 scalars per point, immeasurably cheap, and an out-of-bounds
read here degrades silently into a plausible-looking but wrong σ rather than an error.
"""
function _sigma(dist::Vector{<:Vector{T}}) where {T <: AbstractFloat}
    n = length(dist)
    σ = Vector{T}(undef, n)
    n_floored = 0
    for i in 1:n
        length(dist[i]) ≥ 6 || throw(ArgumentError(
            "_sigma needs ≥6 candidate distances per point, got $(length(dist[i])) for " *
            "point $i (n=$n too small — need n ≥ 7)"
        ))
        s = (Float64(dist[i][4]) + Float64(dist[i][5]) + Float64(dist[i][6])) / 3.0
        σ[i] = T(max(s, 1e-10))
        # `s ≤ 1e-10` (not `σ[i] == T(1e-10)`) is the actual condition under which `max`
        # above took its floor branch — comparing the un-narrowed Float64 `s` against the
        # floor, rather than the narrowed `σ[i]` against `T(1e-10)`, avoids miscounting a
        # genuine `s` just above `1e-10` that happens to *round* to `Float32(1e-10)` on
        # narrowing as floored. (`s == 1e-10` — what an earlier version of this check used —
        # is wrong in the other direction: the common real case is exact duplicate points,
        # where `s` is exactly `0.0`, which is `≤ 1e-10` but not `== 1e-10`, so that
        # comparison silently never counted the flooring it exists to detect.)
        s ≤ 1e-10 && (n_floored += 1)
    end
    if n_floored > 0
        @warn "$n_floored / $n points have a σ floored at 1e-10 (≥6 near-duplicate " *
              "neighbors) — likely a data issue; affected points' scaled distances may " *
              "be unreliable."
    end
    return σ
end

"""
    _sample_neighbor_pairs(idx, dist, σ, n_neighbors) -> Matrix{Int32}

Re-rank each point's k-NN candidate pool by the σ-scaled distance
`d² / σᵢ / σⱼ` (two successive divisions, not `d²/(σᵢσⱼ)` — matches the reference's
association order) and keep the `n_neighbors` closest. Returns `n_neighbors × n` `Int32`
adjacency (1-based).

Computed here in `Float64` throughout, unlike the reference's `Float32` — a deliberate
precision improvement, not a rounding-order match: the *association order* (`a/b/c`, not
`a/(b·c)`) is kept because it's what the reference computes, but doing the divisions
themselves in `Float64` removes spurious near-tie reorderings a `Float32` computation would
be prone to, without giving up anything (this array is used only for ranking, never fed back
into the `Float32`-accumulating optimization). Same reasoning applies to `_sigma`'s `Float64`
mean vs. the reference's `Float32` one.

Ties are broken by a stable sort on index order — the reference's `np.argsort` is an
*unstable* introsort, so exact tie-breaking cannot be reproduced across languages; this is a
documented, out-of-parity-scope gap (relevant only for exactly-duplicated points).
"""
function _sample_neighbor_pairs(
        idx::Vector{Vector{Int}}, dist::Vector{Vector{T}}, σ::Vector{T}, n_neighbors::Int
) where {T <: AbstractFloat}
    n = length(idx)
    out = Matrix{Int32}(undef, n_neighbors, n)
    # `scaled`/`order` are hoisted out of the loop (allknn returns the same candidate-pool
    # size for every point, so one allocation covers the whole call) — `_knn_extra`'s
    # candidate pool is small (≤~60), so this only matters at scale, but at n=20,000 it cuts
    # this function's own time ~2.2x and its allocation ~2.4x (measured). `resize!` below is
    # a correctness fallback, not the expected path, in case a caller ever hands in ragged
    # candidate lists.
    scaled = Vector{Float64}(undef, n > 0 ? length(idx[1]) : 0)
    order = Vector{Int}(undef, length(scaled))
    @inbounds for i in 1:n
        cand = idx[i]
        n_extra = length(cand)
        if n_extra != length(scaled)
            resize!(scaled, n_extra)
            resize!(order, n_extra)
        end
        for r in 1:n_extra
            j = cand[r]
            d2 = Float64(dist[i][r])^2
            scaled[r] = d2 / Float64(σ[i]) / Float64(σ[j])
        end
        # `sortperm!` (not `partialsortperm!`): only the top n_neighbors are used below, but
        # `partialsortperm!` doesn't offer `MergeSort`'s stable tie-break, which the
        # docstring above documents as a deliberate (if out-of-parity-scope) choice —
        # `sortperm!` keeps that guarantee while still eliminating the per-point allocation.
        sortperm!(order, scaled; alg = MergeSort)
        for r in 1:n_neighbors
            out[r, i] = Int32(cand[order[r]])
        end
    end
    return out
end

## Mid-near and further-point samplers ##

# RNG dispatch seam: `_reject_sample!` below is generic over any object `_randint1` has a
# method for, not hardcoded to `AbstractRNG`. In ordinary use only this one method is ever
# hit; `test/subpkg/support/pacmap_python_parity_rng.jl` adds a second method (for
# `NumpyLegacyMT19937`, a from-scratch bit-exact NumPy-legacy-RNG port) so that test-only file
# can validate this package's sampling *algorithm* against the reference package's own
# per-slot-reseed sampling by reusing `_reject_sample!` unchanged, rather than duplicating it.
# Returns a 1-based index in `1:n`.
_randint1(r::AbstractRNG, n::Integer) = rand(r, 1:n)

"""
    _reject_sample!(rng, out, n_samples, n, self_idx, reject) -> out

Fill `out[1:n_samples]` with `n_samples` distinct indices in `1:n`, none equal to `self_idx`
and none in `reject` (an iterable of valid indices) — matching the reference `sample_FP`'s
rejection order exactly: check self first, then already-accepted draws so far, then `reject`.
Membership testing consumes no randomness, only the draw sequence does — this may safely use
a `Set`/linear scan instead of the reference's own linear scans without affecting parity.

Guards against the same non-terminating-loop hazard the reference has no protection against:
throws if `n_samples` exceeds the number of eligible indices, rather than spinning forever.
"""
function _reject_sample!(
        rng, out::AbstractVector{Int}, n_samples::Int, n::Int, self_idx::Int, reject
)
    # Conservative LOWER bound on the true eligible count: if `self_idx ∈ reject` (neither
    # caller does this today, but nothing here assumes otherwise), the true count is
    # `n - length(reject)`, one more than `n_eligible` — so this can reject a call that would
    # actually have succeeded, never accept one that would actually have hung.
    n_eligible = n - 1 - length(reject)
    n_samples ≤ max(n_eligible, 0) || throw(ArgumentError(
        "cannot sample $n_samples distinct indices from $n_eligible eligible candidates " *
        "(n=$n, self=$self_idx, |reject|=$(length(reject)))"
    ))
    @inbounds for s in 1:n_samples
        while true
            j = _randint1(rng, n)
            j == self_idx && continue
            accepted = true
            for k in 1:(s - 1)
                if out[k] == j
                    accepted = false
                    break
                end
            end
            accepted && j in reject && (accepted = false)
            if accepted
                out[s] = j
                break
            end
        end
    end
    return out
end

"""
    _sample_mn_pairs(X, n_MN, rng) -> Matrix{Int32}

Mid-near pairs: for each point `i`, `n_MN` times, draw 6 distinct candidates (excluding `i`
and its previously-drawn mid-near partners this round), rank them by **raw, unscaled**
distance in `X`'s own metric (not the σ-scaled distance neighbor pairs use), drop the
closest, and pair `i` with the closest of the remaining 5 — the 2nd-order statistic of the 6,
which is exactly what "drop the global minimum, take the new minimum" computes for any tie
configuration. Returns `n_MN × n` `Int32` adjacency.
"""
function _sample_mn_pairs(X::AbstractMatrix{T}, n_MN::Int, rng) where {T <: AbstractFloat}
    n = size(X, 2)
    out = Matrix{Int32}(undef, n_MN, n)
    cand = Vector{Int}(undef, 6)
    d = Vector{Float64}(undef, 6)
    reject = Int[]    # this point's previously-picked MN partners, grows each round
    @inbounds for i in 1:n
        empty!(reject)
        for m in 1:n_MN
            _reject_sample!(rng, cand, 6, n, i, reject)
            for t in 1:6
                d[t] = 0.0
                for dd in axes(X, 1)
                    d[t] += Float64(X[dd, i] - X[dd, cand[t]])^2
                end
                d[t] = sqrt(d[t])
            end
            closest = argmin(d)
            deleteat!(d, closest)
            popped = cand[closest]
            deleteat!(cand, closest)
            picked_pos = argmin(d)
            picked = cand[picked_pos]
            out[m, i] = Int32(picked)
            push!(reject, picked)
            # restore cand/d to length 6 for the next round (deleteat! shrank them)
            insert!(cand, closest, popped)
            insert!(d, closest, 0.0)    # placeholder value, unused before next overwrite
        end
    end
    return out
end

"""
    _sample_fp_pairs(neighbors, n_FP, rng) -> Matrix{Int32}

Further pairs: for each point `i`, `n_FP` distinct candidates excluding `i` and its
`n_neighbors` neighbor-pair partners (`neighbors[:,i]`). Returns `n_FP × n` `Int32` adjacency.
"""
function _sample_fp_pairs(neighbors::Matrix{Int32}, n_FP::Int, rng)
    n = size(neighbors, 2)
    out = Matrix{Int32}(undef, n_FP, n)
    cand = Vector{Int}(undef, n_FP)
    @inbounds for i in 1:n
        reject = view(neighbors, :, i)
        _reject_sample!(rng, cand, n_FP, n, i, reject)
        out[:, i] .= Int32.(cand)
    end
    return out
end

## Assembly ##

"""
    sample_pairs(X, n_neighbors, n_MN, n_FP; rng=Random.default_rng()) -> PaCMAPPairs

Build the full neighbor/mid-near/further-point graph for the (preprocessed) data `X`
(`D × n`), using `rng` (any `AbstractRNG`) for the mid-near/further-point draws. Exported as
part of the public API so a graph can be built once and reused (e.g. across `n_components`
values) or inspected independently of a full `fit` call.
"""
function sample_pairs(
        X::AbstractMatrix{T}, n_neighbors::Int, n_MN::Int, n_FP::Int;
        rng::AbstractRNG = Random.default_rng()
) where {T <: AbstractFloat}
    n = size(X, 2)
    n ≥ n_MN + 6 || throw(ArgumentError(
        "n=$n is too small: the mid-near sampler needs n ≥ n_MN + 6 = $(n_MN + 6) to " *
        "guarantee 6 distinct candidates for every point's last mid-near draw"
    ))
    n ≥ 7 || throw(ArgumentError(
        "n=$n is too small: σ needs at least 6 other points (n ≥ 7)"
    ))

    idx, dist, _ = _knn_extra(X, n_neighbors)
    σ = _sigma(dist)
    neighbors = _sample_neighbor_pairs(idx, dist, σ, n_neighbors)
    mn = _sample_mn_pairs(X, n_MN, rng)
    fp = _sample_fp_pairs(neighbors, n_FP, rng)

    return PaCMAPPairs(neighbors, mn, fp, n)
end
