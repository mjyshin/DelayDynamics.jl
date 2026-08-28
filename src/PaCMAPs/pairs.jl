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
    _preprocess(X, apply_pca) -> (Xp, center, xmin, xmax, basis)

Preprocess `X` (`D × n`) exactly as the reference package's `preprocess_X` does. See this
file's header comment for the two branches. `basis` is the PCA components (`n_components ×
D`) used only to build [`PCAInit`](@ref)'s embedding on Branch B, or `nothing` on Branch A
(where the leading rows of the already-reduced `Xp` serve that role directly).
"""
function _preprocess(
        X::AbstractMatrix{T}, apply_pca::Bool, n_components::Int
) where {T <: AbstractFloat}
    D = size(X, 1)
    if D > 100 && apply_pca
        center = vec(mean(X; dims = 2))
        Xc = X .- center
        Xp = _svd_reduce(Xc, min(100, D, size(Xc, 2)))
        return Xp, center, zero(T), zero(T), nothing
    else
        xmin = minimum(X)
        X1 = X .- xmin
        xmax = maximum(X1)
        X2 = X1 ./ xmax
        center = vec(mean(X2; dims = 2))
        Xp = X2 .- center
        basis = _svd_reduce_basis(Xp, n_components)
        return Xp, center, xmin, xmax, basis
    end
end

# Exact (not randomized) SVD-based dimensionality reduction, replacing the reference's
# sklearn `TruncatedSVD` (a randomized algorithm with its own RNG — a third, independent
# source of stochasticity in the reference that this package does not attempt to reproduce;
# see the "Numerical-fidelity strategy" section of the design plan). Applies sklearn's own
# `svd_flip` sign convention (largest-magnitude entry of each left singular vector made
# positive) so results are at least sign-deterministic and comparable up to that convention,
# mirroring the `fix_signs!` precedent in `DiffusionMaps/fit.jl`.
function _svd_reduce(Xc::AbstractMatrix{T}, r::Int) where {T <: AbstractFloat}
    F = svd(Xc)
    U, S, V = F.U[:, 1:r], F.S[1:r], F.V[:, 1:r]
    _svd_flip!(U, V)
    return Diagonal(S) * V'    # r × n — the reduced data, PCA/TruncatedSVD scores convention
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

# sklearn's `svd_flip(u, v, u_based_decision=True)`: for each component, find the row of `U`
# with the largest absolute value and force that entry positive, flipping the matching column
# of `V` to compensate. In place on both.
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
# exact search is practical — no approximate backend). Tree choice by ambient dimension: a
# `KDTree` stops pruning effectively past D≈10-20; past that, `BallTree` (which prunes on
# intrinsic, not ambient, dimension — a real if data-dependent win, since low intrinsic
# dimension is the whole premise of PaCMAP) is used instead. `BruteTree` is reserved as a
# fallback for degenerate inputs BallTree can't build from (e.g. n ≤ D).
function _build_tree(X::AbstractMatrix{<:AbstractFloat})
    D = size(X, 1)
    return D ≤ 15 ? KDTree(X) : BallTree(X)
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
    _sigma(dist) -> Vector{T}

Per-point distance scale: the mean of the 4th-6th nearest (self-excluded) neighbor
distances, floored at `1e-10`. `dist` is the per-point vector-of-vectors from `allknn`
(`dist[i]` sorted ascending, `dist[i][1]` the nearest genuine neighbor).
"""
function _sigma(dist::Vector{<:Vector{T}}) where {T <: AbstractFloat}
    n = length(dist)
    σ = Vector{T}(undef, n)
    n_floored = 0
    @inbounds for i in 1:n
        s = (Float64(dist[i][4]) + Float64(dist[i][5]) + Float64(dist[i][6])) / 3.0
        σ[i] = T(max(s, 1e-10))
        σ[i] == T(1e-10) && (n_floored += 1)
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
`d² / σᵢ / σⱼ` (two successive divisions, not `d²/(σᵢσⱼ)` — matches the reference's rounding)
and keep the `n_neighbors` closest. Returns `n_neighbors × n` `Int32` adjacency (1-based).

Ties are broken by a stable sort on index order — the reference's `np.argsort` is an
*unstable* introsort, so exact tie-breaking cannot be reproduced across languages; this is a
documented, out-of-parity-scope gap (relevant only for exactly-duplicated points).
"""
function _sample_neighbor_pairs(
        idx::Vector{Vector{Int}}, dist::Vector{Vector{T}}, σ::Vector{T}, n_neighbors::Int
) where {T <: AbstractFloat}
    n = length(idx)
    out = Matrix{Int32}(undef, n_neighbors, n)
    @inbounds for i in 1:n
        cand = idx[i]
        n_extra = length(cand)
        scaled = Vector{Float64}(undef, n_extra)
        for r in 1:n_extra
            j = cand[r]
            d2 = Float64(dist[i][r])^2
            scaled[r] = d2 / Float64(σ[i]) / Float64(σ[j])
        end
        order = sortperm(scaled; alg = MergeSort)
        for r in 1:n_neighbors
            out[r, i] = Int32(cand[order[r]])
        end
    end
    return out
end

## Mid-near and further-point samplers ##

# RNG dispatch seam: the one place the sampling *logic* below differs between the
# bit-exact-vs-Python `NumpyLegacyMT19937` path (used only via `random_state=`) and the
# recommended `rng::AbstractRNG` path is which of these two methods gets called. Both return
# a 1-based index in `1:n`.
_randint1(r::NumpyLegacyMT19937, n::Integer) = next_bounded!(r, n) + 1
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
    n_eligible = n - 1 - length(reject)    # upper bound; reject may include self_idx already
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
    sample_pairs(X, n_neighbors, n_MN, n_FP; random_state=nothing, rng=Random.default_rng())
        -> PaCMAPPairs

Build the full neighbor/mid-near/further-point graph for the (preprocessed) data `X`
(`D × n`). `random_state` selects the bit-exact-vs-Python NumPy-legacy sampling path;
otherwise `rng` (any `AbstractRNG`) is used — see `fit`'s docstring for which one to reach
for. Exported as part of the public API so a graph can be built once and reused (e.g. across
`n_components` values) or inspected independently of a full `fit` call.
"""
function sample_pairs(
        X::AbstractMatrix{T}, n_neighbors::Int, n_MN::Int, n_FP::Int;
        random_state::Union{Nothing, Integer} = nothing,
        rng::AbstractRNG = Random.default_rng()
) where {T <: AbstractFloat}
    n = size(X, 2)
    n ≥ n_MN + 6 || throw(ArgumentError(
        "n=$n is too small: the mid-near sampler needs n ≥ n_MN + 6 = $(n_MN + 6) to " *
        "guarantee 6 distinct candidates for every point's last mid-near draw"
    ))

    idx, dist, _ = _knn_extra(X, n_neighbors)
    σ = _sigma(dist)
    neighbors = _sample_neighbor_pairs(idx, dist, σ, n_neighbors)

    mn = if isnothing(random_state)
        _sample_mn_pairs(X, n_MN, rng)
    else
        _sample_mn_pairs_deterministic(X, n_MN, Int(random_state))
    end
    fp = if isnothing(random_state)
        _sample_fp_pairs(neighbors, n_FP, rng)
    else
        _sample_fp_pairs_deterministic(neighbors, n_FP, Int(random_state))
    end

    return PaCMAPPairs(neighbors, mn, fp, n)
end

# The reference's deterministic pair samplers reseed a fresh MT19937 per (i,j) [MN] or per i
# [FP] slot — see `fit`'s docstring for why this is the only reproducible-vs-Python path, and
# gotcha #16 for why the two seed streams are left overlapping rather than "fixed."
function _sample_mn_pairs_deterministic(X::AbstractMatrix{T}, n_MN::Int, random_state::Int) where {T}
    n = size(X, 2)
    out = Matrix{Int32}(undef, n_MN, n)
    cand = Vector{Int}(undef, 6)
    d = Vector{Float64}(undef, 6)
    reject = Int[]
    @inbounds for i in 1:n
        empty!(reject)
        for m in 1:n_MN
            rng = NumpyLegacyMT19937(random_state + (i - 1) * n_MN + (m - 1))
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
            picked = cand[argmin(d)]
            out[m, i] = Int32(picked)
            push!(reject, picked)
            insert!(cand, closest, popped)
            insert!(d, closest, 0.0)
        end
    end
    return out
end

function _sample_fp_pairs_deterministic(neighbors::Matrix{Int32}, n_FP::Int, random_state::Int)
    n = size(neighbors, 2)
    out = Matrix{Int32}(undef, n_FP, n)
    cand = Vector{Int}(undef, n_FP)
    @inbounds for i in 1:n
        rng = NumpyLegacyMT19937(random_state + (i - 1))
        reject = view(neighbors, :, i)
        _reject_sample!(rng, cand, n_FP, n, i, reject)
        out[:, i] .= Int32.(cand)
    end
    return out
end
