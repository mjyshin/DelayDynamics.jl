## Preprocessing ##

"""
    _preprocess(X, apply_pca) -> (Xp, center, xmin, xmax, basis, proj)

Preprocess `X` (`D × n`) as the reference's `preprocess_X`. If `D > 100 && apply_pca`: center,
then reduce to `r = min(100, D, n)` dims (`proj` is `r × D`; `basis`, `xmin`, `xmax` unused).
Else: subtract the global min, divide by the global max, center (`basis` is the init PCA).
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

# Exact SVD in place of sklearn's randomized `TruncatedSVD`. `MultivariateStats.PCA` cannot
# force exactly `r` components (`pratio=1` still truncates rank-deficient data).
function _svd_reduce(Xc::AbstractMatrix{T}, r::Int) where {T <: AbstractFloat}
    F = svd(Xc)
    U, S, V = F.U[:, 1:r], F.S[1:r], F.V[:, 1:r]
    _svd_flip!(U, V)
    return Diagonal(S) * V', Matrix(U')
end

# Component basis (`n_components × D`) for the D≤100 branch's PCA init.
function _svd_reduce_basis(Xp::AbstractMatrix{T}, n_components::Int) where {T <:
                                                                            AbstractFloat}
    F = svd(Xp)
    U, V = F.U[:, 1:n_components], F.V[:, 1:n_components]
    _svd_flip!(U, V)
    return Matrix(U')    # n_components × D
end

# sklearn `svd_flip(u, v, u_based_decision=False)`, in place.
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

# KDTree measured faster than BallTree up to D=50.
function _build_tree(X::AbstractMatrix{<:AbstractFloat})
    D = size(X, 1)
    return D ≤ 50 ? KDTree(X) : BallTree(X)
end

"""
    _knn_extra(X, n_neighbors) -> (idx, dist, tree)

Return each point's `min(n_neighbors+50, n-1)` nearest other points (exact, Euclidean).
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

Return the 6 nearest other points per point: enough for [`_sigma`](@ref) on the `pairs=` path.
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

Return each point's mean distance to its 4th–6th nearest other point, floored at `1e-10`.
Requires at least 6 candidates per point (`n ≥ 7`).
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
        s ≤ 1e-10 && (n_floored += 1)    # Float64 `s`: duplicates give exactly 0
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

Keep each point's `n_neighbors` candidates closest by the scaled distance `d² / σᵢ / σⱼ` (the
reference's association order, in Float64). Ties keep index order (stable sort), where the
reference's `np.argsort` is unstable.
"""
function _sample_neighbor_pairs(
        idx::Vector{Vector{Int}}, dist::Vector{Vector{T}}, σ::Vector{T}, n_neighbors::Int
) where {T <: AbstractFloat}
    n = length(idx)
    out = Matrix{Int32}(undef, n_neighbors, n)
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
        sortperm!(order, scaled; alg = MergeSort)    # stable tie-break
        for r in 1:n_neighbors
            out[r, i] = Int32(cand[order[r]])
        end
    end
    return out
end

## Mid-near and further-point samplers ##

# 1-based draw in `1:n`. Test seam:
# test/subpkg/ManifoldApproximations/support/pacmap_python_parity_rng.jl adds methods to
# `_randint1` and `_reject_sample!`.
_randint1(r::AbstractRNG, n::Integer) = rand(r, 1:n)

"""
    _reject_sample!(rng, out, n_samples, n, self_idx, reject) -> out

Fill `out[1:n_samples]` with distinct indices in `1:n`, excluding `self_idx` and `reject`.
Rejection order matches the reference's `sample_FP`: self, then earlier draws, then `reject`.
Throws if too few indices are eligible.
"""
function _reject_sample!(
        rng, out::AbstractVector{Int}, n_samples::Int, n::Int, self_idx::Int, reject
)
    # Lower bound: `self_idx ∈ reject` would make one more index eligible.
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

Return `n_MN × n` mid-near pairs: per pair, draw 6 distinct candidates (excluding `i` and its
earlier picks) and take the second closest by raw distance.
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
            insert!(cand, closest, popped)
            insert!(d, closest, 0.0)    # placeholder; overwritten next round
        end
    end
    return out
end

"""
    _sample_fp_pairs(neighbors, n_FP, rng) -> Matrix{Int32}

Return `n_FP × n` further pairs: distinct random points that are not `i` or its neighbors.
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

Build the neighbor, mid-near and further-point graph for preprocessed `X` (`D × n`), with
`rng` for the mid-near and further-point draws. Reuse the result through `fit(...; pairs=)`.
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
