## Size checks ##

# The mid-near sampler needs 6 distinct candidates for each point's last draw, and σ needs
# 6 other points (`n ≥ 7`, which `n ≥ n_MN + 6` misses when `n_MN = 0`)
function _check_sizes(n::Int, n_MN::Int)
    n_MN == 0 || n ≥ n_MN + 6 ||
        throw(ArgumentError(
            "n=$n is too small: the mid-near sampler needs n ≥ n_MN + 6 = $(n_MN + 6)"))
    n ≥ 7 ||
        throw(ArgumentError("n=$n is too small: σ needs at least 6 other points (n ≥ 7)"))
    return nothing
end

## Neighbor scaling ##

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
# test/pacmap/support/pacmap_python_parity_rng.jl adds methods to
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
            # The second closest: the first minimum, then the first minimum of the rest
            a = 1
            for t in 2:6
                d[t] < d[a] && (a = t)
            end
            b = a == 1 ? 2 : 1
            for t in (b + 1):6
                t != a && d[t] < d[b] && (b = t)
            end
            out[m, i] = Int32(cand[b])
            push!(reject, cand[b])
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
    sample_pairs(m::AbstractPaCMAP, X; rng=Random.default_rng()) -> PaCMAPPairs

The neighbor, mid-near and further pairs that a fit of `m` on `X` (`D × n`) optimizes, with
`rng` for the mid-near and further draws. `fit(m, X; pairs, rng)` then reuses them: with
`PCAInit`, it equals `fit(m, X; rng)` when both `rng` start in the same state. LocalMAP
also draws from the `rng` of `fit`, so pass one to it.
"""
function sample_pairs(m::AbstractPaCMAP, X::AbstractMatrix{<:Real};
        rng::AbstractRNG = Random.default_rng())
    return _draw_pairs(prepare(m, X), rng)
end

# The mid-near and further pairs of a prepared graph, drawn from `rng`
function _draw_pairs(g::PaCMAPGraph, rng::AbstractRNG)
    mn = _sample_mn_pairs(g.Xp, g.n_MN, rng)
    fp = _sample_fp_pairs(g.neighbors, g.n_FP, rng)
    return PaCMAPPairs(g.neighbors, mn, fp, g.n)
end

# The pair graph of already preprocessed `X`, for the pair-parity tests
function _sample_pairs(
        X::AbstractMatrix{T}, n_neighbors::Int, n_MN::Int, n_FP::Int;
        rng::AbstractRNG = Random.default_rng()
) where {T <: AbstractFloat}
    n = size(X, 2)
    _check_sizes(n, n_MN)

    idx, dist, _ = _knn(X, n_neighbors + 50)
    σ = _sigma(dist)
    neighbors = _sample_neighbor_pairs(idx, dist, σ, n_neighbors)
    mn = _sample_mn_pairs(X, n_MN, rng)
    fp = _sample_fp_pairs(neighbors, n_FP, rng)

    return PaCMAPPairs(neighbors, mn, fp, n)
end
