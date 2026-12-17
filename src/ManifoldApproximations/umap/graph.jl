## The fuzzy simplicial set ##

const _SMOOTH_K_TOLERANCE = 1.0e-5
const _MIN_K_DIST_SCALE = 1.0e-3

"""
    _smooth_knn_dist(dist, k, local_connectivity) -> (σ, ρ)

Per point (column of `dist`, sorted, self or nearest first): `ρ`, the distance to the
`local_connectivity`-th nearest non-zero neighbor, and `σ` with
`Σ_{j ≥ 2} exp(-max(d_j - ρ, 0) / σ) = log2(k)`, by 64 bisection steps from `σ = 1`, as the
reference's `smooth_knn_dist`. The first column entry is left out of the sum, as in the
reference. `σ` is floored at `1e-3 ×` the mean distance.
"""
function _smooth_knn_dist(dist::Matrix{T}, k::Real, local_connectivity::Real) where {T}
    kk, n = size(dist)
    target = log2(Float64(k))
    ρ = zeros(T, n)
    σ = zeros(T, n)
    mean_all = sum(Float64, dist) / length(dist)
    index = floor(Int, local_connectivity)
    interpolation = local_connectivity - index
    nonzero = Vector{T}(undef, kk)
    @inbounds for i in 1:n
        nz = 0
        for r in 1:kk
            dist[r, i] > 0 && (nz += 1; nonzero[nz] = dist[r, i])
        end
        if nz ≥ local_connectivity
            if index > 0
                ρ[i] = nonzero[index]
                if interpolation > _SMOOTH_K_TOLERANCE
                    ρ[i] += T(interpolation) * (nonzero[index + 1] - nonzero[index])
                end
            else
                ρ[i] = T(interpolation) * nonzero[1]
            end
        elseif nz > 0
            ρ[i] = maximum(view(nonzero, 1:nz))
        end

        lo, hi, mid = 0.0, Inf, 1.0
        for _ in 1:64
            psum = 0.0
            for r in 2:kk
                d = dist[r, i] - ρ[i]
                psum += d > 0 ? exp(-(d / mid)) : 1.0
            end
            abs(psum - target) < _SMOOTH_K_TOLERANCE && break
            if psum > target
                hi = mid
                mid = (lo + hi) / 2
            else
                lo = mid
                mid = isinf(hi) ? 2mid : (lo + hi) / 2
            end
        end
        σ[i] = T(mid)
        floor_mean = ρ[i] > 0 ? sum(Float64, view(dist, :, i)) / kk : mean_all
        σ[i] < _MIN_K_DIST_SCALE * floor_mean && (σ[i] = T(_MIN_K_DIST_SCALE * floor_mean))
    end
    return σ, ρ
end

"""
    _membership(idx, dist, σ, ρ; bipartite=false) -> Matrix{T}

Edge weights `exp(-(d - ρ_i) / σ_i)`, or `1` when `d ≤ ρ_i` or `σ_i = 0`, for the `k × n`
neighbor arrays. Unless `bipartite`, a point's edge to itself gets `0`.
"""
function _membership(idx::Matrix{Int32}, dist::Matrix{T}, σ::Vector{T}, ρ::Vector{T};
        bipartite::Bool = false) where {T}
    W = similar(dist)
    @inbounds for i in axes(dist, 2), r in axes(dist, 1)

        W[r, i] = if !bipartite && idx[r, i] == i
            zero(T)
        elseif dist[r, i] - ρ[i] ≤ 0 || iszero(σ[i])
            one(T)
        else
            _exp_rounded(-((dist[r, i] - ρ[i]) / σ[i]))
        end
    end
    return W
end

# `Float32` `exp` through `Float64`: Julia's `Float32` `exp` is often 1 ulp from the C library's
# `expf` that the reference calls; this form agrees on all but a few weights. The weights set the
# transform's start, whose bits seed the parity tests' negative sampling.
_exp_rounded(x::Float32) = Float32(exp(Float64(x)))
_exp_rounded(x::AbstractFloat) = exp(x)

"""
    _fuzzy_union(idx, W, n, mix) -> SparseMatrixCSC

The directed graph `A[i, idx[r, i]] = W[r, i]`, combined as
`mix (A + Aᵀ - A∘Aᵀ) + (1 - mix) A∘Aᵀ`, with zeros removed.
"""
function _fuzzy_union(idx::Matrix{Int32}, W::Matrix{T}, n::Int, mix::Float64) where {T}
    k = size(idx, 1)
    rows = repeat(1:n; inner = k)
    A = sparse(rows, vec(Int.(idx)), vec(W), n, n)
    dropzeros!(A)
    At = sparse(transpose(A))
    P = A .* At
    G = if mix == 1
        (A + At) - P
    else
        T(mix) * ((A + At) - P) + T(1 - mix) * P
    end
    return dropzeros!(G)
end

"""
    _epochs_per_sample(w, n_epochs) -> Vector{Float64}

`n_epochs / (n_epochs w / max(w))` per edge, or `-1` for a zero weight. The denominator is
computed in the weights' type, then divided in `Float64`, as in the reference.
"""
function _epochs_per_sample(w::AbstractVector{T}, n_epochs::Int) where {T}
    wmax = maximum(w)
    out = Vector{Float64}(undef, length(w))
    for (i, w_i) in enumerate(w)
        ns = T(n_epochs) * (w_i / wmax)
        out[i] = ns > 0 ? Float64(n_epochs) / Float64(ns) : -1.0
    end
    return out
end
