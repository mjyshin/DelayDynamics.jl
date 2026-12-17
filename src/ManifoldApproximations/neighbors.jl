## Exact k-NN backend, shared by all methods ##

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
    _knn_with_self(X, k) -> (idx, dist, tree)

Each point's `k` nearest points with itself in row 1, as `k × n` matrices: `idx` (`Int32`,
1-based) and `dist`. Rows are sorted by distance. The distances are recomputed for the found
pairs as umap-learn's Euclidean does: squares of the differences in `T`, summed in `Float64`.
"""
function _knn_with_self(X::Matrix{T}, k::Int) where {T <: AbstractFloat}
    n = size(X, 2)
    1 ≤ k ≤ n || throw(ArgumentError("k must be in 1:$n, got $k"))
    tree = _build_tree(X)
    found, _ = k > 1 ? allknn(tree, k - 1, true) : ([Int[] for _ in 1:n], nothing)
    idx = Matrix{Int32}(undef, k, n)
    dist = Matrix{T}(undef, k, n)
    @inbounds for i in 1:n
        idx[1, i] = i
        dist[1, i] = zero(T)
        for r in 2:k
            j = found[i][r - 1]
            idx[r, i] = j
            dist[r, i] = _euclidean(X, i, X, j)
        end
    end
    return idx, dist, tree
end

"""
    _knn_query(tree, X, X_new, k) -> (idx, dist)

The `k` nearest training points (columns of `X`, indexed by `tree`) of each column of
`X_new`, as `k × m` matrices sorted by distance, with distances as in [`_knn_with_self`](@ref).
"""
function _knn_query(tree, X::Matrix{T}, X_new::Matrix{T}, k::Int) where {T <: AbstractFloat}
    m = size(X_new, 2)
    found, _ = knn(tree, X_new, k, true)
    idx = Matrix{Int32}(undef, k, m)
    dist = Matrix{T}(undef, k, m)
    @inbounds for i in 1:m, r in 1:k

        j = found[i][r]
        idx[r, i] = j
        dist[r, i] = _euclidean(X_new, i, X, j)
    end
    return idx, dist
end

@inline function _euclidean(A::Matrix{T}, i::Int, B::Matrix{T}, j::Int) where {T}
    s = 0.0
    @inbounds for d in axes(A, 1)
        δ = A[d, i] - B[d, j]
        s += Float64(δ * δ)
    end
    return T(sqrt(s))
end
