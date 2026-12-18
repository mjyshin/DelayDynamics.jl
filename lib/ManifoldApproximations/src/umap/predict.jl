## predict: the reference's `transform` ##

# The tree is over the raw training data.
_neighbor_tree(::UMAP, g::UMAPGraph) = g.tree
_neighbor_query(::UMAP, g::UMAPGraph{T}, X_new) where {T} = Matrix{T}(X_new)

# New points: their k nearest training points, weights with `local_connectivity - 1` and no
# self edge, a start at the weighted mean of the neighbors' embeddings, then SGD against the
# frozen training embedding with step size `learning_rate / 4`.
function _predict(m::UMAP, g::UMAPGraph{T}, Y::Matrix{T}, X_new::AbstractMatrix{<:Real},
        rng::AbstractRNG) where {T <: AbstractFloat}
    Xn = Matrix{T}(X_new)
    k = g.n_neighbors
    m_new = size(Xn, 2)
    idx, dist = _knn_query(g.tree, g.X, Xn, k)
    σ, ρ = _smooth_knn_dist(dist, k, max(0.0, m.local_connectivity - 1))
    W = _membership(idx, dist, σ, ρ; bipartite = true)
    Y_new = _weighted_start(Y, idx, W)

    n_epochs = isnothing(m.n_epochs) ? (m_new ≤ 10_000 ? 100 : 30) : m.n_epochs ÷ 3
    n_epochs == 0 && return Y_new
    threshold = Float64(maximum(W)) / n_epochs
    head, tail, weight = Int32[], Int32[], T[]
    for i in 1:m_new, r in 1:k

        w = W[r, i]
        (iszero(w) || w < threshold) && continue
        push!(head, i)
        push!(tail, idx[r, i])
        push!(weight, w)
    end
    isempty(weight) && return Y_new
    eps = _epochs_per_sample(weight, n_epochs)
    _optimize_layout!(Y_new, copy(Y), head, tail, size(Y, 2), eps, g.a, g.b, rng,
        m.repulsion_strength, m.learning_rate / 4, m.negative_sample_rate, n_epochs, false)
    return Y_new
end

"""
    _weighted_start(Y, idx, W) -> Matrix

Start each new point at the weighted mean of its neighbors' embeddings (weights `W[:, i]`
over `Y[:, idx[:, i]]`), or at the first neighbor with weight `1`, as the reference's
`init_graph_transform`. As there, the neighbors are visited in increasing training index (the
order of a canonical sparse row) and the sums are in `T`: the start sets the bits that seed the
parity tests' negative sampling. A point whose weights are all zero starts at its nearest
neighbor (the reference gives NaN).
"""
function _weighted_start(Y::Matrix{T}, idx::Matrix{Int32}, W::Matrix{T}) where {T}
    d = size(Y, 1)
    k, m_new = size(W)
    Y_new = zeros(T, d, m_new)
    order = Vector{Int}(undef, k)
    @inbounds for i in 1:m_new
        sortperm!(order, view(idx, :, i))
        row_sum = zero(T)
        for r in order
            row_sum += W[r, i]
        end
        if iszero(row_sum)
            Y_new[:, i] .= view(Y, :, idx[1, i])
            continue
        end
        for r in order
            w = W[r, i]
            iszero(w) && continue
            if w == 1
                Y_new[:, i] .= view(Y, :, idx[r, i])
                break
            end
            c = w / row_sum
            for t in 1:d
                Y_new[t, i] += c * Y[t, idx[r, i]]
            end
        end
    end
    return Y_new
end
