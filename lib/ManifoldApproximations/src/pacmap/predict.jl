## predict ##

# Replay `_preprocess` with the STORED training artifacts, in the same step order: new points
# land in the space of `g.tree`.
function _replay_preprocess(g::PaCMAPGraph{T}, X_new::AbstractMatrix{<:Real}) where {T}
    Xn = T.(X_new)
    return isnothing(g.proj) ? (Xn .- g.xmin) ./ g.xmax .- g.center :
           g.proj * (Xn .- g.center)
end

_neighbor_tree(::AbstractPaCMAP, g::PaCMAPGraph) = g.tree
_neighbor_query(::AbstractPaCMAP, g::PaCMAPGraph, X_new) = _replay_preprocess(g, X_new)

# Embed new points by optimization, as the reference's `transform` does: neighbor pairs to
# the nearest training points only, with the training embedding frozen. Cost does not depend
# on the training set size. Differences from the reference: each new point starts at the
# mean of its neighbors' embeddings, not at `0.01 ×` its PCA projection, and the result is
# deterministic (`rng` is not read).
function _predict(
        m::AbstractPaCMAP, g::PaCMAPGraph{T}, Y::Matrix{T}, X_new::AbstractMatrix{<:Real},
        ::AbstractRNG) where {T <: AbstractFloat}
    Xn = _replay_preprocess(g, X_new)

    n_new = size(Xn, 2)
    k = g.n_neighbors
    d = size(Y, 1)

    idxs, _ = knn(g.tree, Xn, k)    # each idxs[j]::Vector{Int}, k training-point indices

    neighbors_new = Matrix{Int32}(undef, k, n_new)
    @inbounds for j in 1:n_new, r in 1:k

        neighbors_new[r, j] = Int32(idxs[j][r])
    end

    Y_new = Matrix{T}(undef, d, n_new)
    @inbounds for j in 1:n_new
        Y_new[:, j] .= vec(mean(view(Y, :, idxs[j]); dims = 2))
    end

    total_iters = sum(m.num_iters)
    state = _adam_state(Y_new, T(m.lr))
    grad_new = zeros(T, d, n_new)
    loss = zeros(Float64, 1)

    for itr in 0:(total_iters - 1)
        w_NB, _, _ = T.(_phase_weights(itr, m.num_iters))    # no MN/FP pairs here
        _pacmap_grad_transform!(grad_new, loss, Y_new, Y, neighbors_new, w_NB)
        state = _adam_step!(Y_new, grad_new, state, itr + 1)
    end

    return Y_new
end
