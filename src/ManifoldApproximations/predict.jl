## predict ##

"""
    predict(model::PaCMAP) -> Matrix{T}

The fitted training embedding, `n_components × n` (a copy of `model.Y`).
"""
predict(model::PaCMAP) = copy(model.Y)

"""
    predict(model::PaCMAP, X_new::AbstractMatrix{<:Real}) -> Matrix{T}
    predict(model::PaCMAP, x::AbstractVector{<:Real}) -> Vector{T}

Embed new points `X_new` (`size(model, 1) × n_new`) by optimization, as the reference's
`transform` does: neighbor pairs to the nearest training points only, with the training
embedding frozen. Cost does not depend on the training set size.

Differences from the reference: each new point starts at the mean of its neighbors'
embeddings, not at `0.01 ×` its PCA projection, and the result is deterministic.
"""
function predict(model::PaCMAP{T}, X_new::AbstractMatrix{<:Real}) where {T <: AbstractFloat}
    size(X_new, 1) == size(model, 1) || throw(DimensionMismatch(
        "X_new has $(size(X_new, 1)) rows, expected size(model, 1) = $(size(model, 1))"
    ))

    Xn = T.(X_new)
    # Replay `_preprocess` with the STORED training artifacts, in the same step order.
    Xn = if isnothing(model.proj)
        (Xn .- model.xmin) ./ model.xmax .- model.center
    else
        model.proj * (Xn .- model.center)
    end

    n_new = size(Xn, 2)
    k = model.n_neighbors

    idxs, _ = knn(model.tree, Xn, k)    # each idxs[j]::Vector{Int}, k training-point indices

    neighbors_new = Matrix{Int32}(undef, k, n_new)
    @inbounds for j in 1:n_new, r in 1:k

        neighbors_new[r, j] = Int32(idxs[j][r])
    end

    Y_new = Matrix{T}(undef, size(model, 2), n_new)
    @inbounds for j in 1:n_new
        Y_new[:, j] .= vec(mean(view(model.Y, :, idxs[j]); dims = 2))
    end

    total_iters = sum(model.num_iters)
    state = _adam_state(Y_new, model.lr)
    grad_new = zeros(T, size(model, 2), n_new)
    loss = zeros(Float64, 1)

    for itr in 0:(total_iters - 1)
        w_NB, _, _ = T.(_phase_weights(itr, model.num_iters))    # w_MN/w_FP unused: no such pairs
        _pacmap_grad_transform!(grad_new, loss, Y_new, model.Y, neighbors_new, w_NB)
        state = _adam_step!(Y_new, grad_new, state, itr + 1)
    end

    return Y_new
end

function predict(model::PaCMAP{T}, x::AbstractVector{<:Real}) where {T <: AbstractFloat}
    return vec(predict(model, reshape(x, :, 1)))
end
