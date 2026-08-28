## predict ##

"""
    predict(m::PaCMAP) -> Matrix{T}

The fitted training embedding, `n_components × n` (a copy of `m.Y`).
"""
predict(m::PaCMAP) = copy(m.Y)

"""
    predict(m::PaCMAP, X_new::AbstractMatrix{<:Real}) -> Matrix{T}
    predict(m::PaCMAP, x::AbstractVector{<:Real}) -> Vector{T}

Embed new points `X_new` (`indim(m) × n_new`) into `m`'s existing embedding space.

**This is not a true out-of-sample map.** Like the reference package's own `transform`, this
re-optimizes: it builds neighbor pairs from each new point to its nearest *training* points
only (no mid-near or further pairs — gotcha #13), initializes each new point at the mean
position of those neighbors' training embedding, and runs Adam with the training embedding
**frozen** (its gradient zeroed every step). Calling this twice on the same new points can
place them slightly differently each time, since it is a fresh optimization, not a fixed
function — the reference package's own docstring carries the same caveat.

Currently supported only when `m` was fit with the `D≤100` preprocessing branch (i.e.
`apply_pca=false`, or `apply_pca=true` with `indim(m)≤100` — the common case). When the
`D>100` branch fired during `fit`, this throws `ArgumentError`: doing so faithfully needs the
training SVD's left singular vectors, which are not currently retained (a scoped limitation,
not a fundamental one — see `_preprocess`'s `basis` field if extending this later).
"""
function predict(m::PaCMAP{T}, X_new::AbstractMatrix{<:Real}) where {T <: AbstractFloat}
    m.basis !== nothing || throw(ArgumentError(
        "predict(m, X_new) is not yet supported when `m` was fit with the D>100 " *
        "preprocessing branch (apply_pca=true and indim(m)>100) — see this method's " *
        "docstring."
    ))
    size(X_new, 1) == indim(m) || throw(DimensionMismatch(
        "X_new has $(size(X_new, 1)) rows, expected indim(m) = $(indim(m))"
    ))

    Xn = T.(X_new)
    # Branch B preprocessing, replayed with the STORED training xmin/xmax/center — matching
    # `_preprocess`'s three-step order exactly (global min, global max of the shifted data,
    # then per-column center).
    Xn = (Xn .- m.xmin) ./ m.xmax
    Xn = Xn .- m.center

    n_train = size(m.X, 2)
    n_new = size(Xn, 2)
    k = m.n_neighbors

    idxs, _ = knn(m.tree, Xn, k)    # each idxs[j]::Vector{Int}, k training-point indices

    # Self-loop trick: reuse `_pacmap_grad!`/`_adam_step!` unmodified by giving every
    # TRAINING column k self-loops (Δ=0 always, so they contribute exactly zero gradient and
    # a constant, ignored loss term) and giving every NEW column its real training-neighbor
    # pairs. Combined with zeroing the training columns' gradient before each Adam step
    # (below), this reproduces the reference's own "freeze the training embedding" behavior
    # without a second gradient-kernel implementation.
    n = n_train + n_new
    neighbors = Matrix{Int32}(undef, k, n)
    @inbounds for i in 1:n_train
        neighbors[:, i] .= Int32(i)
    end
    @inbounds for j in 1:n_new
        for r in 1:k
            neighbors[r, n_train + j] = Int32(idxs[j][r])
        end
    end
    pairs = PaCMAPPairs(neighbors, Matrix{Int32}(undef, 0, n), Matrix{Int32}(undef, 0, n), n)

    Y_new_init = Matrix{T}(undef, outdim(m), n_new)
    @inbounds for j in 1:n_new
        Y_new_init[:, j] .= vec(mean(view(m.Y, :, idxs[j]); dims = 2))
    end
    Y = hcat(m.Y, Y_new_init)

    total_iters = sum(m.num_iters)
    state = _adam_state(Y, m.lr)
    grad = zeros(T, outdim(m), n)
    loss = zeros(Float64, 3)

    for itr in 0:(total_iters - 1)
        w_NB, _, _ = T.(_phase_weights(itr, m.num_iters))    # w_MN/w_FP unused: no such pairs
        _pacmap_grad!(grad, loss, Y, pairs, w_NB, zero(T), zero(T))
        grad[:, 1:n_train] .= zero(T)    # freeze the training embedding
        state = _adam_step!(Y, grad, state)
    end

    return Y[:, (n_train + 1):end]
end

function predict(m::PaCMAP{T}, x::AbstractVector{<:Real}) where {T <: AbstractFloat}
    return vec(predict(m, reshape(x, :, 1)))
end
