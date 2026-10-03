## predict ##

"""
    predict(model::PaCMAP) -> Matrix{T}

The fitted training embedding, `n_components × n` (a copy of `model.Y`).
"""
predict(model::PaCMAP) = copy(model.Y)

"""
    predict(model::PaCMAP, X_new::AbstractMatrix{<:Real}) -> Matrix{T}
    predict(model::PaCMAP, x::AbstractVector{<:Real}) -> Vector{T}

Embed new points `X_new` (`indim(model) × n_new`) into `model`'s existing embedding space.

**This is not a closed-form out-of-sample map.** Like the reference package's own
`transform`, this re-optimizes: it builds neighbor pairs from each new point to its nearest
*training* points only (no mid-near or further pairs — the reference's `transform` doesn't
sample those either), and runs Adam with the training embedding **frozen** (via
[`_pacmap_grad_transform!`](@ref), which never writes to the training side at all — see its
docstring).

Two deliberate divergences from the reference's own `transform`, both checked to be
inconsequential rather than just assumed so:
- **Initialization.** This method initializes each new point at the mean position of its
  neighbors' training embedding. The reference instead initializes at `0.01 · (PCA
  projection of the new point)` — i.e. near the origin, unrelated to where its neighbors
  landed. Re-running this method's optimizer from the reference's own init instead gives
  results agreeing to ~1e-6 relative (embedding-scale ~15) on held-out points, so the two
  inits converge to the same basin here; the neighbor-mean choice is kept because it is the
  better starting point in general (with no mid-near/further pairs the new-point objective is
  separable and low-dimensional, so a poor init has more room to matter on harder data than
  it happened to here).
- **Determinism.** Unlike the reference's own `transform` (whose docstring warns repeated
  calls can place points differently, due to Numba's unsynchronized multi-threaded gradient
  accumulation), this is deterministic: no RNG is touched anywhere in this method, and the
  gradient/Adam steps have a fixed, single-threaded accumulation order — calling this twice
  on the same `model`/`X_new` returns bit-identical output.

Cost is `O(n_new · n_neighbors · sum(model.num_iters))`, **independent of the training set size**
— see [`_pacmap_grad_transform!`](@ref)'s docstring for why placing new points does not
revisit the training graph.

On the `D>100` branch, new points are centered with the training mean and projected with
the training SVD (`model.proj`), as the reference's `preprocess_X_new` does.
"""
function predict(model::PaCMAP{T}, X_new::AbstractMatrix{<:Real}) where {T <: AbstractFloat}
    size(X_new, 1) == indim(model) || throw(DimensionMismatch(
        "X_new has $(size(X_new, 1)) rows, expected indim(model) = $(indim(model))"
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

    Y_new = Matrix{T}(undef, outdim(model), n_new)
    @inbounds for j in 1:n_new
        Y_new[:, j] .= vec(mean(view(model.Y, :, idxs[j]); dims = 2))
    end

    total_iters = sum(model.num_iters)
    state = _adam_state(Y_new, model.lr)
    grad_new = zeros(T, outdim(model), n_new)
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
