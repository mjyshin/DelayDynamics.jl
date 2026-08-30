## predict ##

function _median_predict_matrix(u::UMAP.UMAPResult, X::AbstractMatrix, n_transforms::Int)
    # `.embedding` is already the `n_components × n` Matrix `transform` returns (UMAP.jl
    # ≥0.3 — no `hcat`/splat needed to assemble it from a Vector-of-Vectors anymore).
    stack = cat(
        [UMAP.transform(u, _match_umap_dtype(u, X)).embedding for _ in 1:n_transforms]...,
        dims = 3
    )
    return dropdims(median(stack; dims = 3), dims = 3)
end

function _match_umap_dtype(u::UMAP.UMAPResult, X::AbstractMatrix)
    # UMAP.jl's `transform` requires `queries` to have the *exact* concrete type of
    # `result.data` (its own docstring: "the type of `result` must match exactly
    # `result.data`"). A compatible eltype is not enough. So `u.data` must always be a
    # plain `Matrix` (see the `Matrix(X)` fit-time fix in ConsensusMAPs/fit.jl). This
    # makes the `convert` reachable from any AbstractMatrix query, including the SubArray
    # views the encoder's default zero-copy predict path passes in.
    X isa typeof(u.data) ? X : convert(typeof(u.data), X)
end

"""
    predict(c::ConsensusUMAP, X) -> Matrix
    predict(c::ConsensusUMAP, x) -> Vector

Embed `X` into the consensus space. With `n_transforms > 1`, runs `UMAP.transform`
`n_transforms` times and returns the coordinate-wise median across those runs to
suppress SGD negative-sampling noise. With `n_transforms == 1`, a single call.
"""
function predict(c::ConsensusUMAP, X::AbstractMatrix{<:Real})
    Xq = _match_umap_dtype(c.base, X)
    if c.n_transforms == 1
        return UMAP.transform(c.base, Xq).embedding
    end
    return _median_predict_matrix(c.base, Xq, c.n_transforms)
end

predict(c::ConsensusUMAP, x::AbstractVector{<:Real}) = vec(predict(c, reshape(x, :, 1)))

"""
    predict(c::ConsensusPaCMAP, X) -> Matrix
    predict(c::ConsensusPaCMAP, x) -> Vector

Embed `X` into the consensus space, via `PaCMAPs.predict` on the consensus-swapped `base`
model. Deterministic (bit-identical across repeated calls on the same input) — see
[`ConsensusPaCMAP`](@ref)'s docstring for why there is no `n_transforms`-style call-averaging
here, unlike [`ConsensusUMAP`](@ref).
"""
predict(c::ConsensusPaCMAP, X::AbstractMatrix{<:Real}) = predict(c.base, X)
predict(c::ConsensusPaCMAP, x::AbstractVector{<:Real}) = predict(c.base, x)
