## predict ##

function _median_predict_matrix(u::UMAP.UMAPResult, X::AbstractMatrix, n_median::Int)
    stack = cat(
        [hcat(UMAP.transform(u, _match_umap_dtype(u, X)).embedding...) for _ in 1:n_median]...,
        dims = 3
    )
    return dropdims(median(stack; dims = 3), dims = 3)
end

function _match_umap_dtype(u::UMAP.UMAPResult, X::AbstractMatrix)
    # UMAP.jl's `transform` requires `queries` to have the *exact* concrete type of
    # `result.data` (its own docstring: "the type of `result` must match exactly
    # `result.data`"). A compatible eltype is not enough. So `u.data` must always be a
    # plain `Matrix` (see the `Matrix(X)` fit-time fix in ConsensusUMAPs/fit.jl). This
    # makes the `convert` reachable from any AbstractMatrix query, including the SubArray
    # views the encoder's default zero-copy predict path passes in.
    X isa typeof(u.data) ? X : convert(typeof(u.data), X)
end

"""
    predict(c::ConsensusUMAP, X) -> Matrix
    predict(c::ConsensusUMAP, x) -> Vector

Embed `X` into the consensus space. With `n_median > 1`, runs `UMAP.transform`
`n_median` times and returns the coordinate-wise median across those runs to
suppress SGD negative-sampling noise. With `n_median == 1`, a single call.
"""
function predict(c::ConsensusUMAP, X::AbstractMatrix{<:Real})
    Xq = _match_umap_dtype(c.base, X)
    if c.n_median == 1
        return reduce(hcat, UMAP.transform(c.base, Xq).embedding)
    end
    return _median_predict_matrix(c.base, Xq, c.n_median)
end

predict(c::ConsensusUMAP, x::AbstractVector{<:Real}) = vec(predict(c, reshape(x, :, 1)))
