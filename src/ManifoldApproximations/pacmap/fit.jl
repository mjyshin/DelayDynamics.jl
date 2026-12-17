## fit ##

"""
    fit(m::PaCMAP, X; rng=Random.default_rng(), pairs=nothing, snapshots=nothing,
        n_embeddings=1, statistic=GeometricMedian(), threaded=false)
        -> ManifoldApproximation

Fit `m` to `X` (`D × n`). See [`PaCMAP`](@ref) for `pairs` and `snapshots`, and the generic
`fit` for the consensus keywords. `pairs` fixes every random pair, so it needs
`n_embeddings == 1`.
"""
function fit(m::PaCMAP, X::AbstractMatrix{<:Real};
        rng::AbstractRNG = Random.default_rng(),
        pairs::Union{Nothing, PaCMAPPairs} = nothing,
        snapshots::Union{Nothing, AbstractVector{Int}} = nothing,
        n_embeddings::Integer = 1, statistic = GeometricMedian(), threaded::Bool = false)
    if n_embeddings != 1
        isnothing(pairs) || throw(ArgumentError(
            "pairs fixes every random pair, so all $n_embeddings members would be equal; " *
            "use n_embeddings = 1 with pairs"
        ))
        return fit(Consensus(m, n_embeddings; statistic, threaded), X; rng, snapshots)
    end
    return _fit_single(m, prepare(m, X; pairs), rng; snapshots)
end

# The convenience form also takes `pairs` and `snapshots`, which are not method fields.
function fit(::Type{PaCMAP}, X::AbstractMatrix{<:Real};
        rng::AbstractRNG = Random.default_rng(),
        pairs::Union{Nothing, PaCMAPPairs} = nothing,
        snapshots::Union{Nothing, AbstractVector{Int}} = nothing,
        n_embeddings::Integer = 1, statistic = GeometricMedian(), threaded::Bool = false,
        kwargs...)
    return fit(PaCMAP(; kwargs...), X; rng, pairs, snapshots, n_embeddings, statistic,
        threaded)
end
