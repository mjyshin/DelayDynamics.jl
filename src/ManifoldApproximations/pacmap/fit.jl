## fit ##

"""
    fit(m::AbstractPaCMAP, X; rng=Random.default_rng(), pairs=nothing, snapshots=nothing,
        n_embeddings=1, statistic=GeometricMedian(), threaded=false)
        -> ManifoldApproximation

Fit a [`PaCMAP`](@ref) or [`LocalMAP`](@ref) `m` to `X` (`D × n`). See [`PaCMAP`](@ref) for
`pairs` and `snapshots`, and the generic
`fit` for the consensus keywords. `pairs` fixes every random pair, so it needs
`n_embeddings == 1`.
"""
function fit(m::AbstractPaCMAP, X::AbstractMatrix{<:Real};
        rng::AbstractRNG = Random.default_rng(),
        pairs::Union{Nothing, PaCMAPPairs} = nothing,
        snapshots::Union{Nothing, AbstractVector{Int}} = nothing,
        n_embeddings::Integer = 1, statistic = GeometricMedian(), threaded::Bool = false)
    if n_embeddings != 1
        isnothing(pairs) || throw(ArgumentError(
            "pairs fixes the members' pair graph, so they would differ only in their start " *
            "(and, for LocalMAP, in its resampling); use n_embeddings = 1 with pairs"
        ))
        return fit(Consensus(m, n_embeddings; statistic, threaded), X; rng, snapshots)
    end
    return _fit_single(m, prepare(m, X; pairs), rng; snapshots)
end

# The convenience form also takes `pairs` and `snapshots`, which are not method fields.
function fit(::Type{M}, X::AbstractMatrix{<:Real};
        rng::AbstractRNG = Random.default_rng(),
        pairs::Union{Nothing, PaCMAPPairs} = nothing,
        snapshots::Union{Nothing, AbstractVector{Int}} = nothing,
        n_embeddings::Integer = 1, statistic = GeometricMedian(), threaded::Bool = false,
        kwargs...) where {M <: AbstractPaCMAP}
    return fit(M(; kwargs...), X; rng, pairs, snapshots, n_embeddings, statistic,
        threaded)
end
