## fit ##

"""
    fit(m::AbstractPaCMAP, X; rng=Random.default_rng(), pairs=nothing, snapshots=nothing)
        -> ManifoldApproximation

Fit a [`PaCMAP`](@ref) or [`LocalMAP`](@ref) `m` to `X` (`D × n`). See [`PaCMAP`](@ref) for
`pairs` and `snapshots`. For a consensus of repeated fits, fit a [`Consensus`](@ref).
"""
function fit(m::AbstractPaCMAP, X::AbstractMatrix{<:Real};
        rng::AbstractRNG = Random.default_rng(),
        pairs::Union{Nothing, PaCMAPPairs} = nothing,
        snapshots::Union{Nothing, AbstractVector{Int}} = nothing)
    return _fit_single(m, prepare(m, X; pairs), rng; snapshots)
end
