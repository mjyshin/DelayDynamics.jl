## Consensus over repeated fits ##

"""
    Consensus(method, n_embeddings=5; statistic=GeometricMedian(), threaded=false)

Fit `method` `n_embeddings` times and combine the members by generalised Procrustes
alignment ([`procrustes`](@ref)). The result is the consensus layout, with a per-point
`stability` (RMS displacement of the aligned members).

The members share one [`prepare`](@ref) result (preprocessing, k-NN graph, affinities), so
the graph is built once. Only [`embed`](@ref) runs per member.

# Keyword arguments
- `statistic::`[`AbstractConsensusStatistic`](@ref): [`GeometricMedian`](@ref) (robust to one
  outlier member) or [`ArithmeticMean`](@ref).
- `threaded`: run the members on threads. The result does not depend on this setting or on
  the thread count.

# Random numbers
With `n_embeddings == 1`, `rng` goes straight to `embed`, so the result equals
`fit(method, X; rng)`. With more members, the seeds are drawn first, in order:
member `i` uses `Random.Xoshiro(seeds[i])` with `seeds = rand(rng, UInt64, n_embeddings)`.

```julia
model = fit(Consensus(PaCMAP(), 5), X; rng = Xoshiro(1))
model.stability    # per-point spread of the members
```
"""
struct Consensus{M <: AbstractMethod, S <: AbstractConsensusStatistic} <: AbstractMethod
    method::M
    n_embeddings::Int
    statistic::S
    threaded::Bool
    function Consensus(method::M, n_embeddings::Integer = 5;
            statistic::S = GeometricMedian(), threaded::Bool = false
    ) where {M <: AbstractMethod, S <: AbstractConsensusStatistic}
        method isa Consensus &&
            throw(ArgumentError("Consensus of a Consensus is not supported"))
        n_embeddings ≥ 1 ||
            throw(ArgumentError("n_embeddings must be ≥ 1, got $n_embeddings"))
        return new{M, S}(method, Int(n_embeddings), statistic, threaded)
    end
end

function Base.show(io::IO, c::Consensus)
    print(io, "Consensus(", c.method, ", ", c.n_embeddings, ")")
end

prepare(c::Consensus, X::AbstractMatrix{<:Real}) = prepare(c.method, X)

function fit(c::Consensus, X::AbstractMatrix{<:Real};
        rng::AbstractRNG = Random.default_rng(), kwargs...)
    for k in (:n_embeddings, :statistic, :threaded)
        haskey(kwargs, k) && throw(ArgumentError(
            "`$k` is a field of Consensus; set it in `Consensus(method, n_embeddings; " *
            "statistic, threaded)`, not as a keyword of `fit`"
        ))
    end
    prepared = prepare(c, X)
    if c.n_embeddings == 1
        Y, diagnostics = embed(c.method, prepared, rng; kwargs...)
        return ManifoldApproximation(
            c, prepared, Y, zeros(eltype(Y), size(Y, 2)), [diagnostics]
        )
    end
    seeds = rand(rng, UInt64, c.n_embeddings)
    member(seed) = embed(c.method, prepared, Random.Xoshiro(seed); kwargs...)
    # `map` gives a concretely typed vector even though `fetch` infers as `Any`.
    results = if c.threaded
        map(fetch, [Threads.@spawn member(s) for s in seeds])
    else
        map(member, seeds)
    end
    Y, stability = procrustes(first.(results); statistic = c.statistic)
    return ManifoldApproximation(c, prepared, Y, stability, last.(results))
end

_neighbor_tree(c::Consensus, prepared) = _neighbor_tree(c.method, prepared)
_neighbor_query(c::Consensus, prepared, X_new) = _neighbor_query(c.method, prepared, X_new)

# New points are embedded once, against the consensus layout.
function _predict(c::Consensus, prepared, Y, X_new, rng)
    return _predict(c.method, prepared, Y, X_new, rng)
end
