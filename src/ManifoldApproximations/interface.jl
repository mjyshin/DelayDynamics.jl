## Methods ##

"""
    AbstractMethod

Supertype of a method description, such as [`PaCMAP`](@ref) or [`Consensus`](@ref). A method
holds only hyperparameters, never data. Fit it with `fit(method, X; rng)`.

A method `M` implements two stages:

- [`prepare`](@ref)`(m::M, X)`: the deterministic part (preprocessing, k-NN graph,
  affinities). It reads no random numbers, so one result serves all members of a
  [`Consensus`](@ref).
- [`embed`](@ref)`(m::M, prepared, rng; kwargs...) -> (Y, diagnostics)`: the random part
  (initialisation and optimisation).

`M` also implements `_indim(prepared)` (the input dimension `D`, for `size`) and, for
`predict` on new points, `_predict(m, prepared, Y, X_new, rng)`. For
`predict(model, X_new, NadarayaWatson())`, it implements `_neighbor_tree(m, prepared)` (the
k-NN tree over the training points) and `_neighbor_query(m, prepared, X_new)` (`X_new`
mapped into the space of that tree).
"""
abstract type AbstractMethod end

"""
    prepare(method::AbstractMethod, X::AbstractMatrix) -> prepared

Run the deterministic stages of `method` on `X` (`D × n`, one point per column). The result
is a method-specific typed struct. It reads no random numbers.
"""
function prepare end

"""
    embed(method::AbstractMethod, prepared, rng::AbstractRNG; kwargs...) -> (Y, diagnostics)

Run the random stages of `method` on the result of [`prepare`](@ref). Return the
`n_components × n` embedding and a `NamedTuple` of method-specific diagnostics.
"""
function embed end

## The fitted model ##

"""
    ManifoldApproximation{T, M, P, G}

A fitted embedding, returned by `fit(method, X; rng)` for every [`AbstractMethod`](@ref).

# Fields
- `method::M`: the method that was fitted.
- `prepared::P`: the result of [`prepare`](@ref) (preprocessing values, k-NN tree and graph).
  `predict` on new points uses it.
- `Y::Matrix{T}`: the embedding, `n_components × n`. For a [`Consensus`](@ref), the
  consensus of the aligned member embeddings.
- `stability::Vector{T}`: per-point RMS displacement of the aligned members from the
  consensus. All zeros for a single fit.
- `diagnostics::Vector{G}`: one `NamedTuple` per member, from [`embed`](@ref) (for
  [`PaCMAP`](@ref): `pairs`, `loss`, `snapshot_iters`, `snapshots`).
"""
struct ManifoldApproximation{T <: AbstractFloat, M <: AbstractMethod, P, G}
    method::M
    prepared::P
    Y::Matrix{T}
    stability::Vector{T}
    diagnostics::Vector{G}
    function ManifoldApproximation(
            method::M, prepared::P, Y::Matrix{T}, stability::Vector{T},
            diagnostics::Vector{G}
    ) where {T <: AbstractFloat, M <: AbstractMethod, P, G}
        length(stability) == size(Y, 2) || throw(DimensionMismatch(
            "stability has length $(length(stability)) but Y has $(size(Y, 2)) columns"
        ))
        isempty(diagnostics) && throw(ArgumentError("diagnostics must not be empty"))
        return new{T, M, P, G}(method, prepared, Y, stability, diagnostics)
    end
end

Base.eltype(::ManifoldApproximation{T}) where {T} = T
Base.size(model::ManifoldApproximation) = (_indim(model.prepared), size(model.Y, 1))
Base.size(model::ManifoldApproximation, i::Int) = size(model)[i]

function Base.show(io::IO, model::ManifoldApproximation{T}) where {T}
    D, d = size(model)
    print(io, "ManifoldApproximation{$T} $D → $d (n=$(size(model.Y, 2)), ", model.method, ")")
end

## fit ##

"""
    fit(method::AbstractMethod, X::AbstractMatrix; rng=Random.default_rng(),
        n_embeddings=1, statistic=GeometricMedian(), threaded=false, kwargs...)
        -> ManifoldApproximation

Fit `method` to `X` (`D × n`, one point per column): [`prepare`](@ref), then
[`embed`](@ref) with `rng`. Other keywords go to `embed`.

With `n_embeddings > 1`, fit a [`Consensus`](@ref) of `n_embeddings` members instead, with
`statistic` and `threaded` as in `Consensus`. With `n_embeddings == 1`, `statistic` and
`threaded` have no effect. These three calls are the same:

```julia
fit(PaCMAP, X; n_neighbors = 10, n_embeddings = 5, rng)
fit(PaCMAP(; n_neighbors = 10), X; n_embeddings = 5, rng)
fit(Consensus(PaCMAP(; n_neighbors = 10), 5), X; rng)
```

Then `predict(model)` gives the training embedding and `predict(model, X_new)` embeds new
points.
"""
function fit(method::AbstractMethod, X::AbstractMatrix{<:Real};
        rng::AbstractRNG = Random.default_rng(), n_embeddings::Integer = 1,
        statistic = GeometricMedian(), threaded::Bool = false, kwargs...)
    n_embeddings == 1 && return _fit_single(method, prepare(method, X), rng; kwargs...)
    return fit(Consensus(method, n_embeddings; statistic, threaded), X; rng, kwargs...)
end

"""
    fit(::Type{M}, X; rng=Random.default_rng(), n_embeddings=1, statistic=GeometricMedian(),
        threaded=false, kwargs...) where {M <: AbstractMethod}

Convenience form of `fit(M(; kwargs...), X; rng, n_embeddings, statistic, threaded)`.
"""
function fit(::Type{M}, X::AbstractMatrix{<:Real};
        rng::AbstractRNG = Random.default_rng(), n_embeddings::Integer = 1,
        statistic = GeometricMedian(), threaded::Bool = false,
        kwargs...) where {M <: AbstractMethod}
    return fit(M(; kwargs...), X; rng, n_embeddings, statistic, threaded)
end

function _fit_single(method::AbstractMethod, prepared, rng::AbstractRNG; kwargs...)
    Y, diagnostics = embed(method, prepared, rng; kwargs...)
    return ManifoldApproximation(
        method, prepared, Y, zeros(eltype(Y), size(Y, 2)), [diagnostics]
    )
end

## predict ##

"""
    predict(model::ManifoldApproximation) -> Matrix{T}
    predict(model::ManifoldApproximation, X_new::AbstractMatrix; rng=Random.default_rng())
    predict(model::ManifoldApproximation, x::AbstractVector; rng=Random.default_rng())

Without data, return a copy of the training embedding. With data (`D × n_new`), embed the new
points against the frozen training embedding, as the method's reference `transform` does.
Methods with a deterministic `predict` (such as [`PaCMAP`](@ref)) do not read `rng`. For a
fast, deterministic approximation, see [`NadarayaWatson`](@ref).
"""
predict(model::ManifoldApproximation) = copy(model.Y)

function predict(model::ManifoldApproximation, X_new::AbstractMatrix{<:Real};
        rng::AbstractRNG = Random.default_rng())
    _check_new_points(model, X_new)
    return _predict(model.method, model.prepared, model.Y, X_new, rng)
end

function predict(model::ManifoldApproximation, x::AbstractVector{<:Real};
        rng::AbstractRNG = Random.default_rng())
    return vec(predict(model, reshape(x, :, 1); rng))
end

## Shared input checks ##

function _check_new_points(model::ManifoldApproximation, X_new::AbstractMatrix{<:Real})
    size(X_new, 1) == size(model, 1) || throw(DimensionMismatch(
        "X_new has $(size(X_new, 1)) rows, expected size(model, 1) = $(size(model, 1))"
    ))
    all(isfinite, X_new) || throw(ArgumentError("X_new has non-finite entries"))
    return nothing
end

# `T = float(eltype(X))`; a `Matrix{T}` passes through without a copy.
function _as_float_matrix(X::AbstractMatrix{<:Real})
    T = float(eltype(X))
    Xm = X isa Matrix{T} ? X : Matrix{T}(X)
    all(isfinite, Xm) || throw(ArgumentError(
        "X has non-finite entries; remove or impute missing data before fitting"
    ))
    return Xm
end
