#==============================#
#= Predictor: ensemble of GPs =#
#==============================#

"""
    Predictor{T<:AbstractFloat, P, D, K, G<:GaussianProcess{T, P}}

Ensemble of GPs arranged as a `(D × K)` matrix: `D` output variables (rows),
`K` time-step lags (columns). Element type `G` is the concrete GP type.

# Type parameters
- `T`: floating-point precision shared by every GP
- `P`: input (phase) dimension of every GP
- `D`: number of output variables (rows of `models`)
- `K`: number of time-step lags (columns of `models`)
- `G`: concrete GP element type
"""
struct Predictor{T <: AbstractFloat, P, D, K, G <: GaussianProcess{T, P}}
    models::Matrix{G}        # (D × K)

    function Predictor{T, P, D, K, G}(models::Matrix{G}) where {T, P, D, K, G <: GaussianProcess{T, P}}
        size(models) == (D, K) || throw(
            DimensionMismatch(
                "models has size $(size(models)) but Predictor declared (D, K) = ($D, $K)"
            )
        )
        return new{T, P, D, K, G}(models)
    end
end

# Infer all parameters from a 2D matrix of GPs.
function Predictor(models::AbstractMatrix{G}) where {T, P, G <: GaussianProcess{T, P}}
    D, K = size(models)
    return Predictor{T, P, D, K, G}(Matrix(models))
end

# Vector of GPs → (D × 1) matrix (one GP per output var, single lag).
Predictor(models::AbstractVector{G}) where {T, P, G <: GaussianProcess{T, P}} =
    Predictor(reshape(Vector(models), :, 1))

# Vector of equally-shaped Predictors → (D × ΣK) by horizontal concatenation.
function Predictor(preds::AbstractVector{<:Predictor{T, P}}) where {T, P}
    isempty(preds) && throw(ArgumentError("Cannot build Predictor from empty list."))
    return Predictor(reduce(hcat, [p.models for p in preds]))
end


#====================#
#= Query interface  =#
#====================#

Base.eltype(::Predictor{T}) where {T} = T
Base.size(::Predictor{T, P, D, K}) where {T, P, D, K} = (D, K)
Base.size(p::Predictor, i::Int) = size(p)[i]
Base.length(p::Predictor) = length(p.models)
Base.getindex(p::Predictor, args...) = getindex(p.models, args...)

MultivariateStats.indim(::Predictor{T, P}) where {T, P} = P
MultivariateStats.outdim(::Predictor{T, P, D}) where {T, P, D} = D


#==============================#
#= Callable / FinitePredictor =#
#==============================#

"""
    FinitePredictor{T, P, D, K, G}

A [`Predictor`](@ref) pinned at K input points, one per lag column, stored as
a `P × K` matrix `xs`. Returned by `pred(x)` (single point broadcast across
lags) or `pred(X)` (one point per lag column).

Use `i` to select output-variable rows and `j` to select lag columns.
"""
struct FinitePredictor{T <: AbstractFloat, P, D, K, G <: GaussianProcess{T, P}}
    predictor::Predictor{T, P, D, K, G}
    xs::Matrix{T}   # P × K; column j is the input for GP column j

    function FinitePredictor(
            p::Predictor{T, P, D, K, G},
            xs::AbstractMatrix{<:Real},
        ) where {T, P, D, K, G}
        size(xs) == (P, K) || throw(
            DimensionMismatch(
                "xs has size $(size(xs)) but expected (P=$P) × (K=$K)"
            )
        )
        return new{T, P, D, K, G}(p, Matrix{T}(xs))
    end
end

Base.size(::FinitePredictor{T, P, D, K}) where {T, P, D, K} = (D, K)
Base.size(fp::FinitePredictor, d::Int) = size(fp)[d]

"""
    BatchFinitePredictor{T, P, D, G}

A `(D × 1)` [`Predictor`](@ref) evaluated at `N` input points. Returned by
`pred(X)` when `pred` has `K = 1`. Each of the `D` output-variable GPs is
queried at every column of `xs`.

Use the `i` keyword to select a subset of output rows; output is a
`StateSpaceSet` of N points of dim `length(i)`.
"""
struct BatchFinitePredictor{T <: AbstractFloat, P, D, G <: GaussianProcess{T, P}}
    predictor::Predictor{T, P, D, 1, G}
    xs::Matrix{T}   # P × N; column n is the n-th evaluation point

    function BatchFinitePredictor(
            p::Predictor{T, P, D, 1, G},
            xs::AbstractMatrix{<:Real},
        ) where {T, P, D, G}
        size(xs, 1) == P || throw(
            DimensionMismatch(
                "xs has $(size(xs, 1)) rows but Predictor expects P = $P"
            )
        )
        return new{T, P, D, G}(p, Matrix{T}(xs))
    end
end

Base.size(bfp::BatchFinitePredictor) = size(bfp.predictor)
Base.size(bfp::BatchFinitePredictor, d::Int) = size(bfp)[d]


#==============================#
#= Callable operators         =#
#==============================#

"""
    (p::Predictor)(x::AbstractVector{<:Real}) -> FinitePredictor

Pin at a single input point `x` (broadcast to all K lags).

    (p::Predictor{…, K})(X) -> FinitePredictor      (K > 1)

Pin at K input points, one per lag column.

    (p::Predictor{…, 1})(X) -> BatchFinitePredictor

Evaluate the single-lag GPs at all N input points in `X`.
"""
function (p::Predictor{T, P, D, K})(x::AbstractVector{<:Real}) where {T, P, D, K}
    return FinitePredictor(p, repeat(convert(Vector{T}, x), 1, K))
end

function (p::Predictor{T, P, D, K})(X::_Input) where {T, P, D, K}
    X_mat = _to_colmajor(X)
    size(X_mat, 1) == P || throw(
        DimensionMismatch(
            "X is $(size(X_mat, 1))-dimensional but Predictor expects P = $P"
        )
    )
    size(X_mat, 2) == K || throw(
        DimensionMismatch(
            "X has $(size(X_mat, 2)) samples but Predictor expects K = $K"
        )
    )
    return FinitePredictor(p, Matrix{T}(X_mat))
end

function (p::Predictor{T, P, D, 1})(X::_Input) where {T, P, D}
    X_mat = _to_colmajor(X)
    size(X_mat, 1) == P || throw(
        DimensionMismatch(
            "X is $(size(X_mat, 1))-dimensional but Predictor expects P = $P"
        )
    )
    return BatchFinitePredictor(p, X_mat)
end
