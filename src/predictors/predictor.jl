#============================#
#= Predictor: ensemble of GPs =#
#============================#

"""
    Predictor{T<:AbstractFloat, P, D, K, G<:GaussianProcess{T, P}}

Ensemble of GPs arranged as a `(D × K)` matrix: `D` is the number of *output*
variables (one GP per variable), `K` is the number of past/present time-step
lags considered (one GP per lag). Element type `G` is the concrete GP type
(typically [`HomoscedasticGP`](@ref) or [`ImprovedMLHGP`](@ref)).

Used as the inner storage of [`Decoder`](@ref) and the propagator types. The
single 2D layout replaces the older `Predictor{N, P, D, T}` scheme where `N ∈
{0, 1, 2}` encoded scalar/vector/matrix storage — all three cases collapse to
this `(D, K)` matrix (with `D=K=1` for the scalar case, `K=1` for the vector
case).

# Type parameters
- `T`: floating-point precision shared by every GP
- `P`: input (phase) dimension of every GP
- `D`: number of output variables (rows of `models`)
- `K`: number of time-step lags (columns of `models`)
- `G`: concrete GP element type
"""
struct Predictor{T<:AbstractFloat, P, D, K, G<:GaussianProcess{T, P}}
    models::Matrix{G}        # (D × K)

    function Predictor{T, P, D, K, G}(models::Matrix{G}) where {T, P, D, K, G<:GaussianProcess{T, P}}
        size(models) == (D, K) || throw(DimensionMismatch(
            "models has size $(size(models)) but Predictor declared (D, K) = ($D, $K)"
        ))
        new{T, P, D, K, G}(models)
    end
end

# Outer constructor: infer all parameters from a 2D matrix of GPs.
function Predictor(models::AbstractMatrix{G}) where {T, P, G<:GaussianProcess{T, P}}
    D, K = size(models)
    return Predictor{T, P, D, K, G}(Matrix(models))
end

# Convenience: a vector of GPs becomes a (D × 1) matrix (one GP per output var,
# single lag). Used by `Decoder`.
Predictor(models::AbstractVector{G}) where {T, P, G<:GaussianProcess{T, P}} =
    Predictor(reshape(Vector(models), :, 1))

# Convenience: a single GP becomes a (1 × 1) matrix.
Predictor(model::G) where {T, P, G<:GaussianProcess{T, P}} =
    Predictor(reshape([model], 1, 1))

# Combine a vector of equally-shaped Predictors (one per time lag) into a single
# `(D × ΣK)` Predictor by horizontal concatenation.
function Predictor(preds::AbstractVector{<:Predictor{T, P}}) where {T, P}
    isempty(preds) && throw(ArgumentError("Cannot build Predictor from empty list."))
    return Predictor(reduce(hcat, [p.models for p ∈ preds]))
end


#====================#
#= Query interface  =#
#====================#

Base.eltype(::Predictor{T}) where {T} = T
Base.size(::Predictor{T, P, D, K}) where {T, P, D, K} = (D, K)
Base.size(p::Predictor, i::Int) = size(p)[i]
Base.length(p::Predictor) = length(p.models)
Base.getindex(p::Predictor, args...) = getindex(p.models, args...)

"""
    indim(p::Predictor) -> Int

Phase-space (input) dimension common to every GP in the ensemble.
"""
MultivariateStats.indim(::Predictor{T, P}) where {T, P} = P

"""
    outdim(p::Predictor) -> Int

Number of output variables (rows of the GP matrix).
"""
MultivariateStats.outdim(::Predictor{T, P, D}) where {T, P, D} = D


#====================#
#= Batch statistics  =#
#====================#
#
# All batch queries return `(D × K)` matrices when `X` is a (P × K) matrix of
# query points, or `(D,)` vectors when `x` is a single query point. These build
# directly on the `GaussianProcess` surface defined in HeteroscedasticGPs/statistics.jl.

"""
    mean(p::Predictor, X::AbstractMatrix, vars=1:outdim(p)) -> Matrix

Posterior mean. With `X` of size `P × K`, the `(i, j)` entry is the mean of
`p.models[vars[i], j]` evaluated at `X[:, j]`. The default `vars = 1:D` selects
every output variable.
"""
function Statistics.mean(
    p::Predictor{T, P, D, K},
    X::AbstractMatrix{<:Real},
    vars::Union{Int, AbstractVector{Int}} = 1:D,
) where {T, P, D, K}
    is = vars isa Int ? (vars:vars) : vars
    @assert size(X, 1) == P
    out = Matrix{T}(undef, length(is), size(X, 2))
    @inbounds for j ∈ axes(X, 2), (ii, i) ∈ enumerate(is)
        out[ii, j] = mean(p.models[i, min(j, K)], view(X, :, j))
    end
    return out
end
Statistics.mean(p::Predictor, x::AbstractVector{<:Real}, vars::Union{Int, AbstractVector{Int}} = 1:size(p, 1)) =
    mean(p, reshape(x, :, 1), vars)[:, 1]

"""
    var(p::Predictor, X::AbstractMatrix, vars=1:outdim(p)) -> Matrix

Posterior predictive variance, same shape rules as `mean`.
"""
function Statistics.var(
    p::Predictor{T, P, D, K},
    X::AbstractMatrix{<:Real},
    vars::Union{Int, AbstractVector{Int}} = 1:D,
) where {T, P, D, K}
    is = vars isa Int ? (vars:vars) : vars
    @assert size(X, 1) == P
    out = Matrix{T}(undef, length(is), size(X, 2))
    @inbounds for j ∈ axes(X, 2), (ii, i) ∈ enumerate(is)
        out[ii, j] = var(p.models[i, min(j, K)], view(X, :, j))
    end
    return out
end
Statistics.var(p::Predictor, x::AbstractVector{<:Real}, vars::Union{Int, AbstractVector{Int}} = 1:size(p, 1)) =
    var(p, reshape(x, :, 1), vars)[:, 1]

"""
    std(p::Predictor, X, vars=1:outdim(p)) -> Matrix

Square root of `var`.
"""
Statistics.std(p::Predictor, X::AbstractMatrix{<:Real}, vars::Union{Int, AbstractVector{Int}} = 1:size(p, 1)) =
    sqrt.(var(p, X, vars))
Statistics.std(p::Predictor, x::AbstractVector{<:Real}, vars::Union{Int, AbstractVector{Int}} = 1:size(p, 1)) =
    sqrt.(var(p, x, vars))

"""
    mean_and_var(p::Predictor, X, vars=1:outdim(p)) -> (μ, σ²)

Joint posterior mean and predictive variance.
"""
function StatsBase.mean_and_var(
    p::Predictor{T, P, D, K},
    X::AbstractMatrix{<:Real},
    vars::Union{Int, AbstractVector{Int}} = 1:D,
) where {T, P, D, K}
    is = vars isa Int ? (vars:vars) : vars
    @assert size(X, 1) == P
    μ  = Matrix{T}(undef, length(is), size(X, 2))
    σ² = Matrix{T}(undef, length(is), size(X, 2))
    @inbounds for j ∈ axes(X, 2), (ii, i) ∈ enumerate(is)
        m, v = mean_and_var(p.models[i, min(j, K)], view(X, :, j))
        μ[ii, j]  = m
        σ²[ii, j] = v
    end
    return μ, σ²
end

"""
    mean_and_std(p::Predictor, X, vars=1:outdim(p)) -> (μ, σ)

Joint mean and standard deviation.
"""
StatsBase.mean_and_std(p::Predictor, X::AbstractMatrix{<:Real}, vars::Union{Int, AbstractVector{Int}} = 1:size(p, 1)) = begin
    μ, σ² = mean_and_var(p, X, vars)
    return μ, sqrt.(max.(σ², zero(eltype(σ²))))
end


#======================#
#= Normal constructor =#
#======================#

"""
    Distributions.Normal(p::Predictor, X::AbstractMatrix, vars=1:outdim(p)) -> Matrix{Normal}

Per-(variable, lag) posterior predictive Gaussian.
"""
function Distributions.Normal(
    p::Predictor,
    X::AbstractMatrix{<:Real},
    vars::Union{Int, AbstractVector{Int}} = 1:size(p, 1),
)
    μ, σ = mean_and_std(p, X, vars)
    return Normal.(μ, σ)
end
