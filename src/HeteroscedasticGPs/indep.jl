## MO Gaussian Process types — base + independent outputs ##

"""
    FiniteMOGP{T, P, D, G}

A MO Gaussian process evaluated at a fixed `P×N` matrix of query points.
Created by calling a MO GP on a matrix: `gp(X)`.

Statistics all return `D×N Matrix{T}`:

    mean(fgp), var(fgp), std(fgp), rand([rng,] fgp)
"""
struct FiniteMOGP{T <: AbstractFloat, P, D, G <: GaussianProcess{T}}
    gp::G
    X::Matrix{T}    # P×N
end

FiniteMOGP(gp::G, X::AbstractMatrix) where {T, P, D, G <: AbstractMOHomoscedasticGP{T, P, D}} =
    FiniteMOGP{T, P, D, G}(gp, Matrix{T}(X))
FiniteMOGP(gp::G, X::AbstractMatrix) where {T, P, D, G <: AbstractMOMLHGP{T, P, D}} =
    FiniteMOGP{T, P, D, G}(gp, Matrix{T}(X))
FiniteMOGP(gp::G, X::AbstractMatrix) where {T, P, D, G <: AbstractMOImprovedMLHGP{T, P, D}} =
    FiniteMOGP{T, P, D, G}(gp, Matrix{T}(X))

Base.eltype(::FiniteMOGP{T}) where {T} = T
indim(::FiniteMOGP{T, P}) where {T, P} = P
outdim(::FiniteMOGP{T, P, D}) where {T, P, D} = D


## No-rng rand fallback for all FiniteMOGP ##

Random.rand(fgp::FiniteMOGP) = rand(Random.default_rng(), fgp)


## Callables for all MO family abstract types ##
#
# Defined here after FiniteMOGP exists; the abstract types themselves are defined
# in homoscedastic.jl, mlhgp.jl, and improved_mlhgp.jl.

(gp::AbstractMOHomoscedasticGP)(X::AbstractMatrix{<:Real}) = FiniteMOGP(gp, X)
(gp::AbstractMOMLHGP)(X::AbstractMatrix{<:Real}) = FiniteMOGP(gp, X)
(gp::AbstractMOImprovedMLHGP)(X::AbstractMatrix{<:Real}) = FiniteMOGP(gp, X)

# Single-point vector → reshape to P×1 for propagator sampling compatibility.
(gp::AbstractMOHomoscedasticGP)(x::AbstractVector{<:Real}) = FiniteMOGP(gp, reshape(x, :, 1))
(gp::AbstractMOMLHGP)(x::AbstractVector{<:Real}) = FiniteMOGP(gp, reshape(x, :, 1))
(gp::AbstractMOImprovedMLHGP)(x::AbstractVector{<:Real}) = FiniteMOGP(gp, reshape(x, :, 1))

# P=1 convenience: scalar → N=1 FiniteMOGP; plain Vector → N-point FiniteMOGP.
# These shadow the generic AbstractVector method above for P=1 types, since
# AbstractMOHomoscedasticGP{T,1} etc. are more specific dispatch targets.
(gp::AbstractMOHomoscedasticGP{T, 1})(x::Real) where {T} = FiniteMOGP(gp, reshape([float(x)], 1, 1))
(gp::AbstractMOMLHGP{T, 1})(x::Real) where {T} = FiniteMOGP(gp, reshape([float(x)], 1, 1))
(gp::AbstractMOImprovedMLHGP{T, 1})(x::Real) where {T} = FiniteMOGP(gp, reshape([float(x)], 1, 1))

(gp::AbstractMOHomoscedasticGP{T, 1})(X::AbstractVector{<:Real}) where {T} = FiniteMOGP(gp, reshape(float.(X), 1, :))
(gp::AbstractMOMLHGP{T, 1})(X::AbstractVector{<:Real}) where {T} = FiniteMOGP(gp, reshape(float.(X), 1, :))
(gp::AbstractMOImprovedMLHGP{T, 1})(X::AbstractVector{<:Real}) where {T} = FiniteMOGP(gp, reshape(float.(X), 1, :))


## Concrete Independent MO types ##

"""
    IndependentHomoscedasticGP{T, P, D}

MO GP with `D` independent [`SOHomoscedasticGP`](@ref) outputs.
"""
struct IndependentHomoscedasticGP{T <: AbstractFloat, P, D} <: AbstractMOHomoscedasticGP{T, P, D}
    models::Vector{SOHomoscedasticGP{T, P}}

    function IndependentHomoscedasticGP{T, P, D}(
            models::Vector{SOHomoscedasticGP{T, P}},
        ) where {T, P, D}
        length(models) == D ||
            throw(DimensionMismatch("Expected $D models, got $(length(models))"))
        return new{T, P, D}(models)
    end
end
IndependentHomoscedasticGP(models::Vector{SOHomoscedasticGP{T, P}}) where {T, P} =
    IndependentHomoscedasticGP{T, P, length(models)}(models)


"""
    IndependentMLHGP{T, P, D}

MO GP with `D` independent [`SOMLHGP`](@ref) outputs.
"""
struct IndependentMLHGP{T <: AbstractFloat, P, D} <: AbstractMOMLHGP{T, P, D}
    models::Vector{SOMLHGP{T, P}}

    function IndependentMLHGP{T, P, D}(models::Vector{SOMLHGP{T, P}}) where {T, P, D}
        length(models) == D ||
            throw(DimensionMismatch("Expected $D models, got $(length(models))"))
        return new{T, P, D}(models)
    end
end
IndependentMLHGP(models::Vector{SOMLHGP{T, P}}) where {T, P} =
    IndependentMLHGP{T, P, length(models)}(models)


"""
    IndependentImprovedMLHGP{T, P, D}

MO GP with `D` independent [`SOImprovedMLHGP`](@ref) outputs.
"""
struct IndependentImprovedMLHGP{T <: AbstractFloat, P, D} <: AbstractMOImprovedMLHGP{T, P, D}
    models::Vector{SOImprovedMLHGP{T, P}}

    function IndependentImprovedMLHGP{T, P, D}(
            models::Vector{SOImprovedMLHGP{T, P}},
        ) where {T, P, D}
        length(models) == D ||
            throw(DimensionMismatch("Expected $D models, got $(length(models))"))
        return new{T, P, D}(models)
    end
end
IndependentImprovedMLHGP(models::Vector{SOImprovedMLHGP{T, P}}) where {T, P} =
    IndependentImprovedMLHGP{T, P, length(models)}(models)


## Statistics for all Independent MO types ##
#
# All delegate to the inner SO models. Each model returns a Vector{T} (length N)
# for mean/var/rand; stack(...; dims=1) assembles these into a D×N matrix.
#
# Shared helpers avoid repeating the stack logic across the three Independent types.

function _indep_mean(fgp::FiniteMOGP)
    stack(mean(m(ColVecs(fgp.X))) for m in fgp.gp.models; dims = 1)
end
function _indep_var(fgp::FiniteMOGP)
    stack(var(m(ColVecs(fgp.X))) for m in fgp.gp.models; dims = 1)
end
function _indep_rand(rng::Random.AbstractRNG, fgp::FiniteMOGP)
    stack(rand(rng, m(ColVecs(fgp.X))) for m in fgp.gp.models; dims = 1)
end

Statistics.mean(fgp::FiniteMOGP{T, P, D, <:IndependentHomoscedasticGP}) where {T, P, D} = _indep_mean(fgp)
Statistics.mean(fgp::FiniteMOGP{T, P, D, <:IndependentMLHGP}) where {T, P, D} = _indep_mean(fgp)
Statistics.mean(fgp::FiniteMOGP{T, P, D, <:IndependentImprovedMLHGP}) where {T, P, D} = _indep_mean(fgp)

Statistics.var(fgp::FiniteMOGP{T, P, D, <:IndependentHomoscedasticGP}) where {T, P, D} = _indep_var(fgp)
Statistics.var(fgp::FiniteMOGP{T, P, D, <:IndependentMLHGP}) where {T, P, D} = _indep_var(fgp)
Statistics.var(fgp::FiniteMOGP{T, P, D, <:IndependentImprovedMLHGP}) where {T, P, D} = _indep_var(fgp)

# cov for Independent types: diagonal D×D×N tensor (outputs are uncorrelated).
function _indep_cov(fgp::FiniteMOGP{T, P, D}) where {T, P, D}
    σ² = Statistics.var(fgp)   # D×N
    N = size(σ², 2)
    Σ = zeros(T, D, D, N)
    @inbounds for n in 1:N, d in 1:D
        Σ[d, d, n] = σ²[d, n]
    end
    return Σ
end
Statistics.cov(fgp::FiniteMOGP{T, P, D, <:IndependentHomoscedasticGP}) where {T, P, D} = _indep_cov(fgp)
Statistics.cov(fgp::FiniteMOGP{T, P, D, <:IndependentMLHGP}) where {T, P, D} = _indep_cov(fgp)
Statistics.cov(fgp::FiniteMOGP{T, P, D, <:IndependentImprovedMLHGP}) where {T, P, D} = _indep_cov(fgp)

Random.rand(rng::Random.AbstractRNG, fgp::FiniteMOGP{T, P, D, <:IndependentHomoscedasticGP}) where {T, P, D} = _indep_rand(rng, fgp)
Random.rand(rng::Random.AbstractRNG, fgp::FiniteMOGP{T, P, D, <:IndependentMLHGP}) where {T, P, D} = _indep_rand(rng, fgp)
Random.rand(rng::Random.AbstractRNG, fgp::FiniteMOGP{T, P, D, <:IndependentImprovedMLHGP}) where {T, P, D} = _indep_rand(rng, fgp)

# std, mean_and_var, mean_and_std are the same expression for all FiniteMOGP types;
# they delegate to mean/var which dispatch correctly per concrete type.
Statistics.std(fgp::FiniteMOGP) = sqrt.(Statistics.var(fgp))
StatsBase.mean_and_var(fgp::FiniteMOGP) = (Statistics.mean(fgp), Statistics.var(fgp))
StatsBase.mean_and_std(fgp::FiniteMOGP) = (Statistics.mean(fgp), Statistics.std(fgp))

# MO single-point marginals: mirror of `(gp::SOGaussianProcess)(x) → Normal`.
# Assumes the FiniteMOGP was created with a single query point (N=1).
AbstractGPs.marginals(fgp::FiniteMOGP{T, P, D}) where {T, P, D} =
    let (μ, σ) = mean_and_std(fgp)
        [Normal(μ[d, 1], σ[d, 1]) for d in 1:D]
    end


# MOGaussianProcess Union is defined at the bottom of residual_pca.jl so it can
# include the ResidualPCA* concrete types that are defined there.
