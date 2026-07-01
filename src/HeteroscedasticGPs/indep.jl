## MIMO Gaussian Process types — base + independent outputs ##

"""
    FiniteMIMOGP{T, P, D, G}

A MIMO Gaussian process evaluated at a fixed `P×N` matrix of query points.
Created by calling a MIMO GP on a matrix: `gp(X)`.

Statistics all return `D×N Matrix{T}`:

    mean(fgp), var(fgp), std(fgp), rand([rng,] fgp)
"""
struct FiniteMIMOGP{T <: AbstractFloat, P, D, G <: GaussianProcess{T}}
    gp::G
    X::Matrix{T}    # P×N
end

FiniteMIMOGP(gp::G, X::AbstractMatrix) where {T, P, D, G <: MIMOHomoscedasticGP{T, P, D}} =
    FiniteMIMOGP{T, P, D, G}(gp, Matrix{T}(X))
FiniteMIMOGP(gp::G, X::AbstractMatrix) where {T, P, D, G <: MIMOMLHGP{T, P, D}} =
    FiniteMIMOGP{T, P, D, G}(gp, Matrix{T}(X))
FiniteMIMOGP(gp::G, X::AbstractMatrix) where {T, P, D, G <: MIMOImprovedMLHGP{T, P, D}} =
    FiniteMIMOGP{T, P, D, G}(gp, Matrix{T}(X))

Base.eltype(::FiniteMIMOGP{T}) where {T} = T
indim(::FiniteMIMOGP{T, P}) where {T, P} = P
outdim(::FiniteMIMOGP{T, P, D}) where {T, P, D} = D


## No-rng rand fallback for all FiniteMIMOGP ##

Random.rand(fgp::FiniteMIMOGP) = rand(Random.default_rng(), fgp)


## Callables for all MIMO family abstract types ##
#
# Defined here after FiniteMIMOGP exists; the abstract types themselves are defined
# in homoscedastic.jl, mlhgp.jl, and improved_mlhgp.jl.

(gp::MIMOHomoscedasticGP)(X::AbstractMatrix{<:Real}) = FiniteMIMOGP(gp, X)
(gp::MIMOMLHGP)(X::AbstractMatrix{<:Real}) = FiniteMIMOGP(gp, X)
(gp::MIMOImprovedMLHGP)(X::AbstractMatrix{<:Real}) = FiniteMIMOGP(gp, X)

# Single-point vector → reshape to P×1 for propagator sampling compatibility.
(gp::MIMOHomoscedasticGP)(x::AbstractVector{<:Real}) = FiniteMIMOGP(gp, reshape(x, :, 1))
(gp::MIMOMLHGP)(x::AbstractVector{<:Real}) = FiniteMIMOGP(gp, reshape(x, :, 1))
(gp::MIMOImprovedMLHGP)(x::AbstractVector{<:Real}) = FiniteMIMOGP(gp, reshape(x, :, 1))

# P=1 convenience: scalar → N=1 FiniteMIMOGP; plain Vector → N-point FiniteMIMOGP.
# These shadow the generic AbstractVector method above for P=1 types, since
# MIMOHomoscedasticGP{T,1} etc. are more specific dispatch targets.
(gp::MIMOHomoscedasticGP{T, 1})(x::Real) where {T} = FiniteMIMOGP(gp, reshape([float(x)], 1, 1))
(gp::MIMOMLHGP{T, 1})(x::Real) where {T} = FiniteMIMOGP(gp, reshape([float(x)], 1, 1))
(gp::MIMOImprovedMLHGP{T, 1})(x::Real) where {T} = FiniteMIMOGP(gp, reshape([float(x)], 1, 1))

(gp::MIMOHomoscedasticGP{T, 1})(X::AbstractVector{<:Real}) where {T} = FiniteMIMOGP(gp, reshape(float.(X), 1, :))
(gp::MIMOMLHGP{T, 1})(X::AbstractVector{<:Real}) where {T} = FiniteMIMOGP(gp, reshape(float.(X), 1, :))
(gp::MIMOImprovedMLHGP{T, 1})(X::AbstractVector{<:Real}) where {T} = FiniteMIMOGP(gp, reshape(float.(X), 1, :))


## Concrete Independent MIMO types ##

"""
    IndependentHomoscedasticGP{T, P, D}

MIMO GP with `D` independent [`MISOHomoscedasticGP`](@ref) outputs.
"""
struct IndependentHomoscedasticGP{T <: AbstractFloat, P, D} <: MIMOHomoscedasticGP{T, P, D}
    models::Vector{MISOHomoscedasticGP{T, P}}

    function IndependentHomoscedasticGP{T, P, D}(
            models::Vector{MISOHomoscedasticGP{T, P}},
        ) where {T, P, D}
        length(models) == D ||
            throw(DimensionMismatch("Expected $D models, got $(length(models))"))
        return new{T, P, D}(models)
    end
end
IndependentHomoscedasticGP(models::Vector{MISOHomoscedasticGP{T, P}}) where {T, P} =
    IndependentHomoscedasticGP{T, P, length(models)}(models)


"""
    IndependentMLHGP{T, P, D}

MIMO GP with `D` independent [`MISOMLHGP`](@ref) outputs.
"""
struct IndependentMLHGP{T <: AbstractFloat, P, D} <: MIMOMLHGP{T, P, D}
    models::Vector{MISOMLHGP{T, P}}

    function IndependentMLHGP{T, P, D}(models::Vector{MISOMLHGP{T, P}}) where {T, P, D}
        length(models) == D ||
            throw(DimensionMismatch("Expected $D models, got $(length(models))"))
        return new{T, P, D}(models)
    end
end
IndependentMLHGP(models::Vector{MISOMLHGP{T, P}}) where {T, P} =
    IndependentMLHGP{T, P, length(models)}(models)


"""
    IndependentImprovedMLHGP{T, P, D}

MIMO GP with `D` independent [`MISOImprovedMLHGP`](@ref) outputs.
"""
struct IndependentImprovedMLHGP{T <: AbstractFloat, P, D} <: MIMOImprovedMLHGP{T, P, D}
    models::Vector{MISOImprovedMLHGP{T, P}}

    function IndependentImprovedMLHGP{T, P, D}(
            models::Vector{MISOImprovedMLHGP{T, P}},
        ) where {T, P, D}
        length(models) == D ||
            throw(DimensionMismatch("Expected $D models, got $(length(models))"))
        return new{T, P, D}(models)
    end
end
IndependentImprovedMLHGP(models::Vector{MISOImprovedMLHGP{T, P}}) where {T, P} =
    IndependentImprovedMLHGP{T, P, length(models)}(models)


## Backward-compat aliases (to be removed in a future cleanup PR) ##

const IndepHomoscedasticGP = IndependentHomoscedasticGP
const IndepMLHGP = IndependentMLHGP
const IndepImprovedMLHGP = IndependentImprovedMLHGP


## Statistics for all Independent MIMO types ##
#
# All delegate to the inner MISO models. Each model returns a Vector{T} (length N)
# for mean/var/rand; stack(...; dims=1) assembles these into a D×N matrix.
#
# Shared helpers avoid repeating the stack logic across the three Independent types.

function _indep_mean(fgp::FiniteMIMOGP)
    stack(mean(m(ColVecs(fgp.X))) for m in fgp.gp.models; dims = 1)
end
function _indep_var(fgp::FiniteMIMOGP)
    stack(var(m(ColVecs(fgp.X))) for m in fgp.gp.models; dims = 1)
end
function _indep_rand(rng::Random.AbstractRNG, fgp::FiniteMIMOGP)
    stack(rand(rng, m(ColVecs(fgp.X))) for m in fgp.gp.models; dims = 1)
end

Statistics.mean(fgp::FiniteMIMOGP{T, P, D, <:IndependentHomoscedasticGP}) where {T, P, D} = _indep_mean(fgp)
Statistics.mean(fgp::FiniteMIMOGP{T, P, D, <:IndependentMLHGP}) where {T, P, D} = _indep_mean(fgp)
Statistics.mean(fgp::FiniteMIMOGP{T, P, D, <:IndependentImprovedMLHGP}) where {T, P, D} = _indep_mean(fgp)

Statistics.var(fgp::FiniteMIMOGP{T, P, D, <:IndependentHomoscedasticGP}) where {T, P, D} = _indep_var(fgp)
Statistics.var(fgp::FiniteMIMOGP{T, P, D, <:IndependentMLHGP}) where {T, P, D} = _indep_var(fgp)
Statistics.var(fgp::FiniteMIMOGP{T, P, D, <:IndependentImprovedMLHGP}) where {T, P, D} = _indep_var(fgp)

# cov for Independent types: diagonal D×D×N tensor (outputs are uncorrelated).
function _indep_cov(fgp::FiniteMIMOGP{T, P, D}) where {T, P, D}
    σ² = Statistics.var(fgp)   # D×N
    N = size(σ², 2)
    Σ = zeros(T, D, D, N)
    @inbounds for n in 1:N, d in 1:D
        Σ[d, d, n] = σ²[d, n]
    end
    return Σ
end
Statistics.cov(fgp::FiniteMIMOGP{T, P, D, <:IndependentHomoscedasticGP}) where {T, P, D} = _indep_cov(fgp)
Statistics.cov(fgp::FiniteMIMOGP{T, P, D, <:IndependentMLHGP}) where {T, P, D} = _indep_cov(fgp)
Statistics.cov(fgp::FiniteMIMOGP{T, P, D, <:IndependentImprovedMLHGP}) where {T, P, D} = _indep_cov(fgp)

Random.rand(rng::Random.AbstractRNG, fgp::FiniteMIMOGP{T, P, D, <:IndependentHomoscedasticGP}) where {T, P, D} = _indep_rand(rng, fgp)
Random.rand(rng::Random.AbstractRNG, fgp::FiniteMIMOGP{T, P, D, <:IndependentMLHGP}) where {T, P, D} = _indep_rand(rng, fgp)
Random.rand(rng::Random.AbstractRNG, fgp::FiniteMIMOGP{T, P, D, <:IndependentImprovedMLHGP}) where {T, P, D} = _indep_rand(rng, fgp)

# std, mean_and_var, mean_and_std are the same expression for all FiniteMIMOGP types;
# they delegate to mean/var which dispatch correctly per concrete type.
Statistics.std(fgp::FiniteMIMOGP) = sqrt.(Statistics.var(fgp))
StatsBase.mean_and_var(fgp::FiniteMIMOGP) = (Statistics.mean(fgp), Statistics.var(fgp))
StatsBase.mean_and_std(fgp::FiniteMIMOGP) = (Statistics.mean(fgp), Statistics.std(fgp))

# MIMO single-point marginals: mirror of `(gp::MISOGaussianProcess)(x) → Normal`.
# Assumes the FiniteMIMOGP was created with a single query point (N=1).
AbstractGPs.marginals(fgp::FiniteMIMOGP{T, P, D}) where {T, P, D} =
    let (μ, σ) = mean_and_std(fgp)
        [Normal(μ[d, 1], σ[d, 1]) for d in 1:D]
    end


# MIMOGaussianProcess Union is defined at the bottom of residual_pca.jl so it can
# include the ResidualPCA* concrete types that are defined there.
