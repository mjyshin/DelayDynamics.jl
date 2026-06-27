## MIMO Gaussian Process types — base + independent outputs ##

"""
    MIMOGaussianProcess{T, P, D}

Abstract supertype for multi-input multi-output GP predictors.
`T` = float type, `P` = input dimension, `D` = number of outputs.

Concrete subtypes are callable: `gp(X)` where `X` is a `P×N` matrix returns a
[`FiniteMIMOGP`](@ref) on which `mean`, `var`, `std`, `rand` can be called.
"""
abstract type MIMOGaussianProcess{T <: AbstractFloat, P, D} <: GaussianProcess{T} end

Base.eltype(::MIMOGaussianProcess{T}) where {T} = T
indim(::MIMOGaussianProcess{T, P}) where {T, P} = P
outdim(::MIMOGaussianProcess{T, P, D}) where {T, P, D} = D


"""
    FiniteMIMOGP{T, P, D, G}

A `MIMOGaussianProcess` evaluated at a fixed `P×N` matrix of query points.
Created by calling a `MIMOGaussianProcess` on a matrix: `gp(X)`.

Statistics all return `D×N Matrix{T}`:

    mean(fgp), var(fgp), std(fgp), rand([rng,] fgp)
"""
struct FiniteMIMOGP{T <: AbstractFloat, P, D, G <: MIMOGaussianProcess{T, P, D}}
    gp::G
    X::Matrix{T}    # P×N
end

FiniteMIMOGP(gp::G, X::AbstractMatrix) where {T, P, D, G <: MIMOGaussianProcess{T, P, D}} =
    FiniteMIMOGP{T, P, D, G}(gp, Matrix{T}(X))

Base.eltype(::FiniteMIMOGP{T}) where {T} = T
indim(::FiniteMIMOGP{T, P}) where {T, P} = P
outdim(::FiniteMIMOGP{T, P, D}) where {T, P, D} = D


## No-rng rand fallback for all FiniteMIMOGP ##

Random.rand(fgp::FiniteMIMOGP) = rand(Random.default_rng(), fgp)


## Abstract supertype for all independent MIMO GPs ##

"""
    AbstractIndepMIMOGP{T, P, D}

Abstract supertype for MIMO GPs that predict `D` outputs independently —
one MISO GP per output row, all sharing the same `P`-dimensional input space.
The `models` field (length `D` vector of MISO GPs) must be present on all subtypes.
"""
abstract type AbstractIndepMIMOGP{T, P, D} <: MIMOGaussianProcess{T, P, D} end

(gp::AbstractIndepMIMOGP)(X::AbstractMatrix{<:Real}) = FiniteMIMOGP(gp, X)


## Concrete Indep MIMO types ##

"""
    IndepHomoscedasticGP{T, P, D}

MIMO GP with `D` independent [`HomoscedasticGP`](@ref) outputs.
"""
struct IndepHomoscedasticGP{T <: AbstractFloat, P, D} <: AbstractIndepMIMOGP{T, P, D}
    models::Vector{HomoscedasticGP{T, P}}

    function IndepHomoscedasticGP{T, P, D}(
            models::Vector{HomoscedasticGP{T, P}},
        ) where {T, P, D}
        length(models) == D ||
            throw(DimensionMismatch("Expected $D models, got $(length(models))"))
        return new{T, P, D}(models)
    end
end
IndepHomoscedasticGP(models::Vector{HomoscedasticGP{T, P}}) where {T, P} =
    IndepHomoscedasticGP{T, P, length(models)}(models)


"""
    IndepMLHGP{T, P, D}

MIMO GP with `D` independent [`MLHGP`](@ref) outputs.
"""
struct IndepMLHGP{T <: AbstractFloat, P, D} <: AbstractIndepMIMOGP{T, P, D}
    models::Vector{MLHGP{T, P}}

    function IndepMLHGP{T, P, D}(models::Vector{MLHGP{T, P}}) where {T, P, D}
        length(models) == D ||
            throw(DimensionMismatch("Expected $D models, got $(length(models))"))
        return new{T, P, D}(models)
    end
end
IndepMLHGP(models::Vector{MLHGP{T, P}}) where {T, P} =
    IndepMLHGP{T, P, length(models)}(models)


"""
    IndepImprovedMLHGP{T, P, D}

MIMO GP with `D` independent [`ImprovedMLHGP`](@ref) outputs.
"""
struct IndepImprovedMLHGP{T <: AbstractFloat, P, D} <: AbstractIndepMIMOGP{T, P, D}
    models::Vector{ImprovedMLHGP{T, P}}

    function IndepImprovedMLHGP{T, P, D}(
            models::Vector{ImprovedMLHGP{T, P}},
        ) where {T, P, D}
        length(models) == D ||
            throw(DimensionMismatch("Expected $D models, got $(length(models))"))
        return new{T, P, D}(models)
    end
end
IndepImprovedMLHGP(models::Vector{ImprovedMLHGP{T, P}}) where {T, P} =
    IndepImprovedMLHGP{T, P, length(models)}(models)


## Statistics for all Indep MIMO types ##
#
# All delegate to the inner MISO models. Each model returns a Vector{T} (length N)
# for mean/var/rand; stack(...; dims=1) assembles these into a D×N matrix.

Statistics.mean(
    fgp::FiniteMIMOGP{T, P, D, <:AbstractIndepMIMOGP{T, P, D}},
) where {T, P, D} =
    stack(mean(m(ColVecs(fgp.X))) for m in fgp.gp.models; dims = 1)

Statistics.var(
    fgp::FiniteMIMOGP{T, P, D, <:AbstractIndepMIMOGP{T, P, D}},
) where {T, P, D} =
    stack(var(m(ColVecs(fgp.X))) for m in fgp.gp.models; dims = 1)

Statistics.std(
    fgp::FiniteMIMOGP{T, P, D, <:AbstractIndepMIMOGP{T, P, D}},
) where {T, P, D} = sqrt.(var(fgp))

Random.rand(
    rng::Random.AbstractRNG,
    fgp::FiniteMIMOGP{T, P, D, <:AbstractIndepMIMOGP{T, P, D}},
) where {T, P, D} =
    stack(rand(rng, m(ColVecs(fgp.X))) for m in fgp.gp.models; dims = 1)

StatsBase.mean_and_var(
    fgp::FiniteMIMOGP{T, P, D, <:AbstractIndepMIMOGP{T, P, D}},
) where {T, P, D} = (mean(fgp), var(fgp))

StatsBase.mean_and_std(
    fgp::FiniteMIMOGP{T, P, D, <:AbstractIndepMIMOGP{T, P, D}},
) where {T, P, D} = (mean(fgp), std(fgp))
