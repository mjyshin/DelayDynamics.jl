## MO abstract family roots ##

"""
    AbstractMOHomoscedasticGP{T, P, D}

Abstract supertype for multi-output homoscedastic GP predictors. `T` = float type,
`P` = input dimension, `D` = number of outputs.

Concrete subtype: [`IndependentHomoscedasticGP`](@ref).
"""
abstract type AbstractMOHomoscedasticGP{T <: AbstractFloat, P, D} <:
              AbstractHomoscedasticGP{T} end

indim(::AbstractMOHomoscedasticGP{T, P}) where {T, P} = P
outdim(::AbstractMOHomoscedasticGP{T, P, D}) where {T, P, D} = D

"""
    AbstractMOMLHGP{T, P, D}

Abstract supertype for multi-output AbstractMLHGP predictors. `T` = float type,
`P` = input dimension, `D` = number of outputs.

Concrete subtype: [`IndependentMLHGP`](@ref).
"""
abstract type AbstractMOMLHGP{T <: AbstractFloat, P, D} <: AbstractMLHGP{T} end

indim(::AbstractMOMLHGP{T, P}) where {T, P} = P
outdim(::AbstractMOMLHGP{T, P, D}) where {T, P, D} = D

"""
    AbstractMOImprovedMLHGP{T, P, D}

Abstract supertype for multi-output AbstractImprovedMLHGP predictors. `T` = float type,
`P` = input dimension, `D` = number of outputs.

Concrete subtype: [`IndependentImprovedMLHGP`](@ref).
"""
abstract type AbstractMOImprovedMLHGP{T <: AbstractFloat, P, D} <: AbstractImprovedMLHGP{T} end

indim(::AbstractMOImprovedMLHGP{T, P}) where {T, P} = P
outdim(::AbstractMOImprovedMLHGP{T, P, D}) where {T, P, D} = D

## FiniteMOGP ##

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

function FiniteMOGP(gp::G, X::AbstractMatrix) where {
        T, P, D, G <: AbstractMOHomoscedasticGP{T, P, D}}
    FiniteMOGP{T, P, D, G}(gp, Matrix{T}(X))
end
function FiniteMOGP(gp::G, X::AbstractMatrix) where {T, P, D, G <: AbstractMOMLHGP{T, P, D}}
    FiniteMOGP{T, P, D, G}(gp, Matrix{T}(X))
end
function FiniteMOGP(gp::G, X::AbstractMatrix) where {
        T, P, D, G <: AbstractMOImprovedMLHGP{T, P, D}}
    FiniteMOGP{T, P, D, G}(gp, Matrix{T}(X))
end

Base.eltype(::FiniteMOGP{T}) where {T} = T
indim(::FiniteMOGP{T, P}) where {T, P} = P
outdim(::FiniteMOGP{T, P, D}) where {T, P, D} = D

## No-rng rand fallback for all FiniteMOGP ##

Random.rand(fgp::FiniteMOGP) = rand(Random.default_rng(), fgp)

## Callables for all MO family abstract types ##
#
# Defined here after FiniteMOGP exists. The abstract types are defined just above.

(gp::AbstractMOHomoscedasticGP)(X::AbstractMatrix{<:Real}) = FiniteMOGP(gp, X)
(gp::AbstractMOMLHGP)(X::AbstractMatrix{<:Real}) = FiniteMOGP(gp, X)
(gp::AbstractMOImprovedMLHGP)(X::AbstractMatrix{<:Real}) = FiniteMOGP(gp, X)

# Single-point vector → reshape to P×1 for propagator sampling compatibility.
function (gp::AbstractMOHomoscedasticGP)(x::AbstractVector{<:Real})
    FiniteMOGP(gp, reshape(x, :, 1))
end
(gp::AbstractMOMLHGP)(x::AbstractVector{<:Real}) = FiniteMOGP(gp, reshape(x, :, 1))
(gp::AbstractMOImprovedMLHGP)(x::AbstractVector{<:Real}) = FiniteMOGP(gp, reshape(x, :, 1))

# P=1 convenience: scalar → N=1 FiniteMOGP. Plain Vector → N-point FiniteMOGP.
# These shadow the generic AbstractVector method above for P=1 types.
# AbstractMOHomoscedasticGP{T,1} etc. are more specific dispatch targets, so they take priority.
function (gp::AbstractMOHomoscedasticGP{T, 1})(x::Real) where {T}
    FiniteMOGP(gp, reshape([float(x)], 1, 1))
end
(gp::AbstractMOMLHGP{T, 1})(x::Real) where {T} = FiniteMOGP(gp, reshape([float(x)], 1, 1))
function (gp::AbstractMOImprovedMLHGP{T, 1})(x::Real) where {T}
    FiniteMOGP(gp, reshape([float(x)], 1, 1))
end

function (gp::AbstractMOHomoscedasticGP{T, 1})(X::AbstractVector{<:Real}) where {T}
    FiniteMOGP(gp, reshape(float.(X), 1, :))
end
function (gp::AbstractMOMLHGP{T, 1})(X::AbstractVector{<:Real}) where {T}
    FiniteMOGP(gp, reshape(float.(X), 1, :))
end
function (gp::AbstractMOImprovedMLHGP{T, 1})(X::AbstractVector{<:Real}) where {T}
    FiniteMOGP(gp, reshape(float.(X), 1, :))
end

## Independent ##

"""
    IndependentHomoscedasticGP{T, P, D}

MO GP with `D` independent [`SOHomoscedasticGP`](@ref) outputs.
"""
struct IndependentHomoscedasticGP{T <: AbstractFloat, P, D} <:
       AbstractMOHomoscedasticGP{T, P, D}
    models::Vector{SOHomoscedasticGP{T, P}}

    function IndependentHomoscedasticGP{T, P, D}(
            models::Vector{SOHomoscedasticGP{T, P}},
    ) where {T, P, D}
        length(models) == D ||
            throw(DimensionMismatch("Expected $D models, got $(length(models))"))
        return new{T, P, D}(models)
    end
end
function IndependentHomoscedasticGP(models::Vector{SOHomoscedasticGP{T, P}}) where {T, P}
    IndependentHomoscedasticGP{T, P, length(models)}(models)
end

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
function IndependentMLHGP(models::Vector{SOMLHGP{T, P}}) where {T, P}
    IndependentMLHGP{T, P, length(models)}(models)
end

"""
    IndependentImprovedMLHGP{T, P, D}

MO GP with `D` independent [`SOImprovedMLHGP`](@ref) outputs.
"""
struct IndependentImprovedMLHGP{T <: AbstractFloat, P, D} <:
       AbstractMOImprovedMLHGP{T, P, D}
    models::Vector{SOImprovedMLHGP{T, P}}

    function IndependentImprovedMLHGP{T, P, D}(
            models::Vector{SOImprovedMLHGP{T, P}},
    ) where {T, P, D}
        length(models) == D ||
            throw(DimensionMismatch("Expected $D models, got $(length(models))"))
        return new{T, P, D}(models)
    end
end
function IndependentImprovedMLHGP(models::Vector{SOImprovedMLHGP{T, P}}) where {T, P}
    IndependentImprovedMLHGP{T, P, length(models)}(models)
end

const _IndependentMOGP{T, P, D} = Union{
    IndependentHomoscedasticGP{T, P, D}, IndependentMLHGP{T, P, D},
    IndependentImprovedMLHGP{T, P, D}}

## ResidualCopula ##

"""
    ResidualCopulaGP{T, P, D, G, C}

MO GP whose `D` outputs are independent GPs (`base`, any `Independent*` type) with their
observation noise coupled through a copula `copula` [1]. At a query point `x`:

```
y = f(x) + ϵ(x) ⊙ Φ⁻¹(U),   U ~ copula
```

where `f_d` is output `d`'s signal posterior and `ϵ_d²(x)` its noise variance. Marginals
equal those of `base`; only the noise is correlated, so the coupling fades where epistemic
uncertainty dominates. The copula is fit by rank-based pseudo-likelihood [2] to the
leave-one-out standardized residuals of `base` [3].

# Fields
- `base`   : the `Independent*` GP giving each output's marginal
- `copula` : fitted Copulas.jl copula over the `D` noise shocks
- `R_ns`   : `D×D` correlation of the normal scores `Φ⁻¹(U)` (equals the copula matrix for
  `GaussianCopula`), used by `cov`
- `mean_a` : mean of `1 - H_ii` over the training points (hat-matrix diagonal); near 0 means
  the signal GPs interpolate and the noise dependence is weakly identified

!!! note
    Residuals at points whose hat value exceeds `default_loo_hat_max` are dropped before
    the dependence is fit. If no more than `D` points remain, all points are used and a
    warning is emitted; the near-interpolated points then shrink the fitted dependence
    toward independence. [`ResidualPCAGP`](@ref) uses the same residuals.

# Fit via
```julia
fit(GaussianProcess, X, Y; multi=ResidualCopula())                  # Gaussian copula
fit(GaussianProcess, X, Y; multi=ResidualCopula(family=TCopula))    # tail dependence
```

[1] - A. Sklar. "Fonctions de répartition à n dimensions et leurs marges". Publications de
l'Institut de Statistique de l'Université de Paris 8. 1959.

[2] - C. Genest, K. Ghoudi, and L.-P. Rivest. "A semiparametric estimation procedure of
dependence parameters in multivariate families of distributions". Biometrika 82(3). 1995.

[3] - C. E. Rasmussen and C. K. I. Williams. "Gaussian Processes for Machine Learning",
§5.4.2. MIT Press. 2006.
"""
struct ResidualCopulaGP{T <: AbstractFloat, P, D, G <: _IndependentMOGP{T, P, D},
    C <: Copulas.Copula} <: GaussianProcess{T}
    base::G
    copula::C
    R_ns::Matrix{T}
    mean_a::T

    function ResidualCopulaGP(base::G, copula::C, R_ns::AbstractMatrix,
            mean_a::Real) where {
            T, P, D, G <: _IndependentMOGP{T, P, D}, C <: Copulas.Copula}
        length(copula) == D ||
            throw(DimensionMismatch("copula has dimension $(length(copula)), expected $D"))
        size(R_ns) == (D, D) || throw(DimensionMismatch("R_ns must be $(D)×$(D)"))
        return new{T, P, D, G, C}(base, copula, Matrix{T}(R_ns), T(mean_a))
    end
end

indim(::ResidualCopulaGP{T, P}) where {T, P} = P
outdim(::ResidualCopulaGP{T, P, D}) where {T, P, D} = D

function FiniteMOGP(gp::G, X::AbstractMatrix) where {
        T, P, D, G <: ResidualCopulaGP{T, P, D}}
    FiniteMOGP{T, P, D, G}(gp, Matrix{T}(X))
end

(gp::ResidualCopulaGP)(X::AbstractMatrix{<:Real}) = FiniteMOGP(gp, X)
(gp::ResidualCopulaGP)(x::AbstractVector{<:Real}) = FiniteMOGP(gp, reshape(x, :, 1))
function (gp::ResidualCopulaGP{T, 1})(x::Real) where {T}
    FiniteMOGP(gp, reshape([float(x)], 1, 1))
end
function (gp::ResidualCopulaGP{T, 1})(X::AbstractVector{<:Real}) where {T}
    FiniteMOGP(gp, reshape(float.(X), 1, :))
end

## ResidualPCA (scaled residuals) ##

"""
    ResidualPCAGP{T, P, D, G, M}

MO GP whose `D` outputs are independent GPs (`base`, any `Independent*` type), with noise
coupled through a Gaussian copula whose correlation varies with the input. At a query
point `x`:

```
y = f(x) + ϵ(x) ⊙ ξ,   ξ ~ N(0, R(x)),   R(x) = cov2cor(W diag(σ²(x)) Wᵀ + W_res W_resᵀ)
```

where `f_d` is output `d`'s signal posterior and `ϵ_d²(x)` its noise variance, so `mean`
and `var` equal `base`'s. `W` is the PCA of `base`'s leave-one-out standardized
residuals [1], the same residuals [`ResidualCopulaGP`](@ref) fits its copula to.
`σ_k²(x)` is the constant principal variance `λ_pc[k]`, unless a variance model of `base`'s
noise family (a moment GP on `|s_k|^v` for `ImprovedMLHGP`, an `SOMLHGP` on `s_k` for
`MLHGP`) beats it in leave-one-out log score; `varying[k]` records which. With no
varying PC, `R` is the Pearson correlation of the residuals, the Gaussian
`ResidualCopulaGP` up to its rank-based estimator.

# Fields
- `base`    : the `Independent*` GP giving each output's marginal
- `W`       : `D×K` retained principal directions (`W'W = I`)
- `λ_pc`    : `K` retained principal variances
- `W_res`   : `D×(D-K)` dropped directions scaled by the square root of their variances
- `pcs`     : per-PC variance models (empty for `Homoscedastic`)
- `varying` : `K` flags, `true` where `pcs[k]` is used instead of `λ_pc[k]`
- `mean_a`  : mean of `1 - H_ii` over the training points; see [`ResidualCopulaGP`](@ref)

# Fit via
```julia
fit(GaussianProcess, X, Y; multi=ResidualPCA())               # default noise=ImprovedMLHGP()
fit(GaussianProcess, X, Y; multi=ResidualPCA(pratio=0.95))
```

[1] - C. E. Rasmussen and C. K. I. Williams. "Gaussian Processes for Machine Learning",
§5.4.2. MIT Press. 2006.
"""
struct ResidualPCAGP{T <: AbstractFloat, P, D, G <: _IndependentMOGP{T, P, D},
    M <: GaussianProcess{T}} <: GaussianProcess{T}
    base::G
    W::Matrix{T}
    λ_pc::Vector{T}
    W_res::Matrix{T}
    pcs::Vector{M}
    varying::Vector{Bool}
    mean_a::T

    function ResidualPCAGP(base::G, W::AbstractMatrix, λ_pc::AbstractVector,
            W_res::AbstractMatrix, pcs::Vector{M}, varying::AbstractVector{Bool},
            mean_a::Real) where {
            T, P, D, G <: _IndependentMOGP{T, P, D}, M <: GaussianProcess{T}}
        K = length(λ_pc)
        size(W) == (D, K) || throw(DimensionMismatch("W must be $(D)×$(K), got $(size(W))"))
        size(W_res, 1) == D || throw(DimensionMismatch("W_res must have $D rows"))
        length(varying) == K || throw(DimensionMismatch("varying must have length $K"))
        length(pcs) in (0, K) || throw(DimensionMismatch("need 0 or $K PC variance models"))
        any(varying) && isempty(pcs) &&
            throw(DimensionMismatch("a varying PC needs one variance model per PC"))
        return new{T, P, D, G, M}(base, Matrix{T}(W), Vector{T}(λ_pc), Matrix{T}(W_res),
            pcs, Vector{Bool}(varying), T(mean_a))
    end
end

indim(::ResidualPCAGP{T, P}) where {T, P} = P
outdim(::ResidualPCAGP{T, P, D}) where {T, P, D} = D

function FiniteMOGP(gp::G, X::AbstractMatrix) where {
        T, P, D, G <: ResidualPCAGP{T, P, D}}
    FiniteMOGP{T, P, D, G}(gp, Matrix{T}(X))
end

(gp::ResidualPCAGP)(X::AbstractMatrix{<:Real}) = FiniteMOGP(gp, X)
(gp::ResidualPCAGP)(x::AbstractVector{<:Real}) = FiniteMOGP(gp, reshape(x, :, 1))
(gp::ResidualPCAGP{T, 1})(x::Real) where {T} = FiniteMOGP(gp, reshape([float(x)], 1, 1))
function (gp::ResidualPCAGP{T, 1})(X::AbstractVector{<:Real}) where {T}
    FiniteMOGP(gp, reshape(float.(X), 1, :))
end

## MO union alias ##
#
# Defined here, after all concrete correlated types. This lets it include them alongside
# the three abstract family types.

"""
    MOGaussianProcess

Union of all multi-output (MO) GP types: the abstract family types
([`AbstractMOHomoscedasticGP`](@ref), [`AbstractMOMLHGP`](@ref), [`AbstractMOImprovedMLHGP`](@ref))
and the coupled types ([`ResidualPCAGP`](@ref), [`ResidualCopulaGP`](@ref)).

```julia
gp isa MOGaussianProcess   # true for any MO GP
```
"""
const MOGaussianProcess = Union{
    AbstractMOHomoscedasticGP, AbstractMOMLHGP, AbstractMOImprovedMLHGP,
    ResidualCopulaGP, ResidualPCAGP
}
