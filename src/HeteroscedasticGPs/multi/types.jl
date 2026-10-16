## FiniteMOGP ##

"""
    FiniteMOGP{T, G}

A multi-output GP `gp` evaluated at a fixed `P×N` matrix of query points `X`, created by
`gp(X)`. Its statistics are `D×N` matrices:

    mean(fgp), var(fgp), std(fgp), rand([rng,] fgp)
"""
struct FiniteMOGP{T <: AbstractFloat, G <: AbstractPredictiveGP{T}}
    gp::G
    X::Matrix{T}    # P×N

    FiniteMOGP{T, G}(gp::G, X::Matrix{T}) where {T, G} = new{T, G}(gp, X)
end

Base.eltype(::FiniteMOGP{T}) where {T} = T
indim(fgp::FiniteMOGP) = indim(fgp.gp)
outdim(fgp::FiniteMOGP) = outdim(fgp.gp)

Random.rand(fgp::FiniteMOGP) = rand(Random.default_rng(), fgp)

## Independent ##

"""
    IndependentMOGP{T, P, G}

Multi-output GP with one independent single-output GP (`models[d]`, a
[`HomoscedasticGP`](@ref) or [`HeteroscedasticGP`](@ref)) per output. Fit one with
`fit(IndependentMOGP, X, Y; noise)`.
"""
struct IndependentMOGP{T <: AbstractFloat, P, G <: AbstractPredictiveGP{T}} <:
       AbstractPredictiveGP{T}
    models::Vector{G}

    function IndependentMOGP(models::Vector{G}) where {T, G <: AbstractPredictiveGP{T}}
        isempty(models) && throw(ArgumentError("IndependentMOGP needs at least one model"))
        P = indim(first(models))
        all(m -> outdim(m) == 1 && indim(m) == P, models) || throw(DimensionMismatch(
            "IndependentMOGP models must be single-output GPs on the same $P inputs"))
        return new{T, P, G}(models)
    end
end

indim(::IndependentMOGP{T, P}) where {T, P} = P
outdim(gp::IndependentMOGP) = length(gp.models)

## ResidualCopula ##

"""
    ResidualCopulaGP{T, P, G, C}

Multi-output GP whose `D` outputs are independent GPs (`base`, an [`IndependentMOGP`](@ref)) with their
observation noise coupled through a copula `copula` [1]. At a query point `x`:

```
y = f(x) + ϵ(x) ⊙ Φ⁻¹(U),   U ~ copula
```

where `f_d` is output `d`'s signal posterior and `ϵ_d²(x)` its noise variance. Marginals
equal those of `base`; only the noise is correlated, so the coupling fades where epistemic
uncertainty dominates. The copula is fit by rank-based pseudo-likelihood [2] to the
leave-one-out standardized residuals of `base` [3].

# Fields
- `base`   : the `IndependentMOGP` giving each output's marginal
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
fit(ResidualCopulaGP, X, Y)                                         # Gaussian copula
fit(ResidualCopulaGP, X, Y; multi = ResidualCopula(family = TCopula))  # tail dependence
```

[1] - A. Sklar. "Fonctions de répartition à n dimensions et leurs marges". Publications de
l'Institut de Statistique de l'Université de Paris 8. 1959.

[2] - C. Genest, K. Ghoudi, and L.-P. Rivest. "A semiparametric estimation procedure of
dependence parameters in multivariate families of distributions". Biometrika 82(3). 1995.

[3] - C. E. Rasmussen and C. K. I. Williams. "Gaussian Processes for Machine Learning",
§5.4.2. MIT Press. 2006.
"""
struct ResidualCopulaGP{T <: AbstractFloat, P, G <: IndependentMOGP{T, P},
    C <: Copulas.Copula} <: AbstractPredictiveGP{T}
    base::G
    copula::C
    R_ns::Matrix{T}
    mean_a::T

    function ResidualCopulaGP(base::G, copula::C, R_ns::AbstractMatrix,
            mean_a::Real) where {T, P, G <: IndependentMOGP{T, P}, C <: Copulas.Copula}
        D = outdim(base)
        length(copula) == D ||
            throw(DimensionMismatch("copula has dimension $(length(copula)), expected $D"))
        size(R_ns) == (D, D) || throw(DimensionMismatch("R_ns must be $(D)×$(D)"))
        return new{T, P, G, C}(base, copula, Matrix{T}(R_ns), T(mean_a))
    end
end

## ResidualPCA (scaled residuals) ##

"""
    ResidualPCAGP{T, P, G, M}

Multi-output GP whose `D` outputs are independent GPs (`base`, an [`IndependentMOGP`](@ref)), with noise
coupled through a Gaussian copula whose correlation varies with the input. At a query
point `x`:

```
y = f(x) + ϵ(x) ⊙ ξ,   ξ ~ N(0, R(x)),   R(x) = cov2cor(W diag(σ²(x)) Wᵀ + W_res W_resᵀ)
```

where `f_d` is output `d`'s signal posterior and `ϵ_d²(x)` its noise variance, so `mean`
and `var` equal `base`'s. `W` is the PCA of `base`'s leave-one-out standardized
residuals [1], the same residuals [`ResidualCopulaGP`](@ref) fits its copula to.
`σ_k²(x)` is the constant principal variance `λ_pc[k]`, unless a variance model of `base`'s
noise family (a moment GP on `|s_k|^v` for `ImprovedMLHGP`, an `MLHGP` `HeteroscedasticGP` on
`s_k` for `MLHGP`) beats it in leave-one-out log score; `varying[k]` records which. With no
varying PC, `R` is the Pearson correlation of the residuals, the Gaussian
`ResidualCopulaGP` up to its rank-based estimator.

# Fields
- `base`    : the `IndependentMOGP` giving each output's marginal
- `W`       : `D×K` retained principal directions (`W'W = I`)
- `λ_pc`    : `K` retained principal variances
- `W_res`   : `D×(D-K)` dropped directions scaled by the square root of their variances
- `pcs`     : per-PC variance models (empty for `Homoscedastic`)
- `varying` : `K` flags, `true` where `pcs[k]` is used instead of `λ_pc[k]`
- `mean_a`  : mean of `1 - H_ii` over the training points; see [`ResidualCopulaGP`](@ref)

# Fit via
```julia
fit(ResidualPCAGP, X, Y)                                   # default noise = ImprovedMLHGP()
fit(ResidualPCAGP, X, Y; multi = ResidualPCA(pratio = 0.95))
```

[1] - C. E. Rasmussen and C. K. I. Williams. "Gaussian Processes for Machine Learning",
§5.4.2. MIT Press. 2006.
"""
struct ResidualPCAGP{T <: AbstractFloat, P, G <: IndependentMOGP{T, P},
    M <: AbstractPredictiveGP{T}} <: AbstractPredictiveGP{T}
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
            T, P, G <: IndependentMOGP{T, P}, M <: AbstractPredictiveGP{T}}
        D = outdim(base)
        K = length(λ_pc)
        size(W) == (D, K) || throw(DimensionMismatch("W must be $(D)×$(K), got $(size(W))"))
        size(W_res, 1) == D || throw(DimensionMismatch("W_res must have $D rows"))
        length(varying) == K || throw(DimensionMismatch("varying must have length $K"))
        length(pcs) in (0, K) || throw(DimensionMismatch("need 0 or $K PC variance models"))
        any(varying) && isempty(pcs) &&
            throw(DimensionMismatch("a varying PC needs one variance model per PC"))
        return new{T, P, G, M}(base, Matrix{T}(W), Vector{T}(λ_pc), Matrix{T}(W_res),
            pcs, Vector{Bool}(varying), T(mean_a))
    end
end

indim(::Union{ResidualCopulaGP{T, P}, ResidualPCAGP{T, P}}) where {T, P} = P
outdim(gp::Union{ResidualCopulaGP, ResidualPCAGP}) = outdim(gp.base)

## Shared multi-output interface ##

const _MultiOutputGP = Union{IndependentMOGP, ResidualCopulaGP, ResidualPCAGP}
const _MultiOutputGP1{T} = Union{
    IndependentMOGP{T, 1}, ResidualCopulaGP{T, 1}, ResidualPCAGP{T, 1}}

function FiniteMOGP(gp::_MultiOutputGP, X::AbstractMatrix)
    FiniteMOGP{eltype(gp), typeof(gp)}(gp, Matrix{eltype(gp)}(X))
end

(gp::_MultiOutputGP)(X::AbstractMatrix{<:Real}) = FiniteMOGP(gp, X)
# Single-point vector → reshape to P×1 for propagator sampling compatibility.
(gp::_MultiOutputGP)(x::AbstractVector{<:Real}) = FiniteMOGP(gp, reshape(x, :, 1))

# P=1 convenience: scalar → N=1 FiniteMOGP. Plain Vector → N-point FiniteMOGP.
# These shadow the generic AbstractVector method above for P=1 types.
(gp::_MultiOutputGP1)(x::Real) = FiniteMOGP(gp, reshape([float(x)], 1, 1))
(gp::_MultiOutputGP1)(X::AbstractVector{<:Real}) = FiniteMOGP(gp, reshape(float.(X), 1, :))
