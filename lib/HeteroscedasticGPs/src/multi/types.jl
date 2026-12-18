## FiniteMOGP ##

"""
    FiniteMOGP{T, G}

A multi-output GP `gp` at `N` query points `x`, created by `gp(x)`. `x` is a vector of
points, as in AbstractGPs (`ColVecs(M)`, `RowVecs(M)`, a vector of vectors, or a vector of
reals for `P = 1`); one point `z` is `gp([z])`. Its statistics are `D×N` matrices, one
column per point:

    mean(fgp), var(fgp), std(fgp), mean_and_var(fgp), mean_and_std(fgp), rand([rng,] fgp)

`marginals(fgp)` gives the `D`-variate law at each point; see [`marginals`](@ref
AbstractGPs.marginals(::FiniteMOGP)).

The outputs at one point are one element of `x`, so its law is `D`-variate. This differs
from KernelFunctions' `MOInput`, where each (point, output) pair is its own element.

As in AbstractGPs' `FiniteGP`, `x` is not copied when its matrix is already a `Matrix{T}`:
changing that matrix later changes the statistics of `fgp`.
"""
struct FiniteMOGP{T <: AbstractFloat, G <: AbstractPredictiveGP{T}, X <: ColVecs{T}}
    gp::G
    x::X    # N points of length P

    function FiniteMOGP(gp::G, x::AbstractVector) where {T, G <: AbstractPredictiveGP{T}}
        X = _to_colmajor(x)
        size(X, 1) == size(gp, 1) || throw(DimensionMismatch(
            "the GP takes points of length $(size(gp, 1)), got $(size(X, 1)); one point " *
            "`z` is `gp([z])`"))
        xc = ColVecs(X isa Matrix{T} ? X : Matrix{T}(X))
        return new{T, G, typeof(xc)}(gp, xc)
    end
end

Base.eltype(::FiniteMOGP{T}) where {T} = T

Random.rand(fgp::FiniteMOGP) = rand(Random.default_rng(), fgp)

## Independent ##

"""
    IndependentMOGP{T, P, G}

Multi-output GP with one independent single-output GP (`models[d]`, a
[`HomoscedasticGP`](@ref) or [`HeteroscedasticGP`](@ref)) per output. Fit one with
`fit(Independent(; noise), X, Y)`.
"""
struct IndependentMOGP{T <: AbstractFloat, P, G <: AbstractPredictiveGP{T}} <:
       AbstractPredictiveGP{T}
    models::Vector{G}

    function IndependentMOGP(models::Vector{G}) where {T, G <: AbstractPredictiveGP{T}}
        isempty(models) && throw(ArgumentError("IndependentMOGP needs at least one model"))
        P = size(first(models), 1)
        all(m -> size(m) == (P, 1), models) || throw(DimensionMismatch(
            "IndependentMOGP models must be single-output GPs on the same $P inputs"))
        return new{T, P, G}(models)
    end
end

Base.size(gp::IndependentMOGP{T, P}) where {T, P} = (P, length(gp.models))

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
  `GaussianCopula`), used by `cov` of the point laws from `marginals`
- `mean_a` : mean of `1 - H_ii` over the training points (hat-matrix diagonal); near 0 means
  the signal GPs interpolate and the noise dependence is weakly identified

!!! note
    Residuals at points whose hat value exceeds `default_loo_hat_max` are dropped before
    the dependence is fit. If no more than `D` points remain, all points are used and a
    warning is emitted; the near-interpolated points then shrink the fitted dependence
    toward independence. [`ResidualPCAGP`](@ref) uses the same residuals.

# Fit via
```julia
fit(ResidualCopula(), X, Y)                          # Gaussian copula
fit(ResidualCopula(; family = TCopula), X, Y)        # tail dependence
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
        D = size(base, 2)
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
fit(ResidualPCA(), X, Y)                    # default noise = ImprovedMLHGP()
fit(ResidualPCA(; pratio = 0.95), X, Y)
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
        D = size(base, 2)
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

Base.size(gp::Union{ResidualCopulaGP, ResidualPCAGP}) = size(gp.base)

## Shared multi-output interface ##

const _MultiOutputGP = Union{IndependentMOGP, ResidualCopulaGP, ResidualPCAGP}

(gp::_MultiOutputGP)(x::AbstractVector) = FiniteMOGP(gp, x)
