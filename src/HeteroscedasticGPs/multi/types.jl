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

Concrete subtypes: [`IndependentMLHGP`](@ref), [`ResidualPCAMLHGP`](@ref).
"""
abstract type AbstractMOMLHGP{T <: AbstractFloat, P, D} <: AbstractMLHGP{T} end

indim(::AbstractMOMLHGP{T, P}) where {T, P} = P
outdim(::AbstractMOMLHGP{T, P, D}) where {T, P, D} = D

"""
    AbstractMOImprovedMLHGP{T, P, D}

Abstract supertype for multi-output AbstractImprovedMLHGP predictors. `T` = float type,
`P` = input dimension, `D` = number of outputs.

Concrete subtypes: [`IndependentImprovedMLHGP`](@ref), [`ResidualPCAImprovedMLHGP`](@ref),
[`DualPCAImprovedMLHGP`](@ref).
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

## ResidualPCA ##
#
# Direct multivariate generalization of IMLHGP (Zhang & Ni 2020).
# PCA applies ONLY to the (LOO-corrected) signal residuals R = Ỹ − μ̂(X), not to the raw
# data. This gives a loading W whose contamination is bounded by the signal GP's own
# fitting error, not by the raw signal covariance. Naive PCA on the raw outputs Y gives
# the wrong W from mixed signal+noise; this approach avoids that failure. See the
# derivation in docs/src/correlated_heteroscedastic_derivation.md §1.

"""
    ResidualPCAImprovedMLHGP{T, P, D}

Correlated heteroscedastic MO GP. It applies the Improved AbstractMLHGP noise-estimation
algorithm (Zhang & Ni 2020) to multivariate data. It does this by performing PCA on the
**residuals** (not on the raw data). This decouples the noise structure from signal variance.

The noise covariance at any query x is:
`Σ(x) = diag(σ) [W diag(σ²_z(x)) Wᵀ + diag(λ_res) + diag(epistemic)] diag(σ)`

where W (D×K) are the noise principal directions, σ²_{z,k}(x) are the input-dependent
noise variances per PC (from K noise-moment GPs), and epistemic is the signal posterior
variance. The result is PSD by construction. No eigenvalue flooring is needed.

# Fields (all noise quantities in *standardized* output space)
- `std`   : `ZScoreTransform` fitted row-wise on Y (`scale=σ_d`, `mean=μ_d`)
- `W`     : D×K retained noise PCA loadings (`W'W = I_K`)
- `λ_pc`  : K retained noise eigenvalues
- `λ_res` : D per-output residual noise variances (from discarded PCs)
- `signal` : D refitted `SOHomoscedasticGP`s (heteroscedastic posterior via `build_het_post`)
- `noise` : K noise moment `SOHomoscedasticGP`s (fit on `|z_k|^v`)
- `v`     : absolute moment order (`v=2` matches conditional variance; `v=1` more robust)

# Fit via
```julia
fit(GaussianProcess, X, Y; corr=ResidualPCA(scale=false))                # default noise=ImprovedMLHGP()
fit(GaussianProcess, X, Y; corr=ResidualPCA(scale=false, pratio=0.95))   # retain 95% noise variance
```

# Limitations
- W is fixed (from the LOO-corrected residual covariance). It cannot represent rotating
  noise principal axes. It is exactly correct for factor-structured noise (fixed
  directions, varying magnitudes).
- Signal GPs are independent per output. Shared signal components leak into the residuals
  and inflate the noise PCA. See the derivation doc §1 for details.
"""
struct ResidualPCAImprovedMLHGP{T <: AbstractFloat, P, D} <: AbstractHeteroscedasticGP{T}
    std::ZScoreTransform{T, Vector{T}}         # row-wise ZScore of Y
    W::Matrix{T}                                # D×K noise PCA loadings
    λ_pc::Vector{T}                             # K retained noise eigenvalues
    λ_res::Vector{T}                            # D per-output residual noise variances
    signal::Vector{SOHomoscedasticGP{T, P}}    # D refitted signal GPs (het noise)
    noise::Vector{SOHomoscedasticGP{T, P}}    # K noise moment GPs
    v::Int                                       # absolute moment order

    function ResidualPCAImprovedMLHGP{T, P, D}(
            std::ZScoreTransform{T, Vector{T}},
            W::Matrix{T},
            λ_pc::Vector{T},
            λ_res::Vector{T},
            signal::Vector{SOHomoscedasticGP{T, P}},
            noise::Vector{SOHomoscedasticGP{T, P}},
            v::Int
    ) where {T, P, D}
        K = length(noise)
        size(W) == (D, K) || throw(DimensionMismatch("W must be $(D)×$(K), got $(size(W))"))
        length(λ_pc) == K || throw(DimensionMismatch("λ_pc must have length $K"))
        length(λ_res) == D || throw(DimensionMismatch("λ_res must have length $D"))
        length(signal) == D || throw(DimensionMismatch("need $D signal GPs"))
        v > 0 || throw(ArgumentError("moment order v must be positive, got $v"))
        return new{T, P, D}(std, W, λ_pc, λ_res, signal, noise, v)
    end
end

function ResidualPCAImprovedMLHGP(
        std::ZScoreTransform{T, Vector{T}},
        W::Matrix{T},
        λ_pc::Vector{T},
        λ_res::Vector{T},
        signal::Vector{SOHomoscedasticGP{T, P}},
        noise::Vector{SOHomoscedasticGP{T, P}},
        v::Int
) where {T, P}
    D = size(W, 1)
    ResidualPCAImprovedMLHGP{T, P, D}(std, W, λ_pc, λ_res, signal, noise, v)
end

indim(::ResidualPCAImprovedMLHGP{T, P}) where {T, P} = P
outdim(::ResidualPCAImprovedMLHGP{T, P, D}) where {T, P, D} = D

function FiniteMOGP(gp::G, X::AbstractMatrix) where {
        T, P, D, G <: ResidualPCAImprovedMLHGP{T, P, D}}
    FiniteMOGP{T, P, D, G}(gp, Matrix{T}(X))
end

(gp::ResidualPCAImprovedMLHGP)(X::AbstractMatrix{<:Real}) = FiniteMOGP(gp, X)
(gp::ResidualPCAImprovedMLHGP)(x::AbstractVector{<:Real}) = FiniteMOGP(gp, reshape(x, :, 1))
function (gp::ResidualPCAImprovedMLHGP{T, 1})(x::Real) where {T}
    FiniteMOGP(gp, reshape([float(x)], 1, 1))
end
function (gp::ResidualPCAImprovedMLHGP{T, 1})(X::AbstractVector{<:Real}) where {T}
    FiniteMOGP(gp, reshape(float.(X), 1, :))
end

"""
    ResidualPCAMLHGP{T, P, D}

Correlated heteroscedastic MO GP. It uses the iterative AbstractMLHGP (Kersting et al. 2007)
for per-PC noise estimation. It uses the same Residual-PCA architecture as
[`ResidualPCAImprovedMLHGP`](@ref).

The noise covariance at any query x is (same formula as the IMLHGP variant):
`Σ(x) = diag(σ) [W diag(σ²_z(x)) Wᵀ + diag(λ_res) + diag(epistemic)] diag(σ)`

The difference from [`ResidualPCAImprovedMLHGP`](@ref) is how σ²_z is estimated.
Here it uses the AbstractMLHGP EM loop applied to each PC residual series.

# Fields
- `std`   : `ZScoreTransform` fitted row-wise on Y
- `W`     : D×K retained noise PCA loadings
- `λ_pc`  : K retained noise eigenvalues
- `λ_res` : D per-output residual noise variances
- `signal` : D refitted `SOHomoscedasticGP`s (het noise via `build_het_post`)
- `noise` : K `SOMLHGP`s — AbstractMLHGP fit on each PC residual series
  (`.noise[k].noise` = AbstractHomoscedasticGP on log(g²_k), used for test-time prediction)

# Fit via
```julia
fit(GaussianProcess, X, Y; corr=ResidualPCA(scale=false), noise=MLHGP())
fit(GaussianProcess, X, Y; corr=ResidualPCA(scale=false), noise=MLHGP(max_iter=30, tol=1e-5))
```
"""
struct ResidualPCAMLHGP{T <: AbstractFloat, P, D} <: AbstractHeteroscedasticGP{T}
    std::ZScoreTransform{T, Vector{T}}
    W::Matrix{T}                                # D×K noise PCA loadings
    λ_pc::Vector{T}                             # K retained noise eigenvalues
    λ_res::Vector{T}                            # D per-output residual noise variances
    signal::Vector{SOHomoscedasticGP{T, P}}    # D refitted output signal GPs
    noise::Vector{SOMLHGP{T, P}}              # K AbstractMLHGP objects (G1_k + G2_k per PC)

    function ResidualPCAMLHGP{T, P, D}(
            std::ZScoreTransform{T, Vector{T}},
            W::Matrix{T},
            λ_pc::Vector{T},
            λ_res::Vector{T},
            signal::Vector{SOHomoscedasticGP{T, P}},
            noise::Vector{SOMLHGP{T, P}}
    ) where {T, P, D}
        K = length(noise)
        size(W) == (D, K) || throw(DimensionMismatch("W must be $(D)×$(K), got $(size(W))"))
        length(λ_pc) == K || throw(DimensionMismatch("λ_pc must have length $K"))
        length(λ_res) == D || throw(DimensionMismatch("λ_res must have length $D"))
        length(signal) == D || throw(DimensionMismatch("need $D signal GPs"))
        return new{T, P, D}(std, W, λ_pc, λ_res, signal, noise)
    end
end

function ResidualPCAMLHGP(
        std::ZScoreTransform{T, Vector{T}},
        W::Matrix{T},
        λ_pc::Vector{T},
        λ_res::Vector{T},
        signal::Vector{SOHomoscedasticGP{T, P}},
        noise::Vector{SOMLHGP{T, P}}
) where {T, P}
    D = size(W, 1)
    ResidualPCAMLHGP{T, P, D}(std, W, λ_pc, λ_res, signal, noise)
end

indim(::ResidualPCAMLHGP{T, P}) where {T, P} = P
outdim(::ResidualPCAMLHGP{T, P, D}) where {T, P, D} = D

function FiniteMOGP(gp::G, X::AbstractMatrix) where {
        T, P, D, G <: ResidualPCAMLHGP{T, P, D}}
    FiniteMOGP{T, P, D, G}(gp, Matrix{T}(X))
end

(gp::ResidualPCAMLHGP)(X::AbstractMatrix{<:Real}) = FiniteMOGP(gp, X)
(gp::ResidualPCAMLHGP)(x::AbstractVector{<:Real}) = FiniteMOGP(gp, reshape(x, :, 1))
(gp::ResidualPCAMLHGP{T, 1})(x::Real) where {T} = FiniteMOGP(gp, reshape([float(x)], 1, 1))
function (gp::ResidualPCAMLHGP{T, 1})(X::AbstractVector{<:Real}) where {T}
    FiniteMOGP(gp, reshape(float.(X), 1, :))
end

"""
    ResidualPCAHomoscedasticGP{T, P, D}

Correlated **homoscedastic** MO GP. Residual PCA captures cross-output noise correlation.
The per-output noise magnitude stays constant across inputs. This is the simplest member
of the Residual-PCA family — the per-PC noise variance is the PCA eigenvalue `λ_pc[k]`.

Predictive covariance at x (de-standardized):
```
Σ(x) = diag(σ) [W diag(λ_pc) Wᵀ + diag(λ_res) + diag(epistemic(x))] diag(σ)
```
The noise part is input-independent. Only `epistemic(x)` varies with x.

# Fields
- `std`   : `ZScoreTransform` fitted row-wise on Y
- `W`     : D×K noise PCA loadings (`W'W = I_K`)
- `λ_pc`  : K retained noise eigenvalues = constant per-PC noise variances
- `λ_res` : D per-output residual noise variances (from discarded PCs)
- `signal` : D refitted `SOHomoscedasticGP`s (constant scalar noise `[Σ̂_R]_dd`)

# Fit via
```julia
fit(GaussianProcess, X, Y; corr=ResidualPCA(scale=false), noise=Homoscedastic())
```
"""
struct ResidualPCAHomoscedasticGP{T <: AbstractFloat, P, D} <: AbstractHomoscedasticGP{T}
    std::ZScoreTransform{T, Vector{T}}
    W::Matrix{T}                             # D×K noise PCA loadings
    λ_pc::Vector{T}                          # K constant per-PC noise variances
    λ_res::Vector{T}                         # D per-output residual noise variances
    signal::Vector{SOHomoscedasticGP{T, P}}  # D refitted signal GPs (constant noise)

    function ResidualPCAHomoscedasticGP{T, P, D}(
            std::ZScoreTransform{T, Vector{T}},
            W::Matrix{T},
            λ_pc::Vector{T},
            λ_res::Vector{T},
            signal::Vector{SOHomoscedasticGP{T, P}}
    ) where {T, P, D}
        K = length(λ_pc)
        size(W) == (D, K) || throw(DimensionMismatch("W must be $(D)×$(K), got $(size(W))"))
        length(λ_res) == D || throw(DimensionMismatch("λ_res must have length $D"))
        length(signal) == D || throw(DimensionMismatch("need $D signal GPs"))
        return new{T, P, D}(std, W, λ_pc, λ_res, signal)
    end
end

function ResidualPCAHomoscedasticGP(
        std::ZScoreTransform{T, Vector{T}},
        W::Matrix{T},
        λ_pc::Vector{T},
        λ_res::Vector{T},
        signal::Vector{SOHomoscedasticGP{T, P}}
) where {T, P}
    D = size(W, 1)
    ResidualPCAHomoscedasticGP{T, P, D}(std, W, λ_pc, λ_res, signal)
end

indim(::ResidualPCAHomoscedasticGP{T, P}) where {T, P} = P
outdim(::ResidualPCAHomoscedasticGP{T, P, D}) where {T, P, D} = D

function FiniteMOGP(gp::G, X::AbstractMatrix) where {
        T, P, D, G <: ResidualPCAHomoscedasticGP{T, P, D}}
    FiniteMOGP{T, P, D, G}(gp, Matrix{T}(X))
end

(gp::ResidualPCAHomoscedasticGP)(X::AbstractMatrix{<:Real}) = FiniteMOGP(gp, X)
function (gp::ResidualPCAHomoscedasticGP)(x::AbstractVector{<:Real})
    FiniteMOGP(gp, reshape(x, :, 1))
end
function (gp::ResidualPCAHomoscedasticGP{T, 1})(x::Real) where {T}
    FiniteMOGP(gp, reshape([float(x)], 1, 1))
end
function (gp::ResidualPCAHomoscedasticGP{T, 1})(X::AbstractVector{<:Real}) where {T}
    FiniteMOGP(gp, reshape(float.(X), 1, :))
end

## DualPCA ##
#
# Extends the Residual-PCA architecture. It learns correlations in the SIGNAL
# separately from noise. It uses two PCA decompositions: V (D×K_f) is the signal
# basis (PCA on smoothed posterior means F̄, not raw Y), and W (D×K_ϵ) is the
# noise basis (PCA on residuals R, same as ResidualPCA).

"""
    DualPCAImprovedMLHGP{T, P, D}

Correlated heteroscedastic MO GP with separate signal and noise basis decompositions.
Extends [`ResidualPCAImprovedMLHGP`](@ref). It learns signal correlations via a second PCA
on the smoothed posterior means F̄. This separates signal directions from noise directions.

Two PCA decompositions:
- **V** (D×K_f): signal basis from PCA of smoothed F̄ (noise-immune)
- **W** (D×K_ϵ): noise basis from PCA of residuals R

Total predictive covariance at x (de-standardized):
```
Σ(x) = diag(σ) [V diag(σ²_epist(x)) Vᵀ + W diag(σ²_z(x)) Wᵀ + diag(λ_res)] diag(σ)
```
The result is PSD by construction. σ²_epist is clamped to ≥ 0.

# Fields (noise/signal quantities in *standardized* space)
- `std`   : `ZScoreTransform` fitted row-wise on Y
- `V`     : D×K_f signal PCA loadings (signal basis; `V'V = I_{K_f}`)
- `W`     : D×K_ϵ noise PCA loadings (noise basis; `W'W = I_{K_ϵ}`)
- `λ_f`   : K_f retained signal eigenvalues
- `λ_ϵ`   : K_ϵ retained noise eigenvalues
- `λ_res` : D per-output residual noise variances (from truncated noise PCs)
- `signal` : K_f refitted latent signal `SOHomoscedasticGP`s (het noise via `build_het_post`)
- `noise` : K_ϵ noise moment `SOHomoscedasticGP`s (fit on `|Z[k,:]|^v`)
- `v`     : absolute moment order

# Fit via
```julia
fit(GaussianProcess, X, Y; corr=DualPCA())         # explicit
fit(GaussianProcess, X, Y; corr=true)               # corr=true → DualPCA default
fit(GaussianProcess, X, Y; corr=DualPCA(pratio_signal=0.9, pratio_noise=0.95))
```

# Limitations
- V and W are fixed. They cannot represent rotating correlation structures.
- The epistemic covariance has rank K_f. Uncertainty is limited to K_f retained signal
  directions.
- This needs more GP fits than ResidualPCA when K_f ≈ D (D + 2K_f + K_ϵ vs 2D + K_ϵ).
"""
struct DualPCAImprovedMLHGP{T <: AbstractFloat, P, D} <: AbstractHeteroscedasticGP{T}
    std::ZScoreTransform{T, Vector{T}}
    V::Matrix{T}      # D×K_f signal PCA loadings
    W::Matrix{T}      # D×K_ϵ noise PCA loadings
    λ_f::Vector{T}    # K_f retained signal eigenvalues
    λ_ϵ::Vector{T}    # K_ϵ retained noise eigenvalues
    λ_res::Vector{T}  # D per-output residual noise variances
    signal::Vector{SOHomoscedasticGP{T, P}}  # K_f refitted latent signal GPs
    noise::Vector{SOHomoscedasticGP{T, P}}  # K_ϵ noise moment GPs

    v::Int            # absolute moment order

    function DualPCAImprovedMLHGP{T, P, D}(
            std::ZScoreTransform{T, Vector{T}},
            V::Matrix{T},
            W::Matrix{T},
            λ_f::Vector{T},
            λ_ϵ::Vector{T},
            λ_res::Vector{T},
            signal::Vector{SOHomoscedasticGP{T, P}},
            noise::Vector{SOHomoscedasticGP{T, P}},
            v::Int
    ) where {T, P, D}
        K_f = length(signal)
        K_ϵ = length(noise)
        size(V) == (D, K_f) ||
            throw(DimensionMismatch("V must be $(D)×$(K_f), got $(size(V))"))
        size(W) == (D, K_ϵ) ||
            throw(DimensionMismatch("W must be $(D)×$(K_ϵ), got $(size(W))"))
        length(λ_f) == K_f || throw(DimensionMismatch("λ_f must have length $K_f"))
        length(λ_ϵ) == K_ϵ || throw(DimensionMismatch("λ_ϵ must have length $K_ϵ"))
        length(λ_res) == D || throw(DimensionMismatch("λ_res must have length $D"))
        v > 0 || throw(ArgumentError("moment order v must be positive, got $v"))
        return new{T, P, D}(std, V, W, λ_f, λ_ϵ, λ_res, signal, noise, v)
    end
end

function DualPCAImprovedMLHGP(
        std::ZScoreTransform{T, Vector{T}},
        V::Matrix{T},
        W::Matrix{T},
        λ_f::Vector{T},
        λ_ϵ::Vector{T},
        λ_res::Vector{T},
        signal::Vector{SOHomoscedasticGP{T, P}},
        noise::Vector{SOHomoscedasticGP{T, P}},
        v::Int
) where {T, P}
    D = size(V, 1)
    DualPCAImprovedMLHGP{T, P, D}(std, V, W, λ_f, λ_ϵ, λ_res, signal, noise, v)
end

indim(::DualPCAImprovedMLHGP{T, P}) where {T, P} = P
outdim(::DualPCAImprovedMLHGP{T, P, D}) where {T, P, D} = D

function FiniteMOGP(gp::G, X::AbstractMatrix) where {
        T, P, D, G <: DualPCAImprovedMLHGP{T, P, D}}
    FiniteMOGP{T, P, D, G}(gp, Matrix{T}(X))
end

(gp::DualPCAImprovedMLHGP)(X::AbstractMatrix{<:Real}) = FiniteMOGP(gp, X)
(gp::DualPCAImprovedMLHGP)(x::AbstractVector{<:Real}) = FiniteMOGP(gp, reshape(x, :, 1))
function (gp::DualPCAImprovedMLHGP{T, 1})(x::Real) where {T}
    FiniteMOGP(gp, reshape([float(x)], 1, 1))
end
function (gp::DualPCAImprovedMLHGP{T, 1})(X::AbstractVector{<:Real}) where {T}
    FiniteMOGP(gp, reshape(float.(X), 1, :))
end

"""
    DualPCAMLHGP{T, P, D}

Correlated heteroscedastic MO GP with separate signal/noise bases, like
[`DualPCAImprovedMLHGP`](@ref). Per-PC noise is inferred by the iterative AbstractMLHGP EM
loop (Kersting et al. 2007) instead of the one-pass improved-AbstractMLHGP moment estimator.

Total predictive covariance at x (de-standardized):
```
Σ(x) = diag(σ) [V diag(σ²_epist(x)) Vᵀ + W diag(σ²_z(x)) Wᵀ + diag(λ_res)] diag(σ)
```
where σ²_z is read from each PC's log-variance GP: `σ²_z,k(x) = max(0, exp(mean(noise[k].noise.ρ(x))))`.

# Fields
- `std`   : `ZScoreTransform` fitted row-wise on Y
- `V`     : D×K_f signal PCA loadings (signal basis)
- `W`     : D×K_ϵ noise PCA loadings (noise basis)
- `λ_f`   : K_f retained signal eigenvalues
- `λ_ϵ`   : K_ϵ retained noise eigenvalues
- `λ_res` : D per-output residual noise variances
- `signal` : K_f refitted latent signal `SOHomoscedasticGP`s (het noise via `build_het_post`)
- `noise` : K_ϵ `SOMLHGP`s — AbstractMLHGP fit on each PC residual series

# Fit via
```julia
fit(GaussianProcess, X, Y; corr=DualPCA(), noise=MLHGP())
```
"""
struct DualPCAMLHGP{T <: AbstractFloat, P, D} <: AbstractHeteroscedasticGP{T}
    std::ZScoreTransform{T, Vector{T}}
    V::Matrix{T}      # D×K_f signal PCA loadings
    W::Matrix{T}      # D×K_ϵ noise PCA loadings
    λ_f::Vector{T}    # K_f retained signal eigenvalues
    λ_ϵ::Vector{T}    # K_ϵ retained noise eigenvalues
    λ_res::Vector{T}  # D per-output residual noise variances
    signal::Vector{SOHomoscedasticGP{T, P}}  # K_f refitted latent signal GPs
    noise::Vector{SOMLHGP{T, P}}            # K_ϵ AbstractMLHGP noise objects

    function DualPCAMLHGP{T, P, D}(
            std::ZScoreTransform{T, Vector{T}},
            V::Matrix{T},
            W::Matrix{T},
            λ_f::Vector{T},
            λ_ϵ::Vector{T},
            λ_res::Vector{T},
            signal::Vector{SOHomoscedasticGP{T, P}},
            noise::Vector{SOMLHGP{T, P}}
    ) where {T, P, D}
        K_f = length(signal)
        K_ϵ = length(noise)
        size(V) == (D, K_f) ||
            throw(DimensionMismatch("V must be $(D)×$(K_f), got $(size(V))"))
        size(W) == (D, K_ϵ) ||
            throw(DimensionMismatch("W must be $(D)×$(K_ϵ), got $(size(W))"))
        length(λ_f) == K_f || throw(DimensionMismatch("λ_f must have length $K_f"))
        length(λ_ϵ) == K_ϵ || throw(DimensionMismatch("λ_ϵ must have length $K_ϵ"))
        length(λ_res) == D || throw(DimensionMismatch("λ_res must have length $D"))
        return new{T, P, D}(std, V, W, λ_f, λ_ϵ, λ_res, signal, noise)
    end
end

function DualPCAMLHGP(
        std::ZScoreTransform{T, Vector{T}},
        V::Matrix{T},
        W::Matrix{T},
        λ_f::Vector{T},
        λ_ϵ::Vector{T},
        λ_res::Vector{T},
        signal::Vector{SOHomoscedasticGP{T, P}},
        noise::Vector{SOMLHGP{T, P}}
) where {T, P}
    D = size(V, 1)
    DualPCAMLHGP{T, P, D}(std, V, W, λ_f, λ_ϵ, λ_res, signal, noise)
end

indim(::DualPCAMLHGP{T, P}) where {T, P} = P
outdim(::DualPCAMLHGP{T, P, D}) where {T, P, D} = D

function FiniteMOGP(gp::G, X::AbstractMatrix) where {T, P, D, G <: DualPCAMLHGP{T, P, D}}
    FiniteMOGP{T, P, D, G}(gp, Matrix{T}(X))
end

(gp::DualPCAMLHGP)(X::AbstractMatrix{<:Real}) = FiniteMOGP(gp, X)
(gp::DualPCAMLHGP)(x::AbstractVector{<:Real}) = FiniteMOGP(gp, reshape(x, :, 1))
(gp::DualPCAMLHGP{T, 1})(x::Real) where {T} = FiniteMOGP(gp, reshape([float(x)], 1, 1))
function (gp::DualPCAMLHGP{T, 1})(X::AbstractVector{<:Real}) where {T}
    FiniteMOGP(gp, reshape(float.(X), 1, :))
end

"""
    DualPCAHomoscedasticGP{T, P, D}

Correlated **homoscedastic** MO GP with separate signal (V) and noise (W) bases. It combines
DualPCA signal compression with a constant, input-independent, correlated noise model.
The per-PC variances are the noise eigenvalues `λ_ϵ`.

Predictive covariance at x (de-standardized):
```
Σ(x) = diag(σ) [V diag(σ²_epist(x)) Vᵀ + W diag(λ_ϵ) Wᵀ + diag(λ_res)] diag(σ)
```

# Fields
- `std`   : `ZScoreTransform` fitted row-wise on Y
- `V`     : D×K_f signal PCA loadings (signal basis)
- `W`     : D×K_ϵ noise PCA loadings (noise basis)
- `λ_f`   : K_f retained signal eigenvalues
- `λ_ϵ`   : K_ϵ constant per-PC noise variances
- `λ_res` : D per-output residual noise variances
- `signal` : K_f refitted latent signal `SOHomoscedasticGP`s (constant scalar noise)

# Fit via
```julia
fit(GaussianProcess, X, Y; corr=DualPCA(), noise=Homoscedastic())
```
"""
struct DualPCAHomoscedasticGP{T <: AbstractFloat, P, D} <: AbstractHomoscedasticGP{T}
    std::ZScoreTransform{T, Vector{T}}
    V::Matrix{T}      # D×K_f signal PCA loadings
    W::Matrix{T}      # D×K_ϵ noise PCA loadings
    λ_f::Vector{T}    # K_f retained signal eigenvalues
    λ_ϵ::Vector{T}    # K_ϵ constant per-PC noise variances
    λ_res::Vector{T}  # D per-output residual noise variances
    signal::Vector{SOHomoscedasticGP{T, P}}  # K_f refitted latent signal GPs (constant noise)

    function DualPCAHomoscedasticGP{T, P, D}(
            std::ZScoreTransform{T, Vector{T}},
            V::Matrix{T},
            W::Matrix{T},
            λ_f::Vector{T},
            λ_ϵ::Vector{T},
            λ_res::Vector{T},
            signal::Vector{SOHomoscedasticGP{T, P}}
    ) where {T, P, D}
        K_f = length(signal)
        K_ϵ = length(λ_ϵ)
        size(V) == (D, K_f) ||
            throw(DimensionMismatch("V must be $(D)×$(K_f), got $(size(V))"))
        size(W) == (D, K_ϵ) ||
            throw(DimensionMismatch("W must be $(D)×$(K_ϵ), got $(size(W))"))
        length(λ_f) == K_f || throw(DimensionMismatch("λ_f must have length $K_f"))
        length(λ_res) == D || throw(DimensionMismatch("λ_res must have length $D"))
        return new{T, P, D}(std, V, W, λ_f, λ_ϵ, λ_res, signal)
    end
end

function DualPCAHomoscedasticGP(
        std::ZScoreTransform{T, Vector{T}},
        V::Matrix{T},
        W::Matrix{T},
        λ_f::Vector{T},
        λ_ϵ::Vector{T},
        λ_res::Vector{T},
        signal::Vector{SOHomoscedasticGP{T, P}}
) where {T, P}
    D = size(V, 1)
    DualPCAHomoscedasticGP{T, P, D}(std, V, W, λ_f, λ_ϵ, λ_res, signal)
end

indim(::DualPCAHomoscedasticGP{T, P}) where {T, P} = P
outdim(::DualPCAHomoscedasticGP{T, P, D}) where {T, P, D} = D

function FiniteMOGP(gp::G, X::AbstractMatrix) where {
        T, P, D, G <: DualPCAHomoscedasticGP{T, P, D}}
    FiniteMOGP{T, P, D, G}(gp, Matrix{T}(X))
end

(gp::DualPCAHomoscedasticGP)(X::AbstractMatrix{<:Real}) = FiniteMOGP(gp, X)
(gp::DualPCAHomoscedasticGP)(x::AbstractVector{<:Real}) = FiniteMOGP(gp, reshape(x, :, 1))
function (gp::DualPCAHomoscedasticGP{T, 1})(x::Real) where {T}
    FiniteMOGP(gp, reshape([float(x)], 1, 1))
end
function (gp::DualPCAHomoscedasticGP{T, 1})(X::AbstractVector{<:Real}) where {T}
    FiniteMOGP(gp, reshape(float.(X), 1, :))
end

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

# Fit via
```julia
fit(GaussianProcess, X, Y; corr=ResidualCopula())                  # Gaussian copula
fit(GaussianProcess, X, Y; corr=ResidualCopula(family=TCopula))    # tail dependence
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
shocks that share fixed principal directions `W` of input-dependent size. At a query point `x`:

```
y = f(x) + ϵ(x) ⊙ (W s(x) + W_res r),   s_k(x) ~ N(0, σ_k²(x)),   r ~ N(0, I)
```

where `f_d` is output `d`'s signal posterior and `ϵ_d²(x)` its noise variance. `W` is the
PCA of `base`'s leave-one-out standardized residuals [1], the same residuals
[`ResidualCopulaGP`](@ref) fits its copula to. `σ_k²(x)` follows the noise model of `base`:
constant `λ_pc[k]` (`Homoscedastic`), a moment GP on `|s_k|^v` (`ImprovedMLHGP`), or an
`SOMLHGP` on `s_k` (`MLHGP`). `var` differs from `base`'s, since `σ_k²(x)` also sets the
per-output noise size.

# Fields
- `base`   : the `Independent*` GP giving each output's signal and noise scale `ϵ(x)`
- `W`      : `D×K` retained principal directions (`W'W = I`)
- `λ_pc`   : `K` retained principal variances
- `W_res`  : `D×(D-K)` dropped directions scaled by the square root of their variances
- `pcs`    : per-PC variance models (empty for `Homoscedastic`)
- `mean_a` : mean of `1 - H_ii` over the training points; see [`ResidualCopulaGP`](@ref)

# Fit via
```julia
fit(GaussianProcess, X, Y; corr=ResidualPCA())               # default noise=ImprovedMLHGP()
fit(GaussianProcess, X, Y; corr=ResidualPCA(pratio=0.95))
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
    mean_a::T

    function ResidualPCAGP(base::G, W::AbstractMatrix, λ_pc::AbstractVector,
            W_res::AbstractMatrix, pcs::Vector{M},
            mean_a::Real) where {
            T, P, D, G <: _IndependentMOGP{T, P, D}, M <: GaussianProcess{T}}
        K = length(λ_pc)
        size(W) == (D, K) || throw(DimensionMismatch("W must be $(D)×$(K), got $(size(W))"))
        size(W_res, 1) == D || throw(DimensionMismatch("W_res must have $D rows"))
        length(pcs) in (0, K) || throw(DimensionMismatch("need 0 or $K PC variance models"))
        return new{T, P, D, G, M}(base, Matrix{T}(W), Vector{T}(λ_pc), Matrix{T}(W_res),
            pcs, T(mean_a))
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

Union of all multi-output (MO) GP types. It includes the abstract family types
([`AbstractMOHomoscedasticGP`](@ref), [`AbstractMOMLHGP`](@ref), [`AbstractMOImprovedMLHGP`](@ref)).
It also includes the concrete correlated types ([`ResidualPCAImprovedMLHGP`](@ref),
[`ResidualPCAMLHGP`](@ref), [`DualPCAImprovedMLHGP`](@ref), [`DualPCAMLHGP`](@ref),
[`ResidualPCAHomoscedasticGP`](@ref), [`DualPCAHomoscedasticGP`](@ref),
[`ResidualCopulaGP`](@ref), [`ResidualPCAGP`](@ref)).

Useful for dispatch and `isa` checks across all MO GPs:

```julia
gp isa MOGaussianProcess   # true for any MO GP
```
"""
const MOGaussianProcess = Union{
    AbstractMOHomoscedasticGP, AbstractMOMLHGP, AbstractMOImprovedMLHGP,
    ResidualPCAImprovedMLHGP, ResidualPCAMLHGP, DualPCAImprovedMLHGP,
    DualPCAMLHGP, ResidualPCAHomoscedasticGP, DualPCAHomoscedasticGP,
    ResidualCopulaGP, ResidualPCAGP
}
