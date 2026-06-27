## MIMO Gaussian Process types — PCA outputs ##
#
# PCA* types reduce D correlated outputs to R uncorrelated PC scores, fit R
# independent MISO GPs on those scores, and reconstruct via the loading matrix.
#
# Storage convention (all in the *standardized* output space):
#   std    : ZScoreTransform{T, Vector{T}} fitted row-wise on Y (dims=2)
#              scale = σ_d  (std per row d);  mean = μ_d
#   W      : D×R retained PC loading matrix  (W'W = I_R)
#   λ_pc   : R retained eigenvalues of the standardized covariance  (length R)
#   λ_res  : D per-output residual variance in standardized space   (length D)
#              λ_res[d] = Σ_{r=R+1}^{D} W_full[d,r]² · λ[r]
#              Note: sum(λ_res) = sum(λ_trunc), so variance_explained is consistent
#   models : R independent MISO GPs, one per retained PC score


## Abstract PCA MIMO supertype ##

"""
    AbstractPCAMIMOGP{T, P, D}

Abstract supertype for PCA-based MIMO GPs. `D` correlated outputs are modelled via
`R ≤ D` independent MISO GPs on their PC scores; the remaining variance is stored as
`λ_res`. All subtypes must have fields `std`, `W`, `λ_pc`, `λ_res`, and `models`.
"""
abstract type AbstractPCAMIMOGP{T, P, D} <: MIMOGaussianProcess{T, P, D} end

(gp::AbstractPCAMIMOGP)(X::AbstractMatrix{<:Real}) = FiniteMIMOGP(gp, X)

"""
    variance_explained(gp::AbstractPCAMIMOGP) -> Float64

Fraction of total output variance captured by the retained principal components.
Equals `sum(λ_pc) / (sum(λ_pc) + sum(λ_res))`.

Since `sum(λ_res) = sum(truncated eigenvalues)`, this equals the standard PCA
variance-explained ratio computed from the eigenspectrum.
"""
variance_explained(gp::AbstractPCAMIMOGP) =
    sum(gp.λ_pc) / (sum(gp.λ_pc) + sum(gp.λ_res))


## Concrete PCA MIMO types ##

"""
    PCAHomoscedasticGP{T, P, D}

PCA MIMO GP whose `R` inner GPs are [`HomoscedasticGP`](@ref)s.
"""
struct PCAHomoscedasticGP{T <: AbstractFloat, P, D} <: AbstractPCAMIMOGP{T, P, D}
    std::ZScoreTransform{T, Vector{T}}
    W::Matrix{T}                          # D×R retained PC loadings
    λ_pc::Vector{T}                       # R retained eigenvalues
    λ_res::Vector{T}                      # D per-output residual variances (std space)
    models::Vector{HomoscedasticGP{T, P}} # R independent GPs

    function PCAHomoscedasticGP{T, P, D}(
            std::ZScoreTransform{T, Vector{T}},
            W::Matrix{T},
            λ_pc::Vector{T},
            λ_res::Vector{T},
            models::Vector{HomoscedasticGP{T, P}},
        ) where {T, P, D}
        R = length(models)
        size(W) == (D, R) ||
            throw(DimensionMismatch("W must be $(D)×$(R), got $(size(W))"))
        length(λ_pc) == R ||
            throw(DimensionMismatch("λ_pc must have length $R, got $(length(λ_pc))"))
        length(λ_res) == D ||
            throw(DimensionMismatch("λ_res must have length $D, got $(length(λ_res))"))
        return new{T, P, D}(std, W, λ_pc, λ_res, models)
    end
end
function PCAHomoscedasticGP(
        std::ZScoreTransform{T, Vector{T}},
        W::Matrix{T},
        λ_pc::Vector{T},
        λ_res::Vector{T},
        models::Vector{HomoscedasticGP{T, P}},
    ) where {T, P}
    D = size(W, 1)
    PCAHomoscedasticGP{T, P, D}(std, W, λ_pc, λ_res, models)
end


"""
    PCAMLHGP{T, P, D}

PCA MIMO GP whose `R` inner GPs are [`MLHGP`](@ref)s.
"""
struct PCAMLHGP{T <: AbstractFloat, P, D} <: AbstractPCAMIMOGP{T, P, D}
    std::ZScoreTransform{T, Vector{T}}
    W::Matrix{T}
    λ_pc::Vector{T}
    λ_res::Vector{T}
    models::Vector{MLHGP{T, P}}

    function PCAMLHGP{T, P, D}(
            std::ZScoreTransform{T, Vector{T}},
            W::Matrix{T},
            λ_pc::Vector{T},
            λ_res::Vector{T},
            models::Vector{MLHGP{T, P}},
        ) where {T, P, D}
        R = length(models)
        size(W) == (D, R) ||
            throw(DimensionMismatch("W must be $(D)×$(R), got $(size(W))"))
        length(λ_pc) == R ||
            throw(DimensionMismatch("λ_pc must have length $R, got $(length(λ_pc))"))
        length(λ_res) == D ||
            throw(DimensionMismatch("λ_res must have length $D, got $(length(λ_res))"))
        return new{T, P, D}(std, W, λ_pc, λ_res, models)
    end
end
function PCAMLHGP(
        std::ZScoreTransform{T, Vector{T}},
        W::Matrix{T},
        λ_pc::Vector{T},
        λ_res::Vector{T},
        models::Vector{MLHGP{T, P}},
    ) where {T, P}
    D = size(W, 1)
    PCAMLHGP{T, P, D}(std, W, λ_pc, λ_res, models)
end


"""
    PCAImprovedMLHGP{T, P, D}

PCA MIMO GP whose `R` inner GPs are [`ImprovedMLHGP`](@ref)s. Default for
`fit(GaussianProcess, X, Y; pca=true)`.
"""
struct PCAImprovedMLHGP{T <: AbstractFloat, P, D} <: AbstractPCAMIMOGP{T, P, D}
    std::ZScoreTransform{T, Vector{T}}
    W::Matrix{T}
    λ_pc::Vector{T}
    λ_res::Vector{T}
    models::Vector{ImprovedMLHGP{T, P}}

    function PCAImprovedMLHGP{T, P, D}(
            std::ZScoreTransform{T, Vector{T}},
            W::Matrix{T},
            λ_pc::Vector{T},
            λ_res::Vector{T},
            models::Vector{ImprovedMLHGP{T, P}},
        ) where {T, P, D}
        R = length(models)
        size(W) == (D, R) ||
            throw(DimensionMismatch("W must be $(D)×$(R), got $(size(W))"))
        length(λ_pc) == R ||
            throw(DimensionMismatch("λ_pc must have length $R, got $(length(λ_pc))"))
        length(λ_res) == D ||
            throw(DimensionMismatch("λ_res must have length $D, got $(length(λ_res))"))
        return new{T, P, D}(std, W, λ_pc, λ_res, models)
    end
end
function PCAImprovedMLHGP(
        std::ZScoreTransform{T, Vector{T}},
        W::Matrix{T},
        λ_pc::Vector{T},
        λ_res::Vector{T},
        models::Vector{ImprovedMLHGP{T, P}},
    ) where {T, P}
    D = size(W, 1)
    PCAImprovedMLHGP{T, P, D}(std, W, λ_pc, λ_res, models)
end


## Statistics for PCA MIMO ##
#
# Let N = number of query points, R = retained PCs, D = output dim.
#
# mean : C_mean (R×N) → W*C_mean (D×N, std space) → original space via ZScore
# var  : V_pc (R×N) → W²*V_pc + λ_res (D×N, std space) → scale by σ²
# rand : sample C (R×N) from each GP, add residual noise, reconstruct
#
# ZScoreTransform convention: scale = σ (not 1/σ), so:
#   reconstruct(zt, Ỹ) = Ỹ .* scale .+ mean

Statistics.mean(
    fgp::FiniteMIMOGP{T, P, D, <:AbstractPCAMIMOGP{T, P, D}},
) where {T, P, D} = begin
    gp = fgp.gp
    C_mean = stack(mean(m(ColVecs(fgp.X))) for m in gp.models; dims = 1)  # R×N
    Ỹ = gp.W * C_mean                                                      # D×N (std space)
    return Ỹ .* gp.std.scale .+ gp.std.mean                                # D×N (orig space)
end

Statistics.var(
    fgp::FiniteMIMOGP{T, P, D, <:AbstractPCAMIMOGP{T, P, D}},
) where {T, P, D} = begin
    gp = fgp.gp
    V_pc  = stack(var(m(ColVecs(fgp.X))) for m in gp.models; dims = 1)    # R×N (std space)
    V_std = gp.W .^ 2 * V_pc .+ gp.λ_res                                  # D×N (std space)
    return V_std .* gp.std.scale .^ 2                                      # D×N (orig space)
end

Statistics.std(
    fgp::FiniteMIMOGP{T, P, D, <:AbstractPCAMIMOGP{T, P, D}},
) where {T, P, D} = sqrt.(var(fgp))

function Random.rand(
        rng::Random.AbstractRNG,
        fgp::FiniteMIMOGP{T, P, D, <:AbstractPCAMIMOGP{T, P, D}},
    ) where {T, P, D}
    gp = fgp.gp
    N = size(fgp.X, 2)
    C_samp = stack(rand(rng, m(ColVecs(fgp.X))) for m in gp.models; dims = 1)  # R×N
    Ỹ_gp  = gp.W * C_samp                                                      # D×N (std space)
    ε     = randn(rng, T, D, N) .* sqrt.(gp.λ_res)                             # D×N residual
    Ỹ     = Ỹ_gp .+ ε                                                          # D×N (std space)
    return Ỹ .* gp.std.scale .+ gp.std.mean                                    # D×N (orig space)
end

StatsBase.mean_and_var(
    fgp::FiniteMIMOGP{T, P, D, <:AbstractPCAMIMOGP{T, P, D}},
) where {T, P, D} = (mean(fgp), var(fgp))

StatsBase.mean_and_std(
    fgp::FiniteMIMOGP{T, P, D, <:AbstractPCAMIMOGP{T, P, D}},
) where {T, P, D} = (mean(fgp), std(fgp))
