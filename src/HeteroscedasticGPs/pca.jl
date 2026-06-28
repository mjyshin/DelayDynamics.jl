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


## Concrete PCA MIMO types ##

"""
    PCAHomoscedasticGP{T, P, D}

PCA MIMO GP whose `R` inner GPs are [`MISOHomoscedasticGP`](@ref)s.
"""
struct PCAHomoscedasticGP{T <: AbstractFloat, P, D} <: MIMOHomoscedasticGP{T, P, D}
    std::ZScoreTransform{T, Vector{T}}
    W::Matrix{T}                               # D×R retained PC loadings
    λ_pc::Vector{T}                            # R retained eigenvalues
    λ_res::Vector{T}                           # D per-output residual variances (std space)
    models::Vector{MISOHomoscedasticGP{T, P}}  # R independent GPs

    function PCAHomoscedasticGP{T, P, D}(
            std::ZScoreTransform{T, Vector{T}},
            W::Matrix{T},
            λ_pc::Vector{T},
            λ_res::Vector{T},
            models::Vector{MISOHomoscedasticGP{T, P}},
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
        models::Vector{MISOHomoscedasticGP{T, P}},
    ) where {T, P}
    D = size(W, 1)
    PCAHomoscedasticGP{T, P, D}(std, W, λ_pc, λ_res, models)
end


"""
    PCAMLHGP{T, P, D}

PCA MIMO GP whose `R` inner GPs are [`MISOMLHGP`](@ref)s.
"""
struct PCAMLHGP{T <: AbstractFloat, P, D} <: MIMOMLHGP{T, P, D}
    std::ZScoreTransform{T, Vector{T}}
    W::Matrix{T}
    λ_pc::Vector{T}
    λ_res::Vector{T}
    models::Vector{MISOMLHGP{T, P}}

    function PCAMLHGP{T, P, D}(
            std::ZScoreTransform{T, Vector{T}},
            W::Matrix{T},
            λ_pc::Vector{T},
            λ_res::Vector{T},
            models::Vector{MISOMLHGP{T, P}},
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
        models::Vector{MISOMLHGP{T, P}},
    ) where {T, P}
    D = size(W, 1)
    PCAMLHGP{T, P, D}(std, W, λ_pc, λ_res, models)
end


"""
    PCAImprovedMLHGP{T, P, D}

PCA MIMO GP whose `R` inner GPs are [`MISOImprovedMLHGP`](@ref)s. Default for
`fit(GaussianProcess, X, Y; pca=true)`.
"""
struct PCAImprovedMLHGP{T <: AbstractFloat, P, D} <: MIMOImprovedMLHGP{T, P, D}
    std::ZScoreTransform{T, Vector{T}}
    W::Matrix{T}
    λ_pc::Vector{T}
    λ_res::Vector{T}
    models::Vector{MISOImprovedMLHGP{T, P}}

    function PCAImprovedMLHGP{T, P, D}(
            std::ZScoreTransform{T, Vector{T}},
            W::Matrix{T},
            λ_pc::Vector{T},
            λ_res::Vector{T},
            models::Vector{MISOImprovedMLHGP{T, P}},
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
        models::Vector{MISOImprovedMLHGP{T, P}},
    ) where {T, P}
    D = size(W, 1)
    PCAImprovedMLHGP{T, P, D}(std, W, λ_pc, λ_res, models)
end


## variance_explained ##

"""
    variance_explained(gp) -> Float64

Fraction of total output variance captured by the retained principal components.
Equals `sum(λ_pc) / (sum(λ_pc) + sum(λ_res))`.

Since `sum(λ_res) = sum(truncated eigenvalues)`, this equals the standard PCA
variance-explained ratio computed from the eigenspectrum.
"""
variance_explained(gp::Union{PCAHomoscedasticGP, PCAMLHGP, PCAImprovedMLHGP}) =
    sum(gp.λ_pc) / (sum(gp.λ_pc) + sum(gp.λ_res))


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
#
# Shared helpers avoid repeating the reconstruction logic across the three PCA types.

function _pca_mean(fgp::FiniteMIMOGP)
    gp = fgp.gp
    C_mean = stack(mean(m(ColVecs(fgp.X))) for m in gp.models; dims = 1)  # R×N
    Ỹ = gp.W * C_mean                                                      # D×N (std space)
    return Ỹ .* gp.std.scale .+ gp.std.mean                                # D×N (orig space)
end

function _pca_var(fgp::FiniteMIMOGP)
    gp = fgp.gp
    V_pc  = stack(var(m(ColVecs(fgp.X))) for m in gp.models; dims = 1)    # R×N (std space)
    V_std = gp.W .^ 2 * V_pc .+ gp.λ_res                                  # D×N (std space)
    return V_std .* gp.std.scale .^ 2                                      # D×N (orig space)
end

function _pca_rand(rng::Random.AbstractRNG, fgp::FiniteMIMOGP)
    gp = fgp.gp
    T = eltype(fgp)
    N = size(fgp.X, 2)
    D = outdim(fgp)
    C_samp = stack(rand(rng, m(ColVecs(fgp.X))) for m in gp.models; dims = 1)  # R×N
    Ỹ_gp  = gp.W * C_samp                                                      # D×N (std space)
    ε     = randn(rng, T, D, N) .* sqrt.(gp.λ_res)                             # D×N residual
    Ỹ     = Ỹ_gp .+ ε                                                          # D×N (std space)
    return Ỹ .* gp.std.scale .+ gp.std.mean                                    # D×N (orig space)
end

Statistics.mean(fgp::FiniteMIMOGP{T, P, D, <:PCAHomoscedasticGP}) where {T, P, D} = _pca_mean(fgp)
Statistics.mean(fgp::FiniteMIMOGP{T, P, D, <:PCAMLHGP}) where {T, P, D} = _pca_mean(fgp)
Statistics.mean(fgp::FiniteMIMOGP{T, P, D, <:PCAImprovedMLHGP}) where {T, P, D} = _pca_mean(fgp)

Statistics.var(fgp::FiniteMIMOGP{T, P, D, <:PCAHomoscedasticGP}) where {T, P, D} = _pca_var(fgp)
Statistics.var(fgp::FiniteMIMOGP{T, P, D, <:PCAMLHGP}) where {T, P, D} = _pca_var(fgp)
Statistics.var(fgp::FiniteMIMOGP{T, P, D, <:PCAImprovedMLHGP}) where {T, P, D} = _pca_var(fgp)

Random.rand(rng::Random.AbstractRNG, fgp::FiniteMIMOGP{T, P, D, <:PCAHomoscedasticGP}) where {T, P, D} = _pca_rand(rng, fgp)
Random.rand(rng::Random.AbstractRNG, fgp::FiniteMIMOGP{T, P, D, <:PCAMLHGP}) where {T, P, D} = _pca_rand(rng, fgp)
Random.rand(rng::Random.AbstractRNG, fgp::FiniteMIMOGP{T, P, D, <:PCAImprovedMLHGP}) where {T, P, D} = _pca_rand(rng, fgp)


## MIMO union alias ##

"""
    MIMOGaussianProcess

Union of all multi-output (MIMO) GP abstract family types:
[`MIMOHomoscedasticGP`](@ref), [`MIMOMLHGP`](@ref), [`MIMOImprovedMLHGP`](@ref).

Useful for `isa` checks across all MIMO GPs:

```julia
gp isa MIMOGaussianProcess   # true for any MIMO GP (Indep or PCA)
```
"""
const MIMOGaussianProcess = Union{MIMOHomoscedasticGP, MIMOMLHGP, MIMOImprovedMLHGP}
