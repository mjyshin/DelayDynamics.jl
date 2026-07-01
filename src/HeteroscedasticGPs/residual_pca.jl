## Correlated heteroscedastic MIMO GP — Residual-PCA Improved MLHGP ##
#
# Direct multivariate generalization of IMLHGP (Zhang & Ni 2020).
# PCA is applied ONLY to the trend residuals R = Ỹ − μ̂(X), not to the raw data.
# This gives a loading V ≈ eigenvectors of 𝔼[Σ̃(x)] (the noise covariance field),
# directly addressing the "wrong W from signal+noise PCA" failure of PCAImprovedMLHGP.
#
# Algorithm (see docs/src/correlated_heteroscedastic_derivation.md §3):
#   1. Standardize Y → Ỹ; fit D independent HomoscedasticGPs → residuals R
#   2. PCA on R (centered) → V (D×K noise loadings), λ_res
#   3. PC scores Z = V'R; pseudo-targets |z_{k,n}|^v; K noise moment GPs
#   4. Per-point per-output aleatoric noise: ε²_d(xₙ) = Σ_k V[d,k]² σ²_{z,k}(xₙ) + λ_res[d]
#   5. Refit D trend GPs with diagonal het noise ε²_d → final posteriors
#
# Prediction: noise moment GPs predict σ²_z(x*), trend GPs give posteriors with
# that predicted noise. rand() uses structured sampling to produce correctly
# cross-output-correlated samples via the shared latent noise factor V z(x*).
#
# All GPs are homoscedastic; heteroscedastic noise is recovered algorithmically —
# the same IMLHGP philosophy applied to multivariate data.

"""
    ResidualPCAImprovedMLHGP{T, P, D}

Correlated heteroscedastic MIMO GP. Applies the Improved MLHGP noise-estimation
algorithm (Zhang & Ni 2020) to multivariate data by performing PCA on the **residuals**
(not on the raw data), decoupling the noise structure from signal variance.

The noise covariance at any query x is:
`Σ(x) = diag(σ) [V diag(σ²_z(x)) Vᵀ + diag(λ_res) + diag(epistemic)] diag(σ)`

where V (D×K) are the noise principal directions, σ²_{z,k}(x) are the input-dependent
noise variances per PC (from K noise-moment GPs), and epistemic is the trend posterior
variance. PSD by construction; no eigenvalue flooring needed.

# Fields (all noise quantities in *standardized* output space)
- `std`   : `ZScoreTransform` fitted row-wise on Y (`scale=σ_d`, `mean=μ_d`)
- `W`     : D×K retained noise PCA loadings (`W'W = I_K`)
- `λ_pc`  : K retained noise eigenvalues
- `λ_res` : D per-output residual noise variances (from discarded PCs)
- `trend` : D refitted `MISOHomoscedasticGP`s (heteroscedastic posterior via `build_het_post`)
- `noise` : K noise moment `MISOHomoscedasticGP`s (fit on `|z_k|^v`)
- `v`     : absolute moment order (`v=2` matches conditional variance; `v=1` more robust)

# Fit via
```julia
fit(GaussianProcess, X, Y; corr=true)               # default noise=:imlhgp
fit(GaussianProcess, X, Y; corr=true, pratio=0.95)  # retain 95% noise variance
```

# Limitations
- V is fixed (from marginal noise covariance): cannot represent rotating noise principal
  axes. Exactly correct for factor-structured noise (fixed directions, varying magnitudes).
- Trend GPs are independent per output: shared signal components leak into residuals
  and inflate the noise PCA. See derivation doc §3 for details.
"""
struct ResidualPCAImprovedMLHGP{T <: AbstractFloat, P, D} <: HeteroscedasticGP{T}
    std::ZScoreTransform{T, Vector{T}}         # row-wise ZScore of Y
    W::Matrix{T}                                # D×K noise PCA loadings
    λ_pc::Vector{T}                             # K retained noise eigenvalues
    λ_res::Vector{T}                            # D per-output residual noise variances
    trend::Vector{MISOHomoscedasticGP{T, P}}    # D refitted trend GPs (het noise)
    noise::Vector{MISOHomoscedasticGP{T, P}}    # K noise moment GPs
    v::Int                                       # absolute moment order

    function ResidualPCAImprovedMLHGP{T, P, D}(
            std::ZScoreTransform{T, Vector{T}},
            W::Matrix{T},
            λ_pc::Vector{T},
            λ_res::Vector{T},
            trend::Vector{MISOHomoscedasticGP{T, P}},
            noise::Vector{MISOHomoscedasticGP{T, P}},
            v::Int,
        ) where {T, P, D}
        K = length(noise)
        size(W) == (D, K) || throw(DimensionMismatch("W must be $(D)×$(K), got $(size(W))"))
        length(λ_pc) == K || throw(DimensionMismatch("λ_pc must have length $K"))
        length(λ_res) == D || throw(DimensionMismatch("λ_res must have length $D"))
        length(trend) == D || throw(DimensionMismatch("need $D trend GPs"))
        v > 0 || throw(ArgumentError("moment order v must be positive, got $v"))
        return new{T, P, D}(std, W, λ_pc, λ_res, trend, noise, v)
    end
end

function ResidualPCAImprovedMLHGP(
        std::ZScoreTransform{T, Vector{T}},
        W::Matrix{T},
        λ_pc::Vector{T},
        λ_res::Vector{T},
        trend::Vector{MISOHomoscedasticGP{T, P}},
        noise::Vector{MISOHomoscedasticGP{T, P}},
        v::Int,
    ) where {T, P}
    D = size(W, 1)
    ResidualPCAImprovedMLHGP{T, P, D}(std, W, λ_pc, λ_res, trend, noise, v)
end

indim(::ResidualPCAImprovedMLHGP{T, P}) where {T, P} = P
outdim(::ResidualPCAImprovedMLHGP{T, P, D}) where {T, P, D} = D


## FiniteMIMOGP constructors and callables ##

FiniteMIMOGP(gp::G, X::AbstractMatrix) where {T, P, D, G <: ResidualPCAImprovedMLHGP{T, P, D}} =
    FiniteMIMOGP{T, P, D, G}(gp, Matrix{T}(X))

(gp::ResidualPCAImprovedMLHGP)(X::AbstractMatrix{<:Real}) = FiniteMIMOGP(gp, X)
(gp::ResidualPCAImprovedMLHGP)(x::AbstractVector{<:Real}) = FiniteMIMOGP(gp, reshape(x, :, 1))
(gp::ResidualPCAImprovedMLHGP{T, 1})(x::Real) where {T} =
    FiniteMIMOGP(gp, reshape([float(x)], 1, 1))
(gp::ResidualPCAImprovedMLHGP{T, 1})(X::AbstractVector{<:Real}) where {T} =
    FiniteMIMOGP(gp, reshape(float.(X), 1, :))


## Core prediction helper ##
#
# Computes (μ, Σ_total) jointly so noise moment GPs are evaluated once.
# All quantities in original output space after de-standardization.
#
# Returns:
#   μ       : D×N mean
#   Σ_total : D×D×N covariance (aleatoric V D Vᵀ + diag(λ_res) + epistemic diagonal)

function _rpca_predict(fgp::FiniteMIMOGP{T, P, D, <:ResidualPCAImprovedMLHGP}) where {T, P, D}
    gp = fgp.gp
    X = ColVecs(fgp.X)
    K = length(gp.noise)
    N = length(X)
    scale = gp.std.scale   # D-vector
    s_v = correction_factor(gp.v)

    # Noise moment GPs → per-PC variance at X (K×N, standardized units)
    σ²_z = stack(
        moment_to_noise_var(mean(gp.noise[k].ρ(X)), gp.v, s_v)
        for k in 1:K; dims = 1
    )  # K×N

    # Per-output aleatoric noise at X (D×N, standardized)
    ε²_aleat = gp.W .^ 2 * σ²_z .+ gp.λ_res  # D×N

    # For each output: epistemic from trend posterior (with zero noise → pure posterior var)
    # and mean (with predicted noise → best posterior mean)
    μ_std = Array{T}(undef, D, N)
    v_epist = Array{T}(undef, D, N)
    for d in 1:D
        fg_full = gp.trend[d].ρ(X, Diagonal(ε²_aleat[d, :]))
        μ_std[d, :] = mean(fg_full)
        v_total = var(fg_full)                        # epistemic + aleatoric
        v_epist[d, :] = max.(0, v_total .- ε²_aleat[d, :])  # isolate epistemic
    end

    # De-standardize mean
    μ = μ_std .* scale .+ gp.std.mean  # D×N

    # Full D×D×N covariance in original units
    Σ = Array{T}(undef, D, D, N)
    @inbounds for n in 1:N
        σ²_n = @view σ²_z[:, n]
        # Noise covariance (D×D, standardized)
        Σ_noise_std = gp.W * Diagonal(σ²_n) * gp.W'  # rank-K noise factor
        for d in 1:D
            Σ_noise_std[d, d] += gp.λ_res[d]   # residual per-output noise
            Σ_noise_std[d, d] += v_epist[d, n]  # epistemic (diagonal, outputs independent)
        end
        # De-standardize
        for d1 in 1:D, d2 in 1:D
            Σ[d1, d2, n] = Σ_noise_std[d1, d2] * scale[d1] * scale[d2]
        end
    end

    return μ, Σ
end


## Statistics ##

Statistics.mean(fgp::FiniteMIMOGP{T, P, D, <:ResidualPCAImprovedMLHGP}) where {T, P, D} =
    _rpca_predict(fgp)[1]

function Statistics.var(fgp::FiniteMIMOGP{T, P, D, <:ResidualPCAImprovedMLHGP}) where {T, P, D}
    Σ = _rpca_predict(fgp)[2]
    N = size(Σ, 3)
    return stack((diag(@view Σ[:, :, n]) for n in 1:N); dims = 2)  # D×N
end

"""
    cov(fgp::FiniteMIMOGP{<:ResidualPCAImprovedMLHGP}) -> D×D×N

Per-query full predictive output covariance `Σ(x)` in original units.
Off-diagonal entries carry cross-output noise coupling via the shared V factor.
Diagonal equals `var(fgp)`.
"""
Statistics.cov(fgp::FiniteMIMOGP{T, P, D, <:ResidualPCAImprovedMLHGP}) where {T, P, D} =
    _rpca_predict(fgp)[2]

StatsBase.mean_and_cov(fgp::FiniteMIMOGP{T, P, D, <:ResidualPCAImprovedMLHGP}) where {T, P, D} =
    _rpca_predict(fgp)

function Random.rand(
        rng::Random.AbstractRNG,
        fgp::FiniteMIMOGP{T, P, D, <:ResidualPCAImprovedMLHGP},
    ) where {T, P, D}
    gp = fgp.gp
    X = ColVecs(fgp.X)
    K = length(gp.noise)
    N = length(X)
    scale = gp.std.scale
    s_v = correction_factor(gp.v)

    # Predicted noise per PC at X (K×N)
    σ²_z = stack(
        moment_to_noise_var(mean(gp.noise[k].ρ(X)), gp.v, s_v)
        for k in 1:K; dims = 1
    )

    # Structured sampling: trend + shared factor + residual noise
    # (samples the correct joint distribution across outputs)
    f̃ = Array{T}(undef, D, N)
    for d in 1:D
        # Pure epistemic trend trajectory (tiny noise ≈ zero → no aleatoric contribution)
        f̃[d, :] = rand(rng, gp.trend[d].ρ(X, T(1e-10)))
    end

    # Shared latent noise: z_{k,n} ~ N(0, σ²_{z,k}(x*_n))
    z = randn(rng, T, K, N) .* sqrt.(σ²_z)   # K×N

    # Per-output residual noise: δ_d ~ N(0, λ_res[d])
    δ = randn(rng, T, D, N) .* sqrt.(gp.λ_res)  # D×N

    # Combine in standardized space
    Ỹ_samp = f̃ .+ gp.W * z .+ δ

    # De-standardize
    return Ỹ_samp .* scale .+ gp.std.mean
end


## ResidualPCAMLHGP — iterative MLHGP variant ##
#
# Same Residual-PCA architecture as ResidualPCAImprovedMLHGP.
# Only Step 3 (PC noise estimation) differs: instead of the one-pass IMLHGP
# moment estimator, each PC uses the iterative MLHGP EM loop (Kersting 2007,
# Algorithm 1 in Zhang & Ni 2020) to converge jointly on noise variance.
#
# EM loop per PC k (called via fit(MLHGP, X, Z_k)):
#   Init G1_k = HomoscedasticGP on Z_k; ε² = scalar broadcast
#   Iterate:
#     g²_n = ½[(Z_k[n] − μ_z[n])² + σ²_f[n] + ε²_n]
#     G2_k = HomoscedasticGP on log(max(g², eps))
#     g̃²_n = max(0, exp(mean(G2_k.ρ(X_n))))
#     refit G1_k with Diagonal(g̃²); ε² ← g̃²; check convergence
#   Store G2_k (log-variance GP) as noise[k]
# All intermediate GPs are HomoscedasticGPs.

"""
    ResidualPCAMLHGP{T, P, D}

Correlated heteroscedastic MIMO GP using the iterative MLHGP (Kersting et al. 2007)
for per-PC noise estimation, within the same Residual-PCA architecture as
[`ResidualPCAImprovedMLHGP`](@ref).

The noise covariance at any query x is (same formula as the IMLHGP variant):
`Σ(x) = diag(σ) [V diag(σ²_z(x)) Vᵀ + diag(λ_res) + diag(epistemic)] diag(σ)`

The difference from [`ResidualPCAImprovedMLHGP`](@ref) is how σ²_z is estimated:
here via the MLHGP EM loop applied to each PC residual series.

# Fields
- `std`   : `ZScoreTransform` fitted row-wise on Y
- `W`     : D×K retained noise PCA loadings
- `λ_pc`  : K retained noise eigenvalues
- `λ_res` : D per-output residual noise variances
- `trend` : D refitted `MISOHomoscedasticGP`s (het noise via `build_het_post`)
- `noise` : K `MISOMLHGP`s — MLHGP fit on each PC residual series
  (`.noise[k].noise` = HomoscedasticGP on log(g²_k), used for test-time prediction)

# Fit via
```julia
fit(GaussianProcess, X, Y; corr=true, noise=:mlhgp)
fit(GaussianProcess, X, Y; corr=true, noise=:mlhgp, max_iter=30, tol=1e-5)
```
"""
struct ResidualPCAMLHGP{T <: AbstractFloat, P, D} <: HeteroscedasticGP{T}
    std::ZScoreTransform{T, Vector{T}}
    W::Matrix{T}                                # D×K noise PCA loadings
    λ_pc::Vector{T}                             # K retained noise eigenvalues
    λ_res::Vector{T}                            # D per-output residual noise variances
    trend::Vector{MISOHomoscedasticGP{T, P}}    # D refitted output trend GPs
    noise::Vector{MISOMLHGP{T, P}}              # K MLHGP objects (G1_k + G2_k per PC)

    function ResidualPCAMLHGP{T, P, D}(
            std::ZScoreTransform{T, Vector{T}},
            W::Matrix{T},
            λ_pc::Vector{T},
            λ_res::Vector{T},
            trend::Vector{MISOHomoscedasticGP{T, P}},
            noise::Vector{MISOMLHGP{T, P}},
        ) where {T, P, D}
        K = length(noise)
        size(W) == (D, K) || throw(DimensionMismatch("W must be $(D)×$(K), got $(size(W))"))
        length(λ_pc) == K || throw(DimensionMismatch("λ_pc must have length $K"))
        length(λ_res) == D || throw(DimensionMismatch("λ_res must have length $D"))
        length(trend) == D || throw(DimensionMismatch("need $D trend GPs"))
        return new{T, P, D}(std, W, λ_pc, λ_res, trend, noise)
    end
end

function ResidualPCAMLHGP(
        std::ZScoreTransform{T, Vector{T}},
        W::Matrix{T},
        λ_pc::Vector{T},
        λ_res::Vector{T},
        trend::Vector{MISOHomoscedasticGP{T, P}},
        noise::Vector{MISOMLHGP{T, P}},
    ) where {T, P}
    D = size(W, 1)
    ResidualPCAMLHGP{T, P, D}(std, W, λ_pc, λ_res, trend, noise)
end

indim(::ResidualPCAMLHGP{T, P}) where {T, P} = P
outdim(::ResidualPCAMLHGP{T, P, D}) where {T, P, D} = D


## FiniteMIMOGP constructors and callables ##

FiniteMIMOGP(gp::G, X::AbstractMatrix) where {T, P, D, G <: ResidualPCAMLHGP{T, P, D}} =
    FiniteMIMOGP{T, P, D, G}(gp, Matrix{T}(X))

(gp::ResidualPCAMLHGP)(X::AbstractMatrix{<:Real}) = FiniteMIMOGP(gp, X)
(gp::ResidualPCAMLHGP)(x::AbstractVector{<:Real}) = FiniteMIMOGP(gp, reshape(x, :, 1))
(gp::ResidualPCAMLHGP{T, 1})(x::Real) where {T} = FiniteMIMOGP(gp, reshape([float(x)], 1, 1))
(gp::ResidualPCAMLHGP{T, 1})(X::AbstractVector{<:Real}) where {T} =
    FiniteMIMOGP(gp, reshape(float.(X), 1, :))


## Core prediction helper ##
#
# Identical to _rpca_predict except the noise-to-variance conversion:
#   IMLHGP: moment_to_noise_var(mean(gp.noise[k].ρ(X)), v, s_v)
#   MLHGP:  max.(0, exp.(mean(gp.noise[k].noise.ρ(X))))   ← log-variance GP

function _rpca_mlhgp_predict(fgp::FiniteMIMOGP{T, P, D, <:ResidualPCAMLHGP}) where {T, P, D}
    gp = fgp.gp
    X = ColVecs(fgp.X)
    K = length(gp.noise)
    N = length(X)
    scale = gp.std.scale

    # Log-variance GPs → per-PC noise variance at X (K×N, standardized units)
    σ²_z = stack(
        max.(0, exp.(mean(gp.noise[k].noise.ρ(X))))
        for k in 1:K; dims = 1
    )  # K×N

    # Per-output aleatoric noise at X (D×N, standardized)
    ε²_aleat = gp.W .^ 2 * σ²_z .+ gp.λ_res  # D×N

    μ_std = Array{T}(undef, D, N)
    v_epist = Array{T}(undef, D, N)
    for d in 1:D
        fg_full = gp.trend[d].ρ(X, Diagonal(ε²_aleat[d, :]))
        μ_std[d, :] = mean(fg_full)
        v_epist[d, :] = max.(0, var(fg_full) .- ε²_aleat[d, :])
    end

    μ = μ_std .* scale .+ gp.std.mean

    Σ = Array{T}(undef, D, D, N)
    @inbounds for n in 1:N
        σ²_n = @view σ²_z[:, n]
        Σ_noise_std = gp.W * Diagonal(σ²_n) * gp.W'
        for d in 1:D
            Σ_noise_std[d, d] += gp.λ_res[d]
            Σ_noise_std[d, d] += v_epist[d, n]
        end
        for d1 in 1:D, d2 in 1:D
            Σ[d1, d2, n] = Σ_noise_std[d1, d2] * scale[d1] * scale[d2]
        end
    end

    return μ, Σ
end


## Statistics ##

Statistics.mean(fgp::FiniteMIMOGP{T, P, D, <:ResidualPCAMLHGP}) where {T, P, D} =
    _rpca_mlhgp_predict(fgp)[1]

function Statistics.var(fgp::FiniteMIMOGP{T, P, D, <:ResidualPCAMLHGP}) where {T, P, D}
    Σ = _rpca_mlhgp_predict(fgp)[2]
    N = size(Σ, 3)
    return stack((diag(@view Σ[:, :, n]) for n in 1:N); dims = 2)
end

Statistics.cov(fgp::FiniteMIMOGP{T, P, D, <:ResidualPCAMLHGP}) where {T, P, D} =
    _rpca_mlhgp_predict(fgp)[2]

StatsBase.mean_and_cov(fgp::FiniteMIMOGP{T, P, D, <:ResidualPCAMLHGP}) where {T, P, D} =
    _rpca_mlhgp_predict(fgp)

function Random.rand(
        rng::Random.AbstractRNG,
        fgp::FiniteMIMOGP{T, P, D, <:ResidualPCAMLHGP},
    ) where {T, P, D}
    gp = fgp.gp
    X = ColVecs(fgp.X)
    K = length(gp.noise)
    N = length(X)
    scale = gp.std.scale

    σ²_z = stack(
        max.(0, exp.(mean(gp.noise[k].noise.ρ(X))))
        for k in 1:K; dims = 1
    )

    f̃ = Array{T}(undef, D, N)
    for d in 1:D
        f̃[d, :] = rand(rng, gp.trend[d].ρ(X, T(1e-10)))
    end

    z = randn(rng, T, K, N) .* sqrt.(σ²_z)
    δ = randn(rng, T, D, N) .* reshape(sqrt.(gp.λ_res), :, 1)
    Ỹ_samp = f̃ .+ gp.W * z .+ δ
    return Ỹ_samp .* scale .+ gp.std.mean
end


## MIMO union alias ##
#
# Defined here (after both ResidualPCA* types) so it can include them alongside
# the three abstract family types.

"""
    MIMOGaussianProcess

Union of all multi-output (MIMO) GP types, both the abstract family types
([`MIMOHomoscedasticGP`](@ref), [`MIMOMLHGP`](@ref), [`MIMOImprovedMLHGP`](@ref))
and the concrete correlated types
([`ResidualPCAImprovedMLHGP`](@ref), [`ResidualPCAMLHGP`](@ref)).

Useful for dispatch and `isa` checks across all MIMO GPs:

```julia
gp isa MIMOGaussianProcess   # true for any MIMO GP
```
"""
const MIMOGaussianProcess = Union{
    MIMOHomoscedasticGP, MIMOMLHGP, MIMOImprovedMLHGP,
    ResidualPCAImprovedMLHGP, ResidualPCAMLHGP,
}
