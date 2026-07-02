## Correlated heteroscedastic MO GP — Residual-PCA Improved MLHGP ##
#
# Direct multivariate generalization of IMLHGP (Zhang & Ni 2020).
# PCA is applied ONLY to the trend residuals R = Ỹ − μ̂(X), not to the raw data.
# This gives a loading V ≈ eigenvectors of 𝔼[Σ̃(x)] (the noise covariance field),
# directly addressing the "wrong W from signal+noise PCA" failure of PCA applied
# naively to the raw outputs Y.
#
# Algorithm (see docs/src/correlated_heteroscedastic_derivation.md §3):
#   1. Standardize Y → Ỹ; fit D independent HomoscedasticGPs → residuals R
#   2. PCA on R (centered) → V (D×K noise loadings), λ_res
#   3. PC scores Z = V'R; pseudo-targets |z_{k,n}|^v; K noise moment GPs
#   4. Per-point per-output aleatoric noise: ϵ²_d(xₙ) = Σ_k V[d,k]² σ²_{z,k}(xₙ) + λ_res[d]
#   5. Refit D trend GPs with diagonal het noise ϵ²_d → final posteriors
#
# Prediction: noise moment GPs predict σ²_z(x*), trend GPs give posteriors with
# that predicted noise. rand() uses structured sampling to produce correctly
# cross-output-correlated samples via the shared latent noise factor V z(x*).
#
# All GPs are homoscedastic; heteroscedastic noise is recovered algorithmically —
# the same IMLHGP philosophy applied to multivariate data.

"""
    ResidualPCAImprovedMLHGP{T, P, D}

Correlated heteroscedastic MO GP. Applies the Improved MLHGP noise-estimation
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
- `trend` : D refitted `SOHomoscedasticGP`s (heteroscedastic posterior via `build_het_post`)
- `noise` : K noise moment `SOHomoscedasticGP`s (fit on `|z_k|^v`)
- `v`     : absolute moment order (`v=2` matches conditional variance; `v=1` more robust)

# Fit via
```julia
fit(GaussianProcess, X, Y; corr=:residual)                       # default noise=:imlhgp
fit(GaussianProcess, X, Y; corr=:residual, pratio_noise=0.95)    # retain 95% noise variance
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
    trend::Vector{SOHomoscedasticGP{T, P}}    # D refitted trend GPs (het noise)
    noise::Vector{SOHomoscedasticGP{T, P}}    # K noise moment GPs
    v::Int                                       # absolute moment order

    function ResidualPCAImprovedMLHGP{T, P, D}(
            std::ZScoreTransform{T, Vector{T}},
            W::Matrix{T},
            λ_pc::Vector{T},
            λ_res::Vector{T},
            trend::Vector{SOHomoscedasticGP{T, P}},
            noise::Vector{SOHomoscedasticGP{T, P}},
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
        trend::Vector{SOHomoscedasticGP{T, P}},
        noise::Vector{SOHomoscedasticGP{T, P}},
        v::Int,
    ) where {T, P}
    D = size(W, 1)
    ResidualPCAImprovedMLHGP{T, P, D}(std, W, λ_pc, λ_res, trend, noise, v)
end

indim(::ResidualPCAImprovedMLHGP{T, P}) where {T, P} = P
outdim(::ResidualPCAImprovedMLHGP{T, P, D}) where {T, P, D} = D


## FiniteMOGP constructors and callables ##

FiniteMOGP(gp::G, X::AbstractMatrix) where {T, P, D, G <: ResidualPCAImprovedMLHGP{T, P, D}} =
    FiniteMOGP{T, P, D, G}(gp, Matrix{T}(X))

(gp::ResidualPCAImprovedMLHGP)(X::AbstractMatrix{<:Real}) = FiniteMOGP(gp, X)
(gp::ResidualPCAImprovedMLHGP)(x::AbstractVector{<:Real}) = FiniteMOGP(gp, reshape(x, :, 1))
(gp::ResidualPCAImprovedMLHGP{T, 1})(x::Real) where {T} =
    FiniteMOGP(gp, reshape([float(x)], 1, 1))
(gp::ResidualPCAImprovedMLHGP{T, 1})(X::AbstractVector{<:Real}) where {T} =
    FiniteMOGP(gp, reshape(float.(X), 1, :))


## Core prediction helper ##
#
# Computes (μ, Σ_total) jointly so noise moment GPs are evaluated once.
# All quantities in original output space after de-standardization.
#
# Returns:
#   μ       : D×N mean
#   Σ_total : D×D×N covariance (aleatoric V D Vᵀ + diag(λ_res) + epistemic diagonal)

function _rpca_predict(fgp::FiniteMOGP{T, P, D, <:ResidualPCAImprovedMLHGP}) where {T, P, D}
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
    ϵ²_aleat = gp.W .^ 2 * σ²_z .+ gp.λ_res  # D×N

    # For each output: epistemic from trend posterior (with zero noise → pure posterior var)
    # and mean (with predicted noise → best posterior mean)
    μ_std = Array{T}(undef, D, N)
    v_epist = Array{T}(undef, D, N)
    for d in 1:D
        fg_full = gp.trend[d].ρ(X, Diagonal(ϵ²_aleat[d, :]))
        μ_std[d, :] = mean(fg_full)
        v_total = var(fg_full)                        # epistemic + aleatoric
        v_epist[d, :] = max.(0, v_total .- ϵ²_aleat[d, :])  # isolate epistemic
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

Statistics.mean(fgp::FiniteMOGP{T, P, D, <:ResidualPCAImprovedMLHGP}) where {T, P, D} =
    _rpca_predict(fgp)[1]

function Statistics.var(fgp::FiniteMOGP{T, P, D, <:ResidualPCAImprovedMLHGP}) where {T, P, D}
    Σ = _rpca_predict(fgp)[2]
    N = size(Σ, 3)
    return stack((diag(@view Σ[:, :, n]) for n in 1:N); dims = 2)  # D×N
end

"""
    cov(fgp::FiniteMOGP{<:ResidualPCAImprovedMLHGP}) -> D×D×N

Per-query full predictive output covariance `Σ(x)` in original units.
Off-diagonal entries carry cross-output noise coupling via the shared V factor.
Diagonal equals `var(fgp)`.
"""
Statistics.cov(fgp::FiniteMOGP{T, P, D, <:ResidualPCAImprovedMLHGP}) where {T, P, D} =
    _rpca_predict(fgp)[2]

StatsBase.mean_and_cov(fgp::FiniteMOGP{T, P, D, <:ResidualPCAImprovedMLHGP}) where {T, P, D} =
    _rpca_predict(fgp)

function Random.rand(
        rng::Random.AbstractRNG,
        fgp::FiniteMOGP{T, P, D, <:ResidualPCAImprovedMLHGP},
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
#   Init G1_k = HomoscedasticGP on Z_k; ϵ² = scalar broadcast
#   Iterate:
#     g²_n = ½[(Z_k[n] − μ_z[n])² + σ²_f[n] + ϵ²_n]
#     G2_k = HomoscedasticGP on log(max(g², eps))
#     g̃²_n = max(0, exp(mean(G2_k.ρ(X_n))))
#     refit G1_k with Diagonal(g̃²); ϵ² ← g̃²; check convergence
#   Store G2_k (log-variance GP) as noise[k]
# All intermediate GPs are HomoscedasticGPs.

"""
    ResidualPCAMLHGP{T, P, D}

Correlated heteroscedastic MO GP using the iterative MLHGP (Kersting et al. 2007)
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
- `trend` : D refitted `SOHomoscedasticGP`s (het noise via `build_het_post`)
- `noise` : K `SOMLHGP`s — MLHGP fit on each PC residual series
  (`.noise[k].noise` = HomoscedasticGP on log(g²_k), used for test-time prediction)

# Fit via
```julia
fit(GaussianProcess, X, Y; corr=:residual, noise=:mlhgp)
fit(GaussianProcess, X, Y; corr=:residual, noise=:mlhgp, max_iter=30, tol=1e-5)
```
"""
struct ResidualPCAMLHGP{T <: AbstractFloat, P, D} <: HeteroscedasticGP{T}
    std::ZScoreTransform{T, Vector{T}}
    W::Matrix{T}                                # D×K noise PCA loadings
    λ_pc::Vector{T}                             # K retained noise eigenvalues
    λ_res::Vector{T}                            # D per-output residual noise variances
    trend::Vector{SOHomoscedasticGP{T, P}}    # D refitted output trend GPs
    noise::Vector{SOMLHGP{T, P}}              # K MLHGP objects (G1_k + G2_k per PC)

    function ResidualPCAMLHGP{T, P, D}(
            std::ZScoreTransform{T, Vector{T}},
            W::Matrix{T},
            λ_pc::Vector{T},
            λ_res::Vector{T},
            trend::Vector{SOHomoscedasticGP{T, P}},
            noise::Vector{SOMLHGP{T, P}},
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
        trend::Vector{SOHomoscedasticGP{T, P}},
        noise::Vector{SOMLHGP{T, P}},
    ) where {T, P}
    D = size(W, 1)
    ResidualPCAMLHGP{T, P, D}(std, W, λ_pc, λ_res, trend, noise)
end

indim(::ResidualPCAMLHGP{T, P}) where {T, P} = P
outdim(::ResidualPCAMLHGP{T, P, D}) where {T, P, D} = D


## FiniteMOGP constructors and callables ##

FiniteMOGP(gp::G, X::AbstractMatrix) where {T, P, D, G <: ResidualPCAMLHGP{T, P, D}} =
    FiniteMOGP{T, P, D, G}(gp, Matrix{T}(X))

(gp::ResidualPCAMLHGP)(X::AbstractMatrix{<:Real}) = FiniteMOGP(gp, X)
(gp::ResidualPCAMLHGP)(x::AbstractVector{<:Real}) = FiniteMOGP(gp, reshape(x, :, 1))
(gp::ResidualPCAMLHGP{T, 1})(x::Real) where {T} = FiniteMOGP(gp, reshape([float(x)], 1, 1))
(gp::ResidualPCAMLHGP{T, 1})(X::AbstractVector{<:Real}) where {T} =
    FiniteMOGP(gp, reshape(float.(X), 1, :))


## Core prediction helper ##
#
# Identical to _rpca_predict except the noise-to-variance conversion:
#   IMLHGP: moment_to_noise_var(mean(gp.noise[k].ρ(X)), v, s_v)
#   MLHGP:  max.(0, exp.(mean(gp.noise[k].noise.ρ(X))))   ← log-variance GP

function _rpca_mlhgp_predict(fgp::FiniteMOGP{T, P, D, <:ResidualPCAMLHGP}) where {T, P, D}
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
    ϵ²_aleat = gp.W .^ 2 * σ²_z .+ gp.λ_res  # D×N

    μ_std = Array{T}(undef, D, N)
    v_epist = Array{T}(undef, D, N)
    for d in 1:D
        fg_full = gp.trend[d].ρ(X, Diagonal(ϵ²_aleat[d, :]))
        μ_std[d, :] = mean(fg_full)
        v_epist[d, :] = max.(0, var(fg_full) .- ϵ²_aleat[d, :])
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

Statistics.mean(fgp::FiniteMOGP{T, P, D, <:ResidualPCAMLHGP}) where {T, P, D} =
    _rpca_mlhgp_predict(fgp)[1]

function Statistics.var(fgp::FiniteMOGP{T, P, D, <:ResidualPCAMLHGP}) where {T, P, D}
    Σ = _rpca_mlhgp_predict(fgp)[2]
    N = size(Σ, 3)
    return stack((diag(@view Σ[:, :, n]) for n in 1:N); dims = 2)
end

Statistics.cov(fgp::FiniteMOGP{T, P, D, <:ResidualPCAMLHGP}) where {T, P, D} =
    _rpca_mlhgp_predict(fgp)[2]

StatsBase.mean_and_cov(fgp::FiniteMOGP{T, P, D, <:ResidualPCAMLHGP}) where {T, P, D} =
    _rpca_mlhgp_predict(fgp)

function Random.rand(
        rng::Random.AbstractRNG,
        fgp::FiniteMOGP{T, P, D, <:ResidualPCAMLHGP},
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


## DualPCAImprovedMLHGP — correlated trend + correlated noise MO GP ##
#
# Extends the Residual-PCA architecture by learning correlations in the TREND separately
# from noise. Uses two PCA decompositions:
#   W (D×K_f): signal basis — PCA on smoothed posterior means F̄ (not raw Y)
#   V (D×K_ϵ): noise basis  — PCA on residuals R (same as ResidualPCAImprovedMLHGP)
#
# Fitting (10 steps):
#   1. Standardize Y → Ỹ
#   2. D HomoscedasticGPs on Ỹ → F̄ (smoothed means)
#   3. Signal PCA on F̄ → W (D×K_f) via pratio_trend threshold
#   4. T = W'Ỹ (K_f×N); K_f HomoscedasticGPs on T rows (initial latent trend fits)
#   5. Ŷ = WT̂; R = Ỹ - Ŷ; center R per row
#   6. Noise PCA on R → V (D×K_ϵ), λ_res via pratio_noise threshold
#   7. Z = V'R; pseudo-targets |Z[k,:]|^v; K_ϵ noise moment GPs
#   8. σ²_z at training pts (K_ϵ×N via moment_to_noise_var)
#   9. Coupling: C = W'V; ϵ²_T[k,n] = (C²σ²_z)[k,n] + (W²)'λ_res[k]  (K_f×N)
#  10. Refit K_f latent trend GPs with diagonal het noise ϵ²_T → final posteriors
#
# Prediction covariance (D×D per point):
#   Σ_std = W diag(σ²_epist_T) W' + V diag(σ²_z) V' + diag(λ_res)
#   Σ = diag(scale) Σ_std diag(scale)
# PSD by construction. Epistemic term rank-K_f, noise term rank-K_ϵ.
#
# Key insight: PCA on smoothed F̄ avoids noise contaminating the signal subspace W,
# allowing W ≠ V (different correlation geometries for trend vs noise). ResidualPCA
# uses D independent trend GPs — equivalent to W = I_D with no signal compression.

"""
    DualPCAImprovedMLHGP{T, P, D}

Correlated heteroscedastic MO GP with separate signal and noise basis decompositions.
Extends [`ResidualPCAImprovedMLHGP`](@ref) by learning trend correlations via a second PCA
on the smoothed posterior means F̄, separating signal directions from noise directions.

Two PCA decompositions:
- **W** (D×K_f): signal basis from PCA of smoothed F̄ (noise-immune)
- **V** (D×K_ϵ): noise basis from PCA of residuals R

Total predictive covariance at x (de-standardized):
```
Σ(x) = diag(σ) [W diag(σ²_epist(x)) Wᵀ + V diag(σ²_z(x)) Vᵀ + diag(λ_res)] diag(σ)
```
PSD by construction; σ²_epist clamped to ≥ 0.

# Fields (noise/signal quantities in *standardized* space)
- `std`   : `ZScoreTransform` fitted row-wise on Y
- `W`     : D×K_f signal PCA loadings (trend basis; `W'W = I_{K_f}`)
- `V`     : D×K_ϵ noise PCA loadings (noise basis; `V'V = I_{K_ϵ}`)
- `λ_f`   : K_f retained signal eigenvalues
- `λ_ϵ`   : K_ϵ retained noise eigenvalues
- `λ_res` : D per-output residual noise variances (from truncated noise PCs)
- `trend` : K_f refitted latent trend `SOHomoscedasticGP`s (het noise via `build_het_post`)
- `noise` : K_ϵ noise moment `SOHomoscedasticGP`s (fit on `|Z[k,:]|^v`)
- `v`     : absolute moment order

# Fit via
```julia
fit(GaussianProcess, X, Y; corr=true)                  # corr=true → DualPCA default
fit(GaussianProcess, X, Y; corr=:dual)                 # explicit
fit(GaussianProcess, X, Y; corr=true, pratio_trend=0.9, pratio_noise=0.95)
```

# Limitations
- W and V are fixed: cannot represent rotating correlation structures.
- Rank-K_f epistemic covariance: uncertainty is limited to K_f retained signal directions.
- More GP fits than ResidualPCA when K_f ≈ D (D + 2K_f + K_ϵ vs 2D + K_ϵ).
"""
struct DualPCAImprovedMLHGP{T <: AbstractFloat, P, D} <: HeteroscedasticGP{T}
    std::ZScoreTransform{T, Vector{T}}
    W::Matrix{T}      # D×K_f signal PCA loadings
    V::Matrix{T}      # D×K_ϵ noise PCA loadings
    λ_f::Vector{T}    # K_f retained signal eigenvalues
    λ_ϵ::Vector{T}    # K_ϵ retained noise eigenvalues
    λ_res::Vector{T}  # D per-output residual noise variances
    trend::Vector{SOHomoscedasticGP{T, P}}  # K_f refitted latent trend GPs
    noise::Vector{SOHomoscedasticGP{T, P}}  # K_ϵ noise moment GPs

    v::Int            # absolute moment order

    function DualPCAImprovedMLHGP{T, P, D}(
            std::ZScoreTransform{T, Vector{T}},
            W::Matrix{T},
            V::Matrix{T},
            λ_f::Vector{T},
            λ_ϵ::Vector{T},
            λ_res::Vector{T},
            trend::Vector{SOHomoscedasticGP{T, P}},
            noise::Vector{SOHomoscedasticGP{T, P}},
            v::Int,
        ) where {T, P, D}
        K_f = length(trend)
        K_ϵ = length(noise)
        size(W) == (D, K_f) || throw(DimensionMismatch("W must be $(D)×$(K_f), got $(size(W))"))
        size(V) == (D, K_ϵ) || throw(DimensionMismatch("V must be $(D)×$(K_ϵ), got $(size(V))"))
        length(λ_f) == K_f || throw(DimensionMismatch("λ_f must have length $K_f"))
        length(λ_ϵ) == K_ϵ || throw(DimensionMismatch("λ_ϵ must have length $K_ϵ"))
        length(λ_res) == D || throw(DimensionMismatch("λ_res must have length $D"))
        v > 0 || throw(ArgumentError("moment order v must be positive, got $v"))
        return new{T, P, D}(std, W, V, λ_f, λ_ϵ, λ_res, trend, noise, v)
    end
end

function DualPCAImprovedMLHGP(
        std::ZScoreTransform{T, Vector{T}},
        W::Matrix{T},
        V::Matrix{T},
        λ_f::Vector{T},
        λ_ϵ::Vector{T},
        λ_res::Vector{T},
        trend::Vector{SOHomoscedasticGP{T, P}},
        noise::Vector{SOHomoscedasticGP{T, P}},
        v::Int,
    ) where {T, P}
    D = size(W, 1)
    DualPCAImprovedMLHGP{T, P, D}(std, W, V, λ_f, λ_ϵ, λ_res, trend, noise, v)
end

indim(::DualPCAImprovedMLHGP{T, P}) where {T, P} = P
outdim(::DualPCAImprovedMLHGP{T, P, D}) where {T, P, D} = D


## FiniteMOGP constructors and callables ##

FiniteMOGP(gp::G, X::AbstractMatrix) where {T, P, D, G <: DualPCAImprovedMLHGP{T, P, D}} =
    FiniteMOGP{T, P, D, G}(gp, Matrix{T}(X))

(gp::DualPCAImprovedMLHGP)(X::AbstractMatrix{<:Real}) = FiniteMOGP(gp, X)
(gp::DualPCAImprovedMLHGP)(x::AbstractVector{<:Real}) = FiniteMOGP(gp, reshape(x, :, 1))
(gp::DualPCAImprovedMLHGP{T, 1})(x::Real) where {T} =
    FiniteMOGP(gp, reshape([float(x)], 1, 1))
(gp::DualPCAImprovedMLHGP{T, 1})(X::AbstractVector{<:Real}) where {T} =
    FiniteMOGP(gp, reshape(float.(X), 1, :))


## Core prediction helper ##
#
# Returns (μ, Σ) where:
#   μ : D×N mean in original units
#   Σ : D×D×N covariance in original units
#
# Σ_std[:,:,n] = W diag(σ²_epist_T[:,n]) W' + V diag(σ²_z[:,n]) V' + diag(λ_res)
#
# σ²_epist_T[k,n] = max(0, var(trend[k](X)) − ϵ²_T[k,n])   [pure epistemic]
# ϵ²_T[k,n] = (C² σ²_z)[k,n] + (W²)' λ_res[k]  where C = W'V   [latent aleatoric]

function _dual_pca_predict(fgp::FiniteMOGP{T, P, D, <:DualPCAImprovedMLHGP}) where {T, P, D}
    gp = fgp.gp
    X = ColVecs(fgp.X)
    K_f = length(gp.trend)
    K_ϵ = length(gp.noise)
    N = length(X)
    scale = gp.std.scale
    s_v = correction_factor(gp.v)

    # Noise moment GPs → per-PC aleatoric variance (K_ϵ × N, standardized)
    σ²_z = stack(
        moment_to_noise_var(mean(gp.noise[k].ρ(X)), gp.v, s_v)
        for k in 1:K_ϵ; dims = 1
    )  # K_ϵ × N

    # Coupling: latent trend noise from noise basis
    # ϵ²_T[k,n] = Σ_j (W'V)[k,j]² σ²_z[j,n] + Σ_d W[d,k]² λ_res[d]
    C = gp.W' * gp.V                    # K_f × K_ϵ
    W2_λres = (gp.W .^ 2)' * gp.λ_res  # K_f (per-PC residual contribution)
    ϵ²_T = C .^ 2 * σ²_z .+ W2_λres    # K_f × N

    # Latent trend GP predictions: mean + epistemic variance
    μ_T = Array{T}(undef, K_f, N)
    σ²_epist_T = Array{T}(undef, K_f, N)
    for k in 1:K_f
        fg_k = gp.trend[k].ρ(X, Diagonal(ϵ²_T[k, :]))
        μ_T[k, :] = mean(fg_k)
        σ²_epist_T[k, :] = max.(0, var(fg_k) .- ϵ²_T[k, :])
    end

    # Output-space mean (de-standardized)
    μ = (gp.W * μ_T) .* scale .+ gp.std.mean  # D × N

    # Full D×D×N covariance in original units
    Σ = Array{T}(undef, D, D, N)
    @inbounds for n in 1:N
        Σ_std = gp.W * Diagonal(σ²_epist_T[:, n]) * gp.W' .+
                gp.V * Diagonal(σ²_z[:, n]) * gp.V'
        for d in 1:D
            Σ_std[d, d] += gp.λ_res[d]
        end
        for d1 in 1:D, d2 in 1:D
            Σ[d1, d2, n] = Σ_std[d1, d2] * scale[d1] * scale[d2]
        end
    end

    return μ, Σ
end


## Statistics ##

Statistics.mean(fgp::FiniteMOGP{T, P, D, <:DualPCAImprovedMLHGP}) where {T, P, D} =
    _dual_pca_predict(fgp)[1]

function Statistics.var(fgp::FiniteMOGP{T, P, D, <:DualPCAImprovedMLHGP}) where {T, P, D}
    Σ = _dual_pca_predict(fgp)[2]
    N = size(Σ, 3)
    return stack((diag(@view Σ[:, :, n]) for n in 1:N); dims = 2)  # D×N
end

"""
    cov(fgp::FiniteMOGP{<:DualPCAImprovedMLHGP}) -> D×D×N

Per-query full predictive covariance. Epistemic term `W diag(σ²_epist) Wᵀ` is rank-K_f;
noise term `V diag(σ²_z) Vᵀ + diag(λ_res)` matches the ResidualPCA structure.
"""
Statistics.cov(fgp::FiniteMOGP{T, P, D, <:DualPCAImprovedMLHGP}) where {T, P, D} =
    _dual_pca_predict(fgp)[2]

StatsBase.mean_and_cov(fgp::FiniteMOGP{T, P, D, <:DualPCAImprovedMLHGP}) where {T, P, D} =
    _dual_pca_predict(fgp)

function Random.rand(
        rng::Random.AbstractRNG,
        fgp::FiniteMOGP{T, P, D, <:DualPCAImprovedMLHGP},
    ) where {T, P, D}
    gp = fgp.gp
    X = ColVecs(fgp.X)
    K_f = length(gp.trend)
    K_ϵ = length(gp.noise)
    N = length(X)
    scale = gp.std.scale
    s_v = correction_factor(gp.v)

    σ²_z = stack(
        moment_to_noise_var(mean(gp.noise[k].ρ(X)), gp.v, s_v)
        for k in 1:K_ϵ; dims = 1
    )  # K_ϵ × N

    # Epistemic latent trend samples (noiseless posterior, tiny jitter for stability)
    t̃ = Array{T}(undef, K_f, N)
    for k in 1:K_f
        t̃[k, :] = rand(rng, gp.trend[k].ρ(X, T(1e-10)))
    end
    f̃ = gp.W * t̃  # D × N — epistemic component

    # Shared latent noise (K_ϵ × N)
    z = randn(rng, T, K_ϵ, N) .* sqrt.(σ²_z)

    # Per-output residual noise (D × N)
    δ = randn(rng, T, D, N) .* reshape(sqrt.(gp.λ_res), :, 1)

    Ỹ_samp = f̃ .+ gp.V * z .+ δ
    return Ỹ_samp .* scale .+ gp.std.mean
end


## DualPCAMLHGP — DualPCA architecture with iterative MLHGP noise ##
#
# Identical to DualPCAImprovedMLHGP except per-PC noise is estimated by the iterative
# MLHGP EM loop (Kersting 2007) instead of the one-pass IMLHGP moment estimator — the
# same relationship ResidualPCAMLHGP has to ResidualPCAImprovedMLHGP. σ²_z is recovered
# from the log-variance GP (`noise[k].noise`) rather than a |Z|^v moment GP, so there is
# no `v` field.

"""
    DualPCAMLHGP{T, P, D}

Correlated heteroscedastic MO GP with separate signal/noise bases (like
[`DualPCAImprovedMLHGP`](@ref)) but per-PC noise inferred by the iterative MLHGP EM loop
(Kersting et al. 2007) instead of the one-pass improved-MLHGP moment estimator.

Total predictive covariance at x (de-standardized):
```
Σ(x) = diag(σ) [W diag(σ²_epist(x)) Wᵀ + V diag(σ²_z(x)) Vᵀ + diag(λ_res)] diag(σ)
```
where σ²_z is read from each PC's log-variance GP: `σ²_z,k(x) = max(0, exp(mean(noise[k].noise.ρ(x))))`.

# Fields
- `std`   : `ZScoreTransform` fitted row-wise on Y
- `W`     : D×K_f signal PCA loadings (trend basis)
- `V`     : D×K_ϵ noise PCA loadings (noise basis)
- `λ_f`   : K_f retained signal eigenvalues
- `λ_ϵ`   : K_ϵ retained noise eigenvalues
- `λ_res` : D per-output residual noise variances
- `trend` : K_f refitted latent trend `SOHomoscedasticGP`s (het noise via `build_het_post`)
- `noise` : K_ϵ `SOMLHGP`s — MLHGP fit on each PC residual series

# Fit via
```julia
fit(GaussianProcess, X, Y; corr=:dual, noise=:mlhgp)
```
"""
struct DualPCAMLHGP{T <: AbstractFloat, P, D} <: HeteroscedasticGP{T}
    std::ZScoreTransform{T, Vector{T}}
    W::Matrix{T}      # D×K_f signal PCA loadings
    V::Matrix{T}      # D×K_ϵ noise PCA loadings
    λ_f::Vector{T}    # K_f retained signal eigenvalues
    λ_ϵ::Vector{T}    # K_ϵ retained noise eigenvalues
    λ_res::Vector{T}  # D per-output residual noise variances
    trend::Vector{SOHomoscedasticGP{T, P}}  # K_f refitted latent trend GPs
    noise::Vector{SOMLHGP{T, P}}            # K_ϵ MLHGP noise objects

    function DualPCAMLHGP{T, P, D}(
            std::ZScoreTransform{T, Vector{T}},
            W::Matrix{T},
            V::Matrix{T},
            λ_f::Vector{T},
            λ_ϵ::Vector{T},
            λ_res::Vector{T},
            trend::Vector{SOHomoscedasticGP{T, P}},
            noise::Vector{SOMLHGP{T, P}},
        ) where {T, P, D}
        K_f = length(trend)
        K_ϵ = length(noise)
        size(W) == (D, K_f) || throw(DimensionMismatch("W must be $(D)×$(K_f), got $(size(W))"))
        size(V) == (D, K_ϵ) || throw(DimensionMismatch("V must be $(D)×$(K_ϵ), got $(size(V))"))
        length(λ_f) == K_f || throw(DimensionMismatch("λ_f must have length $K_f"))
        length(λ_ϵ) == K_ϵ || throw(DimensionMismatch("λ_ϵ must have length $K_ϵ"))
        length(λ_res) == D || throw(DimensionMismatch("λ_res must have length $D"))
        return new{T, P, D}(std, W, V, λ_f, λ_ϵ, λ_res, trend, noise)
    end
end

function DualPCAMLHGP(
        std::ZScoreTransform{T, Vector{T}},
        W::Matrix{T},
        V::Matrix{T},
        λ_f::Vector{T},
        λ_ϵ::Vector{T},
        λ_res::Vector{T},
        trend::Vector{SOHomoscedasticGP{T, P}},
        noise::Vector{SOMLHGP{T, P}},
    ) where {T, P}
    D = size(W, 1)
    DualPCAMLHGP{T, P, D}(std, W, V, λ_f, λ_ϵ, λ_res, trend, noise)
end

indim(::DualPCAMLHGP{T, P}) where {T, P} = P
outdim(::DualPCAMLHGP{T, P, D}) where {T, P, D} = D

FiniteMOGP(gp::G, X::AbstractMatrix) where {T, P, D, G <: DualPCAMLHGP{T, P, D}} =
    FiniteMOGP{T, P, D, G}(gp, Matrix{T}(X))

(gp::DualPCAMLHGP)(X::AbstractMatrix{<:Real}) = FiniteMOGP(gp, X)
(gp::DualPCAMLHGP)(x::AbstractVector{<:Real}) = FiniteMOGP(gp, reshape(x, :, 1))
(gp::DualPCAMLHGP{T, 1})(x::Real) where {T} = FiniteMOGP(gp, reshape([float(x)], 1, 1))
(gp::DualPCAMLHGP{T, 1})(X::AbstractVector{<:Real}) where {T} =
    FiniteMOGP(gp, reshape(float.(X), 1, :))

function _dualmlhgp_predict(fgp::FiniteMOGP{T, P, D, <:DualPCAMLHGP}) where {T, P, D}
    gp = fgp.gp
    X = ColVecs(fgp.X)
    K_f = length(gp.trend)
    K_ϵ = length(gp.noise)
    N = length(X)
    scale = gp.std.scale

    # Log-variance GPs → per-PC aleatoric variance (K_ϵ × N, standardized)
    σ²_z = stack(
        max.(0, exp.(mean(gp.noise[k].noise.ρ(X))))
        for k in 1:K_ϵ; dims = 1
    )  # K_ϵ × N

    # Coupling: latent trend noise from noise basis (same algebra as DualPCAImprovedMLHGP)
    C = gp.W' * gp.V                    # K_f × K_ϵ
    W2_λres = (gp.W .^ 2)' * gp.λ_res  # K_f
    ϵ²_T = C .^ 2 * σ²_z .+ W2_λres    # K_f × N

    μ_T = Array{T}(undef, K_f, N)
    σ²_epist_T = Array{T}(undef, K_f, N)
    for k in 1:K_f
        fg_k = gp.trend[k].ρ(X, Diagonal(ϵ²_T[k, :]))
        μ_T[k, :] = mean(fg_k)
        σ²_epist_T[k, :] = max.(0, var(fg_k) .- ϵ²_T[k, :])
    end

    μ = (gp.W * μ_T) .* scale .+ gp.std.mean  # D × N

    Σ = Array{T}(undef, D, D, N)
    @inbounds for n in 1:N
        Σ_std = gp.W * Diagonal(σ²_epist_T[:, n]) * gp.W' .+
                gp.V * Diagonal(σ²_z[:, n]) * gp.V'
        for d in 1:D
            Σ_std[d, d] += gp.λ_res[d]
        end
        for d1 in 1:D, d2 in 1:D
            Σ[d1, d2, n] = Σ_std[d1, d2] * scale[d1] * scale[d2]
        end
    end

    return μ, Σ
end

Statistics.mean(fgp::FiniteMOGP{T, P, D, <:DualPCAMLHGP}) where {T, P, D} =
    _dualmlhgp_predict(fgp)[1]

function Statistics.var(fgp::FiniteMOGP{T, P, D, <:DualPCAMLHGP}) where {T, P, D}
    Σ = _dualmlhgp_predict(fgp)[2]
    N = size(Σ, 3)
    return stack((diag(@view Σ[:, :, n]) for n in 1:N); dims = 2)  # D×N
end

Statistics.cov(fgp::FiniteMOGP{T, P, D, <:DualPCAMLHGP}) where {T, P, D} =
    _dualmlhgp_predict(fgp)[2]

StatsBase.mean_and_cov(fgp::FiniteMOGP{T, P, D, <:DualPCAMLHGP}) where {T, P, D} =
    _dualmlhgp_predict(fgp)

function Random.rand(
        rng::Random.AbstractRNG,
        fgp::FiniteMOGP{T, P, D, <:DualPCAMLHGP},
    ) where {T, P, D}
    gp = fgp.gp
    X = ColVecs(fgp.X)
    K_f = length(gp.trend)
    K_ϵ = length(gp.noise)
    N = length(X)
    scale = gp.std.scale

    σ²_z = stack(
        max.(0, exp.(mean(gp.noise[k].noise.ρ(X))))
        for k in 1:K_ϵ; dims = 1
    )  # K_ϵ × N

    t̃ = Array{T}(undef, K_f, N)
    for k in 1:K_f
        t̃[k, :] = rand(rng, gp.trend[k].ρ(X, T(1e-10)))
    end
    f̃ = gp.W * t̃

    z = randn(rng, T, K_ϵ, N) .* sqrt.(σ²_z)
    δ = randn(rng, T, D, N) .* reshape(sqrt.(gp.λ_res), :, 1)

    Ỹ_samp = f̃ .+ gp.V * z .+ δ
    return Ỹ_samp .* scale .+ gp.std.mean
end


## ResidualPCAHomoscedasticGP — correlated but input-constant noise ##
#
# The Residual-PCA architecture with a *homoscedastic* (input-independent) noise model.
# Since the noise is constant, the per-PC variance is exactly the PCA eigenvalue
# (σ²_z,k = Var(V[:,k]ᵀR) = λ_pc[k]) — no noise-moment GPs, no EM loop, no `v`. The noise
# covariance Σ_noise = V diag(λ_pc) Vᵀ + diag(λ_res) is constant and equals the residual
# sample covariance at pratio=1. Trend GPs carry a constant scalar noise, so they are
# genuine SOHomoscedasticGPs (build_post). The value over Independent is the off-diagonal
# cross-output noise correlation.

"""
    ResidualPCAHomoscedasticGP{T, P, D}

Correlated **homoscedastic** MO GP: residual PCA captures cross-output noise correlation
while the per-output noise magnitude is constant in the input. Simplest member of the
Residual-PCA family — the per-PC noise variance is the PCA eigenvalue `λ_pc[k]`.

Predictive covariance at x (de-standardized):
```
Σ(x) = diag(σ) [V diag(λ_pc) Vᵀ + diag(λ_res) + diag(epistemic(x))] diag(σ)
```
The noise part is input-independent; only `epistemic(x)` varies with x.

# Fields
- `std`   : `ZScoreTransform` fitted row-wise on Y
- `W`     : D×K noise PCA loadings (`W'W = I_K`)
- `λ_pc`  : K retained noise eigenvalues = constant per-PC noise variances
- `λ_res` : D per-output residual noise variances (from discarded PCs)
- `trend` : D refitted `SOHomoscedasticGP`s (constant scalar noise `[Σ̂_R]_dd`)

# Fit via
```julia
fit(GaussianProcess, X, Y; corr=:residual, noise=:homoscedastic)
```
"""
struct ResidualPCAHomoscedasticGP{T <: AbstractFloat, P, D} <: HomoscedasticGP{T}
    std::ZScoreTransform{T, Vector{T}}
    W::Matrix{T}                             # D×K noise PCA loadings
    λ_pc::Vector{T}                          # K constant per-PC noise variances
    λ_res::Vector{T}                         # D per-output residual noise variances
    trend::Vector{SOHomoscedasticGP{T, P}}  # D refitted trend GPs (constant noise)

    function ResidualPCAHomoscedasticGP{T, P, D}(
            std::ZScoreTransform{T, Vector{T}},
            W::Matrix{T},
            λ_pc::Vector{T},
            λ_res::Vector{T},
            trend::Vector{SOHomoscedasticGP{T, P}},
        ) where {T, P, D}
        K = length(λ_pc)
        size(W) == (D, K) || throw(DimensionMismatch("W must be $(D)×$(K), got $(size(W))"))
        length(λ_res) == D || throw(DimensionMismatch("λ_res must have length $D"))
        length(trend) == D || throw(DimensionMismatch("need $D trend GPs"))
        return new{T, P, D}(std, W, λ_pc, λ_res, trend)
    end
end

function ResidualPCAHomoscedasticGP(
        std::ZScoreTransform{T, Vector{T}},
        W::Matrix{T},
        λ_pc::Vector{T},
        λ_res::Vector{T},
        trend::Vector{SOHomoscedasticGP{T, P}},
    ) where {T, P}
    D = size(W, 1)
    ResidualPCAHomoscedasticGP{T, P, D}(std, W, λ_pc, λ_res, trend)
end

indim(::ResidualPCAHomoscedasticGP{T, P}) where {T, P} = P
outdim(::ResidualPCAHomoscedasticGP{T, P, D}) where {T, P, D} = D

FiniteMOGP(gp::G, X::AbstractMatrix) where {T, P, D, G <: ResidualPCAHomoscedasticGP{T, P, D}} =
    FiniteMOGP{T, P, D, G}(gp, Matrix{T}(X))

(gp::ResidualPCAHomoscedasticGP)(X::AbstractMatrix{<:Real}) = FiniteMOGP(gp, X)
(gp::ResidualPCAHomoscedasticGP)(x::AbstractVector{<:Real}) = FiniteMOGP(gp, reshape(x, :, 1))
(gp::ResidualPCAHomoscedasticGP{T, 1})(x::Real) where {T} =
    FiniteMOGP(gp, reshape([float(x)], 1, 1))
(gp::ResidualPCAHomoscedasticGP{T, 1})(X::AbstractVector{<:Real}) where {T} =
    FiniteMOGP(gp, reshape(float.(X), 1, :))

function _rpca_hom_predict(fgp::FiniteMOGP{T, P, D, <:ResidualPCAHomoscedasticGP}) where {T, P, D}
    gp = fgp.gp
    X = ColVecs(fgp.X)
    N = length(X)
    scale = gp.std.scale

    # Constant per-output aleatoric noise (standardized): [V diag(λ_pc) Vᵀ + diag(λ_res)]_dd
    ϵ²_aleat = gp.W .^ 2 * gp.λ_pc .+ gp.λ_res  # D-vector, input-independent

    μ_std = Array{T}(undef, D, N)
    v_epist = Array{T}(undef, D, N)
    for d in 1:D
        fg_full = gp.trend[d].ρ(X, ϵ²_aleat[d])   # scalar (isotropic) noise
        μ_std[d, :] = mean(fg_full)
        v_epist[d, :] = max.(0, var(fg_full) .- ϵ²_aleat[d])
    end

    μ = μ_std .* scale .+ gp.std.mean  # D×N

    # Constant noise covariance (standardized), computed once
    Σ_noise_std = gp.W * Diagonal(gp.λ_pc) * gp.W'
    for d in 1:D
        Σ_noise_std[d, d] += gp.λ_res[d]
    end

    Σ = Array{T}(undef, D, D, N)
    @inbounds for n in 1:N
        Σ_std = copy(Σ_noise_std)
        for d in 1:D
            Σ_std[d, d] += v_epist[d, n]
        end
        for d1 in 1:D, d2 in 1:D
            Σ[d1, d2, n] = Σ_std[d1, d2] * scale[d1] * scale[d2]
        end
    end

    return μ, Σ
end

Statistics.mean(fgp::FiniteMOGP{T, P, D, <:ResidualPCAHomoscedasticGP}) where {T, P, D} =
    _rpca_hom_predict(fgp)[1]

function Statistics.var(fgp::FiniteMOGP{T, P, D, <:ResidualPCAHomoscedasticGP}) where {T, P, D}
    Σ = _rpca_hom_predict(fgp)[2]
    N = size(Σ, 3)
    return stack((diag(@view Σ[:, :, n]) for n in 1:N); dims = 2)
end

Statistics.cov(fgp::FiniteMOGP{T, P, D, <:ResidualPCAHomoscedasticGP}) where {T, P, D} =
    _rpca_hom_predict(fgp)[2]

StatsBase.mean_and_cov(fgp::FiniteMOGP{T, P, D, <:ResidualPCAHomoscedasticGP}) where {T, P, D} =
    _rpca_hom_predict(fgp)

function Random.rand(
        rng::Random.AbstractRNG,
        fgp::FiniteMOGP{T, P, D, <:ResidualPCAHomoscedasticGP},
    ) where {T, P, D}
    gp = fgp.gp
    X = ColVecs(fgp.X)
    K = length(gp.λ_pc)
    N = length(X)
    scale = gp.std.scale

    f̃ = Array{T}(undef, D, N)
    for d in 1:D
        f̃[d, :] = rand(rng, gp.trend[d].ρ(X, T(1e-10)))
    end

    z = randn(rng, T, K, N) .* sqrt.(gp.λ_pc)
    δ = randn(rng, T, D, N) .* reshape(sqrt.(gp.λ_res), :, 1)

    Ỹ_samp = f̃ .+ gp.W * z .+ δ
    return Ỹ_samp .* scale .+ gp.std.mean
end


## DualPCAHomoscedasticGP — correlated trend + correlated constant noise ##
#
# The DualPCA architecture with a homoscedastic noise model. σ²_z,k = λ_ϵ[k] (constant),
# so the coupling term ϵ²_T is constant, latent trend GPs carry constant scalar noise, and
# the noise covariance V diag(λ_ϵ) Vᵀ + diag(λ_res) is input-independent. Epistemic
# uncertainty W diag(σ²_epist(x)) Wᵀ (rank K_f) still varies with x.

"""
    DualPCAHomoscedasticGP{T, P, D}

Correlated **homoscedastic** MO GP with separate signal (W) and noise (V) bases. Combines
DualPCA trend compression with a constant (input-independent) correlated noise model whose
per-PC variances are the noise eigenvalues `λ_ϵ`.

Predictive covariance at x (de-standardized):
```
Σ(x) = diag(σ) [W diag(σ²_epist(x)) Wᵀ + V diag(λ_ϵ) Vᵀ + diag(λ_res)] diag(σ)
```

# Fields
- `std`   : `ZScoreTransform` fitted row-wise on Y
- `W`     : D×K_f signal PCA loadings (trend basis)
- `V`     : D×K_ϵ noise PCA loadings (noise basis)
- `λ_f`   : K_f retained signal eigenvalues
- `λ_ϵ`   : K_ϵ retained noise eigenvalues = constant per-PC noise variances
- `λ_res` : D per-output residual noise variances
- `trend` : K_f refitted latent trend `SOHomoscedasticGP`s (constant scalar noise)

# Fit via
```julia
fit(GaussianProcess, X, Y; corr=:dual, noise=:homoscedastic)
```
"""
struct DualPCAHomoscedasticGP{T <: AbstractFloat, P, D} <: HomoscedasticGP{T}
    std::ZScoreTransform{T, Vector{T}}
    W::Matrix{T}      # D×K_f signal PCA loadings
    V::Matrix{T}      # D×K_ϵ noise PCA loadings
    λ_f::Vector{T}    # K_f retained signal eigenvalues
    λ_ϵ::Vector{T}    # K_ϵ constant per-PC noise variances
    λ_res::Vector{T}  # D per-output residual noise variances
    trend::Vector{SOHomoscedasticGP{T, P}}  # K_f refitted latent trend GPs (constant noise)

    function DualPCAHomoscedasticGP{T, P, D}(
            std::ZScoreTransform{T, Vector{T}},
            W::Matrix{T},
            V::Matrix{T},
            λ_f::Vector{T},
            λ_ϵ::Vector{T},
            λ_res::Vector{T},
            trend::Vector{SOHomoscedasticGP{T, P}},
        ) where {T, P, D}
        K_f = length(trend)
        K_ϵ = length(λ_ϵ)
        size(W) == (D, K_f) || throw(DimensionMismatch("W must be $(D)×$(K_f), got $(size(W))"))
        size(V) == (D, K_ϵ) || throw(DimensionMismatch("V must be $(D)×$(K_ϵ), got $(size(V))"))
        length(λ_f) == K_f || throw(DimensionMismatch("λ_f must have length $K_f"))
        length(λ_res) == D || throw(DimensionMismatch("λ_res must have length $D"))
        return new{T, P, D}(std, W, V, λ_f, λ_ϵ, λ_res, trend)
    end
end

function DualPCAHomoscedasticGP(
        std::ZScoreTransform{T, Vector{T}},
        W::Matrix{T},
        V::Matrix{T},
        λ_f::Vector{T},
        λ_ϵ::Vector{T},
        λ_res::Vector{T},
        trend::Vector{SOHomoscedasticGP{T, P}},
    ) where {T, P}
    D = size(W, 1)
    DualPCAHomoscedasticGP{T, P, D}(std, W, V, λ_f, λ_ϵ, λ_res, trend)
end

indim(::DualPCAHomoscedasticGP{T, P}) where {T, P} = P
outdim(::DualPCAHomoscedasticGP{T, P, D}) where {T, P, D} = D

FiniteMOGP(gp::G, X::AbstractMatrix) where {T, P, D, G <: DualPCAHomoscedasticGP{T, P, D}} =
    FiniteMOGP{T, P, D, G}(gp, Matrix{T}(X))

(gp::DualPCAHomoscedasticGP)(X::AbstractMatrix{<:Real}) = FiniteMOGP(gp, X)
(gp::DualPCAHomoscedasticGP)(x::AbstractVector{<:Real}) = FiniteMOGP(gp, reshape(x, :, 1))
(gp::DualPCAHomoscedasticGP{T, 1})(x::Real) where {T} =
    FiniteMOGP(gp, reshape([float(x)], 1, 1))
(gp::DualPCAHomoscedasticGP{T, 1})(X::AbstractVector{<:Real}) where {T} =
    FiniteMOGP(gp, reshape(float.(X), 1, :))

function _dual_hom_predict(fgp::FiniteMOGP{T, P, D, <:DualPCAHomoscedasticGP}) where {T, P, D}
    gp = fgp.gp
    X = ColVecs(fgp.X)
    K_f = length(gp.trend)
    N = length(X)
    scale = gp.std.scale

    # Constant per-PC noise = noise eigenvalues
    σ²_z = gp.λ_ϵ   # K_ϵ-vector, input-independent

    # Coupling → constant latent trend noise
    C = gp.W' * gp.V                    # K_f × K_ϵ
    W2_λres = (gp.W .^ 2)' * gp.λ_res  # K_f
    ϵ²_T = C .^ 2 * σ²_z .+ W2_λres    # K_f-vector

    μ_T = Array{T}(undef, K_f, N)
    σ²_epist_T = Array{T}(undef, K_f, N)
    for k in 1:K_f
        fg_k = gp.trend[k].ρ(X, ϵ²_T[k])   # scalar (isotropic) noise
        μ_T[k, :] = mean(fg_k)
        σ²_epist_T[k, :] = max.(0, var(fg_k) .- ϵ²_T[k])
    end

    μ = (gp.W * μ_T) .* scale .+ gp.std.mean  # D×N

    # Constant noise covariance (standardized), computed once
    Σ_noise_std = gp.V * Diagonal(gp.λ_ϵ) * gp.V'
    for d in 1:D
        Σ_noise_std[d, d] += gp.λ_res[d]
    end

    Σ = Array{T}(undef, D, D, N)
    @inbounds for n in 1:N
        Σ_std = gp.W * Diagonal(σ²_epist_T[:, n]) * gp.W' .+ Σ_noise_std
        for d1 in 1:D, d2 in 1:D
            Σ[d1, d2, n] = Σ_std[d1, d2] * scale[d1] * scale[d2]
        end
    end

    return μ, Σ
end

Statistics.mean(fgp::FiniteMOGP{T, P, D, <:DualPCAHomoscedasticGP}) where {T, P, D} =
    _dual_hom_predict(fgp)[1]

function Statistics.var(fgp::FiniteMOGP{T, P, D, <:DualPCAHomoscedasticGP}) where {T, P, D}
    Σ = _dual_hom_predict(fgp)[2]
    N = size(Σ, 3)
    return stack((diag(@view Σ[:, :, n]) for n in 1:N); dims = 2)
end

Statistics.cov(fgp::FiniteMOGP{T, P, D, <:DualPCAHomoscedasticGP}) where {T, P, D} =
    _dual_hom_predict(fgp)[2]

StatsBase.mean_and_cov(fgp::FiniteMOGP{T, P, D, <:DualPCAHomoscedasticGP}) where {T, P, D} =
    _dual_hom_predict(fgp)

function Random.rand(
        rng::Random.AbstractRNG,
        fgp::FiniteMOGP{T, P, D, <:DualPCAHomoscedasticGP},
    ) where {T, P, D}
    gp = fgp.gp
    X = ColVecs(fgp.X)
    K_f = length(gp.trend)
    K_ϵ = length(gp.λ_ϵ)
    N = length(X)
    scale = gp.std.scale

    t̃ = Array{T}(undef, K_f, N)
    for k in 1:K_f
        t̃[k, :] = rand(rng, gp.trend[k].ρ(X, T(1e-10)))
    end
    f̃ = gp.W * t̃

    z = randn(rng, T, K_ϵ, N) .* sqrt.(gp.λ_ϵ)
    δ = randn(rng, T, D, N) .* reshape(sqrt.(gp.λ_res), :, 1)

    Ỹ_samp = f̃ .+ gp.V * z .+ δ
    return Ỹ_samp .* scale .+ gp.std.mean
end


## MO union alias ##
#
# Defined here (after all ResidualPCA*/DualPCA* types) so it can include them alongside
# the three abstract family types.

"""
    MOGaussianProcess

Union of all multi-output (MO) GP types, both the abstract family types
([`MOHomoscedasticGP`](@ref), [`MOMLHGP`](@ref), [`MOImprovedMLHGP`](@ref))
and the concrete correlated types ([`ResidualPCAImprovedMLHGP`](@ref),
[`ResidualPCAMLHGP`](@ref), [`DualPCAImprovedMLHGP`](@ref), [`DualPCAMLHGP`](@ref),
[`ResidualPCAHomoscedasticGP`](@ref), [`DualPCAHomoscedasticGP`](@ref)).

Useful for dispatch and `isa` checks across all MO GPs:

```julia
gp isa MOGaussianProcess   # true for any MO GP
```
"""
const MOGaussianProcess = Union{
    MOHomoscedasticGP, MOMLHGP, MOImprovedMLHGP,
    ResidualPCAImprovedMLHGP, ResidualPCAMLHGP, DualPCAImprovedMLHGP,
    DualPCAMLHGP, ResidualPCAHomoscedasticGP, DualPCAHomoscedasticGP,
}
