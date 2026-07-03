## DualPCAImprovedMLHGP — correlated signal + correlated noise MO GP ##
#
# Extends the Residual-PCA architecture by learning correlations in the SIGNAL separately
# from noise. Uses two PCA decompositions:
#   V (D×K_f): signal basis — PCA on smoothed posterior means F̄ (not raw Y)
#   W (D×K_ϵ): noise basis  — PCA on residuals R (same as ResidualPCAImprovedMLHGP)
#
# Fitting (10 steps):
#   1. Standardize Y → Ỹ
#   2. D HomoscedasticGPs on Ỹ → F̄ (smoothed means)
#   3. Signal PCA on F̄ → V (D×K_f) via pratio_signal threshold
#   4. T = V'Ỹ (K_f×N); K_f HomoscedasticGPs on T rows (initial latent signal fits)
#   5. Ŷ = VT̂; R = Ỹ - Ŷ; center R per row
#   6. Noise PCA on R → W (D×K_ϵ), λ_res via pratio_noise threshold
#   7. Z = W'R; pseudo-targets |Z[k,:]|^v; K_ϵ noise moment GPs
#   8. σ²_z at training pts (K_ϵ×N via moment_to_noise_var)
#   9. Coupling: C = V'W; ϵ²_T[k,n] = (C²σ²_z)[k,n] + (V²)'λ_res[k]  (K_f×N)
#  10. Refit K_f latent signal GPs with diagonal het noise ϵ²_T → final posteriors
#
# Prediction covariance (D×D per point):
#   Σ_std = V diag(σ²_epist_T) V' + W diag(σ²_z) W' + diag(λ_res)
#   Σ = diag(scale) Σ_std diag(scale)
# PSD by construction. Epistemic term rank-K_f, noise term rank-K_ϵ.
#
# Key insight: PCA on smoothed F̄ avoids noise contaminating the signal subspace V,
# allowing V ≠ W (different correlation geometries for signal vs noise). ResidualPCA
# uses D independent signal GPs — equivalent to V = I_D with no signal compression.

"""
    DualPCAImprovedMLHGP{T, P, D}

Correlated heteroscedastic MO GP with separate signal and noise basis decompositions.
Extends [`ResidualPCAImprovedMLHGP`](@ref) by learning signal correlations via a second PCA
on the smoothed posterior means F̄, separating signal directions from noise directions.

Two PCA decompositions:
- **V** (D×K_f): signal basis from PCA of smoothed F̄ (noise-immune)
- **W** (D×K_ϵ): noise basis from PCA of residuals R

Total predictive covariance at x (de-standardized):
```
Σ(x) = diag(σ) [V diag(σ²_epist(x)) Wᵀ + W diag(σ²_z(x)) Vᵀ + diag(λ_res)] diag(σ)
```
PSD by construction; σ²_epist clamped to ≥ 0.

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
- V and W are fixed: cannot represent rotating correlation structures.
- Rank-K_f epistemic covariance: uncertainty is limited to K_f retained signal directions.
- More GP fits than ResidualPCA when K_f ≈ D (D + 2K_f + K_ϵ vs 2D + K_ϵ).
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
            v::Int,
        ) where {T, P, D}
        K_f = length(signal)
        K_ϵ = length(noise)
        size(V) == (D, K_f) || throw(DimensionMismatch("V must be $(D)×$(K_f), got $(size(V))"))
        size(W) == (D, K_ϵ) || throw(DimensionMismatch("W must be $(D)×$(K_ϵ), got $(size(W))"))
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
        v::Int,
    ) where {T, P}
    D = size(V, 1)
    DualPCAImprovedMLHGP{T, P, D}(std, V, W, λ_f, λ_ϵ, λ_res, signal, noise, v)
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
# Σ_std[:,:,n] = V diag(σ²_epist_T[:,n]) V' + W diag(σ²_z[:,n]) W' + diag(λ_res)
#
# σ²_epist_T[k,n] = max(0, var(signal[k](X)) − ϵ²_T[k,n])   [pure epistemic]
# ϵ²_T[k,n] = (C² σ²_z)[k,n] + (V²)' λ_res[k]  where C = V'W   [latent aleatoric]

function _dual_pca_predict(fgp::FiniteMOGP{T, P, D, <:DualPCAImprovedMLHGP}) where {T, P, D}
    gp = fgp.gp
    X = ColVecs(fgp.X)
    K_f = length(gp.signal)
    K_ϵ = length(gp.noise)
    N = length(X)
    scale = gp.std.scale
    s_v = T(correction_factor(gp.v))

    # Noise moment GPs → per-PC aleatoric variance (K_ϵ × N, standardized)
    σ²_z = stack(
        moment_to_noise_var(mean(gp.noise[k].ρ(X)), gp.v, s_v)
        for k in 1:K_ϵ; dims = 1
    )  # K_ϵ × N

    # Coupling: latent signal noise from noise basis
    # ϵ²_T[k,n] = Σ_j (V'W)[k,j]² σ²_z[j,n] + Σ_d V[d,k]² λ_res[d]
    C = gp.V' * gp.W                    # K_f × K_ϵ
    V2_λres = (gp.V .^ 2)' * gp.λ_res  # K_f (per-PC residual contribution)
    ϵ²_T = C .^ 2 * σ²_z .+ V2_λres    # K_f × N

    # Latent signal GP predictions: mean + epistemic variance
    μ_T = Array{T}(undef, K_f, N)
    σ²_epist_T = Array{T}(undef, K_f, N)
    for k in 1:K_f
        fg_k = gp.signal[k].ρ(X, Diagonal(ϵ²_T[k, :]))
        μ_T[k, :] = mean(fg_k)
        σ²_epist_T[k, :] = max.(0, var(fg_k) .- ϵ²_T[k, :])
    end

    # Output-space mean (de-standardized)
    μ = (gp.V * μ_T) .* scale .+ gp.std.mean  # D × N

    # Full D×D×N covariance in original units
    Σ = Array{T}(undef, D, D, N)
    @inbounds for n in 1:N
        Σ_std = gp.V * Diagonal(σ²_epist_T[:, n]) * gp.V' .+
                gp.W * Diagonal(σ²_z[:, n]) * gp.W'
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

Per-query full predictive covariance. Epistemic term `V diag(σ²_epist) Wᵀ` is rank-K_f;
noise term `W diag(σ²_z) Vᵀ + diag(λ_res)` matches the ResidualPCA structure.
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
    K_f = length(gp.signal)
    K_ϵ = length(gp.noise)
    N = length(X)
    scale = gp.std.scale
    s_v = T(correction_factor(gp.v))

    σ²_z = stack(
        moment_to_noise_var(mean(gp.noise[k].ρ(X)), gp.v, s_v)
        for k in 1:K_ϵ; dims = 1
    )  # K_ϵ × N

    # Epistemic latent signal samples (noiseless posterior, tiny jitter for stability)
    t̃ = Array{T}(undef, K_f, N)
    for k in 1:K_f
        t̃[k, :] = rand(rng, gp.signal[k].ρ(X, T(1e-10)))
    end
    f̃ = gp.V * t̃  # D × N — epistemic component

    # Shared latent noise (K_ϵ × N)
    z = randn(rng, T, K_ϵ, N) .* sqrt.(σ²_z)

    # Per-output residual noise (D × N)
    δ = randn(rng, T, D, N) .* reshape(sqrt.(gp.λ_res), :, 1)

    Ỹ_samp = f̃ .+ gp.W * z .+ δ
    return Ỹ_samp .* scale .+ gp.std.mean
end


## DualPCAMLHGP — DualPCA architecture with iterative AbstractMLHGP noise ##
#
# Identical to DualPCAImprovedMLHGP except per-PC noise is estimated by the iterative
# AbstractMLHGP EM loop (Kersting 2007) instead of the one-pass IMLHGP moment estimator — the
# same relationship ResidualPCAMLHGP has to ResidualPCAImprovedMLHGP. σ²_z is recovered
# from the log-variance GP (`noise[k].noise`) rather than a |Z|^v moment GP, so there is
# no `v` field.

"""
    DualPCAMLHGP{T, P, D}

Correlated heteroscedastic MO GP with separate signal/noise bases (like
[`DualPCAImprovedMLHGP`](@ref)) but per-PC noise inferred by the iterative AbstractMLHGP EM loop
(Kersting et al. 2007) instead of the one-pass improved-AbstractMLHGP moment estimator.

Total predictive covariance at x (de-standardized):
```
Σ(x) = diag(σ) [V diag(σ²_epist(x)) Wᵀ + W diag(σ²_z(x)) Vᵀ + diag(λ_res)] diag(σ)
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
            noise::Vector{SOMLHGP{T, P}},
        ) where {T, P, D}
        K_f = length(signal)
        K_ϵ = length(noise)
        size(V) == (D, K_f) || throw(DimensionMismatch("V must be $(D)×$(K_f), got $(size(V))"))
        size(W) == (D, K_ϵ) || throw(DimensionMismatch("W must be $(D)×$(K_ϵ), got $(size(W))"))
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
        noise::Vector{SOMLHGP{T, P}},
    ) where {T, P}
    D = size(V, 1)
    DualPCAMLHGP{T, P, D}(std, V, W, λ_f, λ_ϵ, λ_res, signal, noise)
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
    K_f = length(gp.signal)
    K_ϵ = length(gp.noise)
    N = length(X)
    scale = gp.std.scale

    # Log-variance GPs → per-PC aleatoric variance (K_ϵ × N, standardized)
    σ²_z = stack(
        max.(0, exp.(mean(gp.noise[k].noise.ρ(X))))
        for k in 1:K_ϵ; dims = 1
    )  # K_ϵ × N

    # Coupling: latent signal noise from noise basis (same algebra as DualPCAImprovedMLHGP)
    C = gp.V' * gp.W                    # K_f × K_ϵ
    V2_λres = (gp.V .^ 2)' * gp.λ_res  # K_f
    ϵ²_T = C .^ 2 * σ²_z .+ V2_λres    # K_f × N

    μ_T = Array{T}(undef, K_f, N)
    σ²_epist_T = Array{T}(undef, K_f, N)
    for k in 1:K_f
        fg_k = gp.signal[k].ρ(X, Diagonal(ϵ²_T[k, :]))
        μ_T[k, :] = mean(fg_k)
        σ²_epist_T[k, :] = max.(0, var(fg_k) .- ϵ²_T[k, :])
    end

    μ = (gp.V * μ_T) .* scale .+ gp.std.mean  # D × N

    Σ = Array{T}(undef, D, D, N)
    @inbounds for n in 1:N
        Σ_std = gp.V * Diagonal(σ²_epist_T[:, n]) * gp.V' .+
                gp.W * Diagonal(σ²_z[:, n]) * gp.W'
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
    K_f = length(gp.signal)
    K_ϵ = length(gp.noise)
    N = length(X)
    scale = gp.std.scale

    σ²_z = stack(
        max.(0, exp.(mean(gp.noise[k].noise.ρ(X))))
        for k in 1:K_ϵ; dims = 1
    )  # K_ϵ × N

    t̃ = Array{T}(undef, K_f, N)
    for k in 1:K_f
        t̃[k, :] = rand(rng, gp.signal[k].ρ(X, T(1e-10)))
    end
    f̃ = gp.V * t̃

    z = randn(rng, T, K_ϵ, N) .* sqrt.(σ²_z)
    δ = randn(rng, T, D, N) .* reshape(sqrt.(gp.λ_res), :, 1)

    Ỹ_samp = f̃ .+ gp.W * z .+ δ
    return Ỹ_samp .* scale .+ gp.std.mean
end


## DualPCAHomoscedasticGP — correlated signal + correlated constant noise ##
#
# The DualPCA architecture with a homoscedastic noise model. σ²_z,k = λ_ϵ[k] (constant),
# so the coupling term ϵ²_T is constant, latent signal GPs carry constant scalar noise, and
# the noise covariance W diag(λ_ϵ) Vᵀ + diag(λ_res) is input-independent. Epistemic
# uncertainty V diag(σ²_epist(x)) Wᵀ (rank K_f) still varies with x.

"""
    DualPCAHomoscedasticGP{T, P, D}

Correlated **homoscedastic** MO GP with separate signal (V) and noise (W) bases. Combines
DualPCA signal compression with a constant (input-independent) correlated noise model whose
per-PC variances are the noise eigenvalues `λ_ϵ`.

Predictive covariance at x (de-standardized):
```
Σ(x) = diag(σ) [V diag(σ²_epist(x)) Wᵀ + W diag(λ_ϵ) Vᵀ + diag(λ_res)] diag(σ)
```

# Fields
- `std`   : `ZScoreTransform` fitted row-wise on Y
- `V`     : D×K_f signal PCA loadings (signal basis)
- `W`     : D×K_ϵ noise PCA loadings (noise basis)
- `λ_f`   : K_f retained signal eigenvalues
- `λ_ϵ`   : K_ϵ retained noise eigenvalues = constant per-PC noise variances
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
            signal::Vector{SOHomoscedasticGP{T, P}},
        ) where {T, P, D}
        K_f = length(signal)
        K_ϵ = length(λ_ϵ)
        size(V) == (D, K_f) || throw(DimensionMismatch("V must be $(D)×$(K_f), got $(size(V))"))
        size(W) == (D, K_ϵ) || throw(DimensionMismatch("W must be $(D)×$(K_ϵ), got $(size(W))"))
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
        signal::Vector{SOHomoscedasticGP{T, P}},
    ) where {T, P}
    D = size(V, 1)
    DualPCAHomoscedasticGP{T, P, D}(std, V, W, λ_f, λ_ϵ, λ_res, signal)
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
    K_f = length(gp.signal)
    N = length(X)
    scale = gp.std.scale

    # Constant per-PC noise = noise eigenvalues
    σ²_z = gp.λ_ϵ   # K_ϵ-vector, input-independent

    # Coupling → constant latent signal noise
    C = gp.V' * gp.W                    # K_f × K_ϵ
    V2_λres = (gp.V .^ 2)' * gp.λ_res  # K_f
    ϵ²_T = C .^ 2 * σ²_z .+ V2_λres    # K_f-vector

    μ_T = Array{T}(undef, K_f, N)
    σ²_epist_T = Array{T}(undef, K_f, N)
    for k in 1:K_f
        fg_k = gp.signal[k].ρ(X, ϵ²_T[k])   # scalar (isotropic) noise
        μ_T[k, :] = mean(fg_k)
        σ²_epist_T[k, :] = max.(0, var(fg_k) .- ϵ²_T[k])
    end

    μ = (gp.V * μ_T) .* scale .+ gp.std.mean  # D×N

    # Constant noise covariance (standardized), computed once
    Σ_noise_std = gp.W * Diagonal(gp.λ_ϵ) * gp.W'
    for d in 1:D
        Σ_noise_std[d, d] += gp.λ_res[d]
    end

    Σ = Array{T}(undef, D, D, N)
    @inbounds for n in 1:N
        Σ_std = gp.V * Diagonal(σ²_epist_T[:, n]) * gp.V' .+ Σ_noise_std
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
    K_f = length(gp.signal)
    K_ϵ = length(gp.λ_ϵ)
    N = length(X)
    scale = gp.std.scale

    t̃ = Array{T}(undef, K_f, N)
    for k in 1:K_f
        t̃[k, :] = rand(rng, gp.signal[k].ρ(X, T(1e-10)))
    end
    f̃ = gp.V * t̃

    z = randn(rng, T, K_ϵ, N) .* sqrt.(gp.λ_ϵ)
    δ = randn(rng, T, D, N) .* reshape(sqrt.(gp.λ_res), :, 1)

    Ỹ_samp = f̃ .+ gp.W * z .+ δ
    return Ỹ_samp .* scale .+ gp.std.mean
end


## MO union alias ##
#
# Defined here (after all ResidualPCA*/DualPCA* types) so it can include them alongside
# the three abstract family types.

"""
    MOGaussianProcess

Union of all multi-output (MO) GP types, both the abstract family types
([`AbstractMOHomoscedasticGP`](@ref), [`AbstractMOMLHGP`](@ref), [`AbstractMOImprovedMLHGP`](@ref))
and the concrete correlated types ([`ResidualPCAImprovedMLHGP`](@ref),
[`ResidualPCAMLHGP`](@ref), [`DualPCAImprovedMLHGP`](@ref), [`DualPCAMLHGP`](@ref),
[`ResidualPCAHomoscedasticGP`](@ref), [`DualPCAHomoscedasticGP`](@ref)).

Useful for dispatch and `isa` checks across all MO GPs:

```julia
gp isa MOGaussianProcess   # true for any MO GP
```
"""
const MOGaussianProcess = Union{
    AbstractMOHomoscedasticGP, AbstractMOMLHGP, AbstractMOImprovedMLHGP,
    ResidualPCAImprovedMLHGP, ResidualPCAMLHGP, DualPCAImprovedMLHGP,
    DualPCAMLHGP, ResidualPCAHomoscedasticGP, DualPCAHomoscedasticGP,
}
