## Correlated heteroscedastic MO GP — Residual-PCA Improved AbstractMLHGP ##
#
# Direct multivariate generalization of IMLHGP (Zhang & Ni 2020).
# PCA is applied ONLY to the signal residuals R = Ỹ − μ̂(X), not to the raw data.
# This gives a loading V ≈ eigenvectors of 𝔼[Σ̃(x)] (the noise covariance field),
# directly addressing the "wrong W from signal+noise PCA" failure of PCA applied
# naively to the raw outputs Y.
#
# Algorithm (see docs/src/correlated_heteroscedastic_derivation.md §3):
#   1. Standardize Y → Ỹ; fit D independent HomoscedasticGPs → residuals R
#   2. PCA on R (centered) → V (D×K noise loadings), λ_res
#   3. PC scores Z = V'R; pseudo-targets |z_{k,n}|^v; K noise moment GPs
#   4. Per-point per-output aleatoric noise: ϵ²_d(xₙ) = Σ_k V[d,k]² σ²_{z,k}(xₙ) + λ_res[d]
#   5. Refit D signal GPs with diagonal het noise ϵ²_d → final posteriors
#
# Prediction: noise moment GPs predict σ²_z(x*), signal GPs give posteriors with
# that predicted noise. rand() uses structured sampling to produce correctly
# cross-output-correlated samples via the shared latent noise factor V z(x*).
#
# All GPs are homoscedastic; heteroscedastic noise is recovered algorithmically —
# the same IMLHGP philosophy applied to multivariate data.

"""
    ResidualPCAImprovedMLHGP{T, P, D}

Correlated heteroscedastic MO GP. Applies the Improved AbstractMLHGP noise-estimation
algorithm (Zhang & Ni 2020) to multivariate data by performing PCA on the **residuals**
(not on the raw data), decoupling the noise structure from signal variance.

The noise covariance at any query x is:
`Σ(x) = diag(σ) [V diag(σ²_z(x)) Vᵀ + diag(λ_res) + diag(epistemic)] diag(σ)`

where V (D×K) are the noise principal directions, σ²_{z,k}(x) are the input-dependent
noise variances per PC (from K noise-moment GPs), and epistemic is the signal posterior
variance. PSD by construction; no eigenvalue flooring needed.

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
fit(GaussianProcess, X, Y; corr=ResidualPCA())                    # default noise=ImprovedMLHGP()
fit(GaussianProcess, X, Y; corr=ResidualPCA(pratio=0.95))        # retain 95% noise variance
```

# Limitations
- V is fixed (from marginal noise covariance): cannot represent rotating noise principal
  axes. Exactly correct for factor-structured noise (fixed directions, varying magnitudes).
- Signal GPs are independent per output: shared signal components leak into residuals
  and inflate the noise PCA. See derivation doc §3 for details.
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
            v::Int,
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
        v::Int,
    ) where {T, P}
    D = size(W, 1)
    ResidualPCAImprovedMLHGP{T, P, D}(std, W, λ_pc, λ_res, signal, noise, v)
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
    s_v = T(correction_factor(gp.v))

    # Noise moment GPs → per-PC variance at X (K×N, standardized units)
    σ²_z = stack(
        moment_to_noise_var(mean(gp.noise[k].ρ(X)), gp.v, s_v)
        for k in 1:K; dims = 1
    )  # K×N

    # Per-output aleatoric noise at X (D×N, standardized)
    ϵ²_aleat = gp.W .^ 2 * σ²_z .+ gp.λ_res  # D×N

    # For each output: epistemic from signal posterior (with zero noise → pure posterior var)
    # and mean (with predicted noise → best posterior mean)
    μ_std = Array{T}(undef, D, N)
    v_epist = Array{T}(undef, D, N)
    for d in 1:D
        fg_full = gp.signal[d].ρ(X, Diagonal(ϵ²_aleat[d, :]))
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
    s_v = T(correction_factor(gp.v))

    # Predicted noise per PC at X (K×N)
    σ²_z = stack(
        moment_to_noise_var(mean(gp.noise[k].ρ(X)), gp.v, s_v)
        for k in 1:K; dims = 1
    )

    # Structured sampling: signal + shared factor + residual noise
    # (samples the correct joint distribution across outputs)
    f̃ = Array{T}(undef, D, N)
    for d in 1:D
        # Pure epistemic signal trajectory (tiny noise ≈ zero → no aleatoric contribution)
        f̃[d, :] = rand(rng, gp.signal[d].ρ(X, T(1e-10)))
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


## ResidualPCAMLHGP — iterative AbstractMLHGP variant ##
#
# Same Residual-PCA architecture as ResidualPCAImprovedMLHGP.
# Only Step 3 (PC noise estimation) differs: instead of the one-pass IMLHGP
# moment estimator, each PC uses the iterative AbstractMLHGP EM loop (Kersting 2007,
# Algorithm 1 in Zhang & Ni 2020) to converge jointly on noise variance.
#
# EM loop per PC k (called via fit(AbstractMLHGP, X, Z_k)):
#   Init G1_k = AbstractHomoscedasticGP on Z_k; ϵ² = scalar broadcast
#   Iterate:
#     g²_n = ½[(Z_k[n] − μ_z[n])² + σ²_f[n] + ϵ²_n]
#     G2_k = AbstractHomoscedasticGP on log(max(g², eps))
#     g̃²_n = max(0, exp(mean(G2_k.ρ(X_n))))
#     refit G1_k with Diagonal(g̃²); ϵ² ← g̃²; check convergence
#   Store G2_k (log-variance GP) as noise[k]
# All intermediate GPs are HomoscedasticGPs.

"""
    ResidualPCAMLHGP{T, P, D}

Correlated heteroscedastic MO GP using the iterative AbstractMLHGP (Kersting et al. 2007)
for per-PC noise estimation, within the same Residual-PCA architecture as
[`ResidualPCAImprovedMLHGP`](@ref).

The noise covariance at any query x is (same formula as the IMLHGP variant):
`Σ(x) = diag(σ) [V diag(σ²_z(x)) Vᵀ + diag(λ_res) + diag(epistemic)] diag(σ)`

The difference from [`ResidualPCAImprovedMLHGP`](@ref) is how σ²_z is estimated:
here via the AbstractMLHGP EM loop applied to each PC residual series.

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
fit(GaussianProcess, X, Y; corr=ResidualPCA(), noise=MLHGP())
fit(GaussianProcess, X, Y; corr=ResidualPCA(), noise=MLHGP(max_iter=30, tol=1e-5))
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
            noise::Vector{SOMLHGP{T, P}},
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
        noise::Vector{SOMLHGP{T, P}},
    ) where {T, P}
    D = size(W, 1)
    ResidualPCAMLHGP{T, P, D}(std, W, λ_pc, λ_res, signal, noise)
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
#   AbstractMLHGP:  max.(0, exp.(mean(gp.noise[k].noise.ρ(X))))   ← log-variance GP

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
        fg_full = gp.signal[d].ρ(X, Diagonal(ϵ²_aleat[d, :]))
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
        f̃[d, :] = rand(rng, gp.signal[d].ρ(X, T(1e-10)))
    end

    z = randn(rng, T, K, N) .* sqrt.(σ²_z)
    δ = randn(rng, T, D, N) .* reshape(sqrt.(gp.λ_res), :, 1)
    Ỹ_samp = f̃ .+ gp.W * z .+ δ
    return Ỹ_samp .* scale .+ gp.std.mean
end


## ResidualPCAHomoscedasticGP — correlated but input-constant noise ##
#
# The Residual-PCA architecture with a *homoscedastic* (input-independent) noise model.
# Since the noise is constant, the per-PC variance is exactly the PCA eigenvalue
# (σ²_z,k = Var(V[:,k]ᵀR) = λ_pc[k]) — no noise-moment GPs, no EM loop, no `v`. The noise
# covariance Σ_noise = V diag(λ_pc) Vᵀ + diag(λ_res) is constant and equals the residual
# sample covariance at pratio=1. Signal GPs carry a constant scalar noise, so they are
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
- `signal` : D refitted `SOHomoscedasticGP`s (constant scalar noise `[Σ̂_R]_dd`)

# Fit via
```julia
fit(GaussianProcess, X, Y; corr=ResidualPCA(), noise=Homoscedastic())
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
            signal::Vector{SOHomoscedasticGP{T, P}},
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
        signal::Vector{SOHomoscedasticGP{T, P}},
    ) where {T, P}
    D = size(W, 1)
    ResidualPCAHomoscedasticGP{T, P, D}(std, W, λ_pc, λ_res, signal)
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
        fg_full = gp.signal[d].ρ(X, ϵ²_aleat[d])   # scalar (isotropic) noise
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
        f̃[d, :] = rand(rng, gp.signal[d].ρ(X, T(1e-10)))
    end

    z = randn(rng, T, K, N) .* sqrt.(gp.λ_pc)
    δ = randn(rng, T, D, N) .* reshape(sqrt.(gp.λ_res), :, 1)

    Ỹ_samp = f̃ .+ gp.W * z .+ δ
    return Ỹ_samp .* scale .+ gp.std.mean
end


