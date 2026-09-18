# Extract the D×N per-point diagonal from a D×D×N covariance tensor. Shared by every
# ResidualPCA*/DualPCA* `var` method below, and by their `mean_and_var` overrides (which
# reuse an already-computed `mean_and_cov` tensor instead of rebuilding it separately).
function _diag_stack(Σ::AbstractArray{T, 3}) where {T}
    stack(
        (diag(@view Σ[:, :, n]) for n in axes(Σ, 3)); dims = 2)
end

## Independent ##
#
# All delegate to the inner SO models. Each model returns a Vector{T} (length N)
# for mean/var/rand. stack(...; dims=1) assembles these into a D×N matrix.
#
# Shared helpers avoid repeating the stack logic across the three Independent types.

function _indep_mean(fgp::FiniteMOGP)
    stack(mean(m(ColVecs(fgp.X))) for m in fgp.gp.models; dims = 1)
end
function _indep_var(fgp::FiniteMOGP)
    # AbstractGPs computes posterior var as diag(K) - diag(A'A). This can dip
    # slightly below zero from floating-point roundoff (worse in Float32).
    # That would otherwise blow up sqrt() downstream in std()/marginals().
    stack(begin
              v = var(m(ColVecs(fgp.X)))
              max.(zero(eltype(v)), v)
          end for m in fgp.gp.models; dims = 1)
end
function _indep_rand(rng::Random.AbstractRNG, fgp::FiniteMOGP)
    T = eltype(fgp.X)
    δ_max = T(default_sample_δmax)
    stack(
        begin
            samp, δ_used = _fit_with_jitter(zero(T), δ_max) do δ_curr
                rand(rng, m(ColVecs(fgp.X), δ_curr))
            end
            δ_used > 0 &&
                @debug "GP sample required jitter to avoid PosDefException" δ_used
            samp
        end
        for m in fgp.gp.models; dims = 1
    )
end

function Statistics.mean(fgp::FiniteMOGP{
        T, P, D, <:IndependentHomoscedasticGP}) where {T, P, D}
    _indep_mean(fgp)
end
function Statistics.mean(fgp::FiniteMOGP{T, P, D, <:IndependentMLHGP}) where {T, P, D}
    _indep_mean(fgp)
end
function Statistics.mean(fgp::FiniteMOGP{
        T, P, D, <:IndependentImprovedMLHGP}) where {T, P, D}
    _indep_mean(fgp)
end

function Statistics.var(fgp::FiniteMOGP{
        T, P, D, <:IndependentHomoscedasticGP}) where {T, P, D}
    _indep_var(fgp)
end
function Statistics.var(fgp::FiniteMOGP{T, P, D, <:IndependentMLHGP}) where {T, P, D}
    _indep_var(fgp)
end
function Statistics.var(fgp::FiniteMOGP{
        T, P, D, <:IndependentImprovedMLHGP}) where {T, P, D}
    _indep_var(fgp)
end

# cov for Independent types: diagonal D×D×N tensor (outputs are uncorrelated).
function _indep_cov(fgp::FiniteMOGP{T, P, D}) where {T, P, D}
    σ² = Statistics.var(fgp)   # D×N
    N = size(σ², 2)
    Σ = zeros(T, D, D, N)
    @inbounds for n in 1:N, d in 1:D

        Σ[d, d, n] = σ²[d, n]
    end
    return Σ
end
function Statistics.cov(fgp::FiniteMOGP{
        T, P, D, <:IndependentHomoscedasticGP}) where {T, P, D}
    _indep_cov(fgp)
end
function Statistics.cov(fgp::FiniteMOGP{T, P, D, <:IndependentMLHGP}) where {T, P, D}
    _indep_cov(fgp)
end
function Statistics.cov(fgp::FiniteMOGP{
        T, P, D, <:IndependentImprovedMLHGP}) where {T, P, D}
    _indep_cov(fgp)
end

function Random.rand(rng::Random.AbstractRNG,
        fgp::FiniteMOGP{T, P, D, <:IndependentHomoscedasticGP}) where {T, P, D}
    _indep_rand(rng, fgp)
end
function Random.rand(rng::Random.AbstractRNG, fgp::FiniteMOGP{
        T, P, D, <:IndependentMLHGP}) where {T, P, D}
    _indep_rand(rng, fgp)
end
function Random.rand(rng::Random.AbstractRNG,
        fgp::FiniteMOGP{T, P, D, <:IndependentImprovedMLHGP}) where {T, P, D}
    _indep_rand(rng, fgp)
end

# std, mean_and_var, mean_and_std use the same expression for all FiniteMOGP types.
# They delegate to mean/var (or mean_and_var), which dispatch correctly per concrete type.
# mean_and_std routes through mean_and_var (rather than calling mean/std separately) so
# that any per-type mean_and_var override (see ResidualPCA*/DualPCA* below, which reuse
# an already-computed mean_and_cov instead of predicting twice) benefits mean_and_std
# too, with no separate per-type mean_and_std override needed.
#
# mean_and_var/mean_and_std are NOT given a single bare `fgp::FiniteMOGP` fallback here
# (unlike std) — FiniteMOGP's own T/P/D parameters aren't structurally tied to the
# wrapped GP's own T/P/D, so a bare fallback genuinely conflicts (MethodError: ambiguous)
# with the per-type mean_and_var overrides below, even though one is clearly meant to be
# more specific. Each concrete type gets its own explicit method instead, matching the
# style already used for mean/var/cov throughout this file.
Statistics.std(fgp::FiniteMOGP) = sqrt.(Statistics.var(fgp))

"""
    mean_and_std(fgp::FiniteMOGP) -> (μ, σ)

Mean and standard deviation of a multi-output GP evaluated at query points (`gp(X)`),
each `D×N`. Computed via [`mean_and_var`](@ref), so it benefits from any per-type
`mean_and_var` override that avoids a redundant second prediction pass.
"""
function StatsBase.mean_and_std(fgp::FiniteMOGP)
    μ, σ² = mean_and_var(fgp)
    # Floor here too (not just in each mean_and_var override) so the invariant holds at
    # this one shared chokepoint regardless of what a future noise-model type does —
    # mirrors _safe_marginals's floor for the SO case (single/predict.jl).
    return μ, sqrt.(max.(zero(eltype(σ²)), σ²))
end

function StatsBase.mean_and_var(fgp::FiniteMOGP{
        T, P, D, <:IndependentHomoscedasticGP}) where {T, P, D}
    (Statistics.mean(fgp), Statistics.var(fgp))
end
function StatsBase.mean_and_var(fgp::FiniteMOGP{
        T, P, D, <:IndependentMLHGP}) where {T, P, D}
    (Statistics.mean(fgp), Statistics.var(fgp))
end
function StatsBase.mean_and_var(fgp::FiniteMOGP{
        T, P, D, <:IndependentImprovedMLHGP}) where {T, P, D}
    (Statistics.mean(fgp), Statistics.var(fgp))
end

# MO single-point marginals: mirror of `(gp::SOGaussianProcess)(x) → Normal`.
# Assumes the FiniteMOGP was created with a single query point (N=1).
# `check_args=false`: see `_safe_marginals` (single/predict.jl) — a NaN-contaminated query
# point must produce `Normal(NaN, NaN)`, not a `DomainError` from the default σ>=0 check.
function AbstractGPs.marginals(fgp::FiniteMOGP{T, P, D}) where {T, P, D}
    let (μ, σ) = mean_and_std(fgp)
        [Normal(μ[d, 1], σ[d, 1]; check_args = false) for d in 1:D]
    end
end

## ResidualPCA ##
#
# Core prediction helper computes (μ, Σ_total) jointly so noise moment GPs are
# evaluated once. All quantities in original output space after de-standardization.
#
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

function Statistics.mean(fgp::FiniteMOGP{
        T, P, D, <:ResidualPCAImprovedMLHGP}) where {T, P, D}
    _rpca_predict(fgp)[1]
end

function Statistics.var(fgp::FiniteMOGP{
        T, P, D, <:ResidualPCAImprovedMLHGP}) where {T, P, D}
    _diag_stack(_rpca_predict(fgp)[2])
end

"""
    cov(fgp::FiniteMOGP{<:ResidualPCAImprovedMLHGP}) -> D×D×N

Per-query full predictive output covariance `Σ(x)` in original units.
Off-diagonal entries carry cross-output noise coupling via the shared W factor.
Diagonal equals `var(fgp)`.
"""
function Statistics.cov(fgp::FiniteMOGP{
        T, P, D, <:ResidualPCAImprovedMLHGP}) where {T, P, D}
    _rpca_predict(fgp)[2]
end

function StatsBase.mean_and_cov(fgp::FiniteMOGP{
        T, P, D, <:ResidualPCAImprovedMLHGP}) where {T, P, D}
    _rpca_predict(fgp)
end

# Reuses the single mean_and_cov computation instead of predicting twice (once for
# mean(), once for var()) — see the module-level mean_and_std note above.
function StatsBase.mean_and_var(fgp::FiniteMOGP{
        T, P, D, <:ResidualPCAImprovedMLHGP}) where {T, P, D}
    μ, Σ = mean_and_cov(fgp)
    return μ, _diag_stack(Σ)
end

function Random.rand(
        rng::Random.AbstractRNG,
        fgp::FiniteMOGP{T, P, D, <:ResidualPCAImprovedMLHGP}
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
        # Pure epistemic signal trajectory (tiny noise ≈ zero → no aleatoric contribution).
        # δ_start=1e-10 preserves today's exact value and behavior in the common case.
        # It escalates only on Cholesky failure (same mechanism as _indep_rand).
        f̃[d, :] = first(_fit_with_jitter(T(1e-10), T(default_epistemic_δmax)) do δ_curr
            rand(rng, gp.signal[d].ρ(X, δ_curr))
        end)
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
# Only Step 3 (PC noise estimation) differs. Instead of the one-pass IMLHGP
# moment estimator, each PC uses the iterative AbstractMLHGP EM loop (Kersting 2007,
# Algorithm 1 in Zhang & Ni 2020). This loop converges jointly on noise variance.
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

function Statistics.mean(fgp::FiniteMOGP{T, P, D, <:ResidualPCAMLHGP}) where {T, P, D}
    _rpca_mlhgp_predict(fgp)[1]
end

function Statistics.var(fgp::FiniteMOGP{T, P, D, <:ResidualPCAMLHGP}) where {T, P, D}
    _diag_stack(_rpca_mlhgp_predict(fgp)[2])
end

function Statistics.cov(fgp::FiniteMOGP{T, P, D, <:ResidualPCAMLHGP}) where {T, P, D}
    _rpca_mlhgp_predict(fgp)[2]
end

function StatsBase.mean_and_cov(fgp::FiniteMOGP{
        T, P, D, <:ResidualPCAMLHGP}) where {T, P, D}
    _rpca_mlhgp_predict(fgp)
end

function StatsBase.mean_and_var(fgp::FiniteMOGP{
        T, P, D, <:ResidualPCAMLHGP}) where {T, P, D}
    μ, Σ = mean_and_cov(fgp)
    return μ, _diag_stack(Σ)
end

function Random.rand(
        rng::Random.AbstractRNG,
        fgp::FiniteMOGP{T, P, D, <:ResidualPCAMLHGP}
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
        # δ_start=1e-10 preserves today's exact value and behavior in the common case.
        # It escalates only on Cholesky failure (same mechanism as _indep_rand).
        f̃[d, :] = first(_fit_with_jitter(T(1e-10), T(default_epistemic_δmax)) do δ_curr
            rand(rng, gp.signal[d].ρ(X, δ_curr))
        end)
    end

    z = randn(rng, T, K, N) .* sqrt.(σ²_z)
    δ = randn(rng, T, D, N) .* reshape(sqrt.(gp.λ_res), :, 1)
    Ỹ_samp = f̃ .+ gp.W * z .+ δ
    return Ỹ_samp .* scale .+ gp.std.mean
end

## ResidualPCAHomoscedasticGP — correlated but input-constant noise ##
#
# The Residual-PCA architecture with a *homoscedastic* (input-independent) noise model.
# The noise is constant, so the per-PC variance is exactly the PCA eigenvalue
# (σ²_z,k = Var(W[:,k]ᵀR) = λ_pc[k]). This model needs no noise-moment GPs, no EM loop, and
# no `v`. The noise covariance Σ_noise = W diag(λ_pc) Wᵀ + diag(λ_res) is constant. It equals
# the residual sample covariance at pratio=1. Signal GPs carry a constant scalar noise, so
# they are genuine SOHomoscedasticGPs (build_post). The advantage over Independent is the
# off-diagonal cross-output noise correlation.

function _rpca_hom_predict(fgp::FiniteMOGP{
        T, P, D, <:ResidualPCAHomoscedasticGP}) where {T, P, D}
    gp = fgp.gp
    X = ColVecs(fgp.X)
    N = length(X)
    scale = gp.std.scale

    # Constant per-output aleatoric noise (standardized): [W diag(λ_pc) Wᵀ + diag(λ_res)]_dd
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

function Statistics.mean(fgp::FiniteMOGP{
        T, P, D, <:ResidualPCAHomoscedasticGP}) where {T, P, D}
    _rpca_hom_predict(fgp)[1]
end

function Statistics.var(fgp::FiniteMOGP{
        T, P, D, <:ResidualPCAHomoscedasticGP}) where {T, P, D}
    _diag_stack(_rpca_hom_predict(fgp)[2])
end

function Statistics.cov(fgp::FiniteMOGP{
        T, P, D, <:ResidualPCAHomoscedasticGP}) where {T, P, D}
    _rpca_hom_predict(fgp)[2]
end

function StatsBase.mean_and_cov(fgp::FiniteMOGP{
        T, P, D, <:ResidualPCAHomoscedasticGP}) where {T, P, D}
    _rpca_hom_predict(fgp)
end

function StatsBase.mean_and_var(fgp::FiniteMOGP{
        T, P, D, <:ResidualPCAHomoscedasticGP}) where {T, P, D}
    μ, Σ = mean_and_cov(fgp)
    return μ, _diag_stack(Σ)
end

function Random.rand(
        rng::Random.AbstractRNG,
        fgp::FiniteMOGP{T, P, D, <:ResidualPCAHomoscedasticGP}
) where {T, P, D}
    gp = fgp.gp
    X = ColVecs(fgp.X)
    K = length(gp.λ_pc)
    N = length(X)
    scale = gp.std.scale

    f̃ = Array{T}(undef, D, N)
    for d in 1:D
        # δ_start=1e-10 preserves today's exact value and behavior in the common case.
        # It escalates only on Cholesky failure (same mechanism as _indep_rand).
        f̃[d, :] = first(_fit_with_jitter(T(1e-10), T(default_epistemic_δmax)) do δ_curr
            rand(rng, gp.signal[d].ρ(X, δ_curr))
        end)
    end

    z = randn(rng, T, K, N) .* sqrt.(gp.λ_pc)
    δ = randn(rng, T, D, N) .* reshape(sqrt.(gp.λ_res), :, 1)

    Ỹ_samp = f̃ .+ gp.W * z .+ δ
    return Ỹ_samp .* scale .+ gp.std.mean
end

## DualPCA ##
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

function Statistics.mean(fgp::FiniteMOGP{T, P, D, <:DualPCAImprovedMLHGP}) where {T, P, D}
    _dual_pca_predict(fgp)[1]
end

function Statistics.var(fgp::FiniteMOGP{T, P, D, <:DualPCAImprovedMLHGP}) where {T, P, D}
    _diag_stack(_dual_pca_predict(fgp)[2])
end

"""
    cov(fgp::FiniteMOGP{<:DualPCAImprovedMLHGP}) -> D×D×N

Per-query full predictive covariance. Epistemic term `V diag(σ²_epist) Vᵀ` is rank-K_f;
noise term `W diag(σ²_z) Wᵀ + diag(λ_res)` matches the ResidualPCA structure.
"""
function Statistics.cov(fgp::FiniteMOGP{T, P, D, <:DualPCAImprovedMLHGP}) where {T, P, D}
    _dual_pca_predict(fgp)[2]
end

function StatsBase.mean_and_cov(fgp::FiniteMOGP{
        T, P, D, <:DualPCAImprovedMLHGP}) where {T, P, D}
    _dual_pca_predict(fgp)
end

function StatsBase.mean_and_var(fgp::FiniteMOGP{
        T, P, D, <:DualPCAImprovedMLHGP}) where {T, P, D}
    μ, Σ = mean_and_cov(fgp)
    return μ, _diag_stack(Σ)
end

function Random.rand(
        rng::Random.AbstractRNG,
        fgp::FiniteMOGP{T, P, D, <:DualPCAImprovedMLHGP}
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

    # Epistemic latent signal samples (noiseless posterior, tiny jitter for stability).
    # δ_start=1e-10 preserves today's exact value and behavior in the common case.
    # It escalates only on Cholesky failure (same mechanism as _indep_rand).
    t̃ = Array{T}(undef, K_f, N)
    for k in 1:K_f
        t̃[k, :] = first(_fit_with_jitter(T(1e-10), T(default_epistemic_δmax)) do δ_curr
            rand(rng, gp.signal[k].ρ(X, δ_curr))
        end)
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
# Identical to DualPCAImprovedMLHGP except for one difference: per-PC noise is estimated by
# the iterative AbstractMLHGP EM loop (Kersting 2007) instead of the one-pass IMLHGP moment
# estimator. This is the same relationship ResidualPCAMLHGP has to ResidualPCAImprovedMLHGP.
# σ²_z is recovered from the log-variance GP (`noise[k].noise`) rather than a |Z|^v moment
# GP. So there is no `v` field.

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

function Statistics.mean(fgp::FiniteMOGP{T, P, D, <:DualPCAMLHGP}) where {T, P, D}
    _dualmlhgp_predict(fgp)[1]
end

function Statistics.var(fgp::FiniteMOGP{T, P, D, <:DualPCAMLHGP}) where {T, P, D}
    _diag_stack(_dualmlhgp_predict(fgp)[2])
end

function Statistics.cov(fgp::FiniteMOGP{T, P, D, <:DualPCAMLHGP}) where {T, P, D}
    _dualmlhgp_predict(fgp)[2]
end

function StatsBase.mean_and_cov(fgp::FiniteMOGP{T, P, D, <:DualPCAMLHGP}) where {T, P, D}
    _dualmlhgp_predict(fgp)
end

function StatsBase.mean_and_var(fgp::FiniteMOGP{T, P, D, <:DualPCAMLHGP}) where {T, P, D}
    μ, Σ = mean_and_cov(fgp)
    return μ, _diag_stack(Σ)
end

function Random.rand(
        rng::Random.AbstractRNG,
        fgp::FiniteMOGP{T, P, D, <:DualPCAMLHGP}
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
        # δ_start=1e-10 preserves today's exact value and behavior in the common case.
        # It escalates only on Cholesky failure (same mechanism as _indep_rand).
        t̃[k, :] = first(_fit_with_jitter(T(1e-10), T(default_epistemic_δmax)) do δ_curr
            rand(rng, gp.signal[k].ρ(X, δ_curr))
        end)
    end
    f̃ = gp.V * t̃

    z = randn(rng, T, K_ϵ, N) .* sqrt.(σ²_z)
    δ = randn(rng, T, D, N) .* reshape(sqrt.(gp.λ_res), :, 1)

    Ỹ_samp = f̃ .+ gp.W * z .+ δ
    return Ỹ_samp .* scale .+ gp.std.mean
end

## DualPCAHomoscedasticGP — correlated signal + correlated constant noise ##
#
# The DualPCA architecture with a homoscedastic noise model. σ²_z,k = λ_ϵ[k] is constant,
# so the coupling term ϵ²_T is constant. Latent signal GPs carry constant scalar noise.
# The noise covariance W diag(λ_ϵ) Wᵀ + diag(λ_res) is input-independent. Epistemic
# uncertainty V diag(σ²_epist(x)) Vᵀ (rank K_f) still varies with x.

function _dual_hom_predict(fgp::FiniteMOGP{
        T, P, D, <:DualPCAHomoscedasticGP}) where {T, P, D}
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

function Statistics.mean(fgp::FiniteMOGP{T, P, D, <:DualPCAHomoscedasticGP}) where {T, P, D}
    _dual_hom_predict(fgp)[1]
end

function Statistics.var(fgp::FiniteMOGP{T, P, D, <:DualPCAHomoscedasticGP}) where {T, P, D}
    _diag_stack(_dual_hom_predict(fgp)[2])
end

function Statistics.cov(fgp::FiniteMOGP{T, P, D, <:DualPCAHomoscedasticGP}) where {T, P, D}
    _dual_hom_predict(fgp)[2]
end

function StatsBase.mean_and_cov(fgp::FiniteMOGP{
        T, P, D, <:DualPCAHomoscedasticGP}) where {T, P, D}
    _dual_hom_predict(fgp)
end

function StatsBase.mean_and_var(fgp::FiniteMOGP{
        T, P, D, <:DualPCAHomoscedasticGP}) where {T, P, D}
    μ, Σ = mean_and_cov(fgp)
    return μ, _diag_stack(Σ)
end

function Random.rand(
        rng::Random.AbstractRNG,
        fgp::FiniteMOGP{T, P, D, <:DualPCAHomoscedasticGP}
) where {T, P, D}
    gp = fgp.gp
    X = ColVecs(fgp.X)
    K_f = length(gp.signal)
    K_ϵ = length(gp.λ_ϵ)
    N = length(X)
    scale = gp.std.scale

    t̃ = Array{T}(undef, K_f, N)
    for k in 1:K_f
        # δ_start=1e-10 preserves today's exact value and behavior in the common case.
        # It escalates only on Cholesky failure (same mechanism as _indep_rand).
        t̃[k, :] = first(_fit_with_jitter(T(1e-10), T(default_epistemic_δmax)) do δ_curr
            rand(rng, gp.signal[k].ρ(X, δ_curr))
        end)
    end
    f̃ = gp.V * t̃

    z = randn(rng, T, K_ϵ, N) .* sqrt.(gp.λ_ϵ)
    δ = randn(rng, T, D, N) .* reshape(sqrt.(gp.λ_res), :, 1)

    Ỹ_samp = f̃ .+ gp.W * z .+ δ
    return Ỹ_samp .* scale .+ gp.std.mean
end
