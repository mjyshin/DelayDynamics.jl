## Unified fit entry points ##
#
# Public API selectors (consumed here, never passed to inner fits):
#   noise::NoiseModel          — which noise model to use for each scalar component / PC
#                                 (Homoscedastic()/MLHGP()/ImprovedMLHGP(), default ImprovedMLHGP())
#   corr::Union{Bool,MultiOutput} — output coupling strategy:
#                               false / Independent()  → Independent* (default)
#                               true  / DualPCA()       → DualPCA* (new default correlated model)
#                               ResidualPCA()           → ResidualPCA* (old corr=true behavior)
#   The PCA variance thresholds live on the coupling spec itself:
#   DualPCA(pratio_signal, pratio_noise), ResidualPCA(pratio).
#
# The inner helpers receive ONLY kwargs that flow to optimize_loss.
# They NEVER receive noise/corr/the spec's bundled hyperparameters.

## SO dispatch on the noise spec ##
#
# The leaf fits (`fit(::Type{Abstract*}, X, y)`) live in the model files; these
# route a `NoiseModel` spec to the right leaf, injecting the spec's bundled
# hyperparameters. Mirrors the aggregator dispatch pattern.

_fit_so(::Homoscedastic, X::_GPInput, y::AbstractVector{<:Real}; kwargs...) =
    fit(AbstractHomoscedasticGP, X, y; kwargs...)
_fit_so(s::MLHGP, X::_GPInput, y::AbstractVector{<:Real}; kwargs...) =
    fit(AbstractMLHGP, X, y; max_iter = s.max_iter, tol = s.tol, kwargs...)
_fit_so(s::ImprovedMLHGP, X::_GPInput, y::AbstractVector{<:Real}; kwargs...) =
    fit(AbstractImprovedMLHGP, X, y; v = s.v, kwargs...)

"""
    fit(::Type{GaussianProcess}, X, y::AbstractVector; noise=ImprovedMLHGP(), kwargs...)

Fit a single-output GP. `noise` selects the scalar noise model
([`Homoscedastic`](@ref) / [`MLHGP`](@ref) / [`ImprovedMLHGP`](@ref), default
[`Heteroscedastic`](@ref)`()`); `corr` is accepted but ignored for single-output data.
"""
fit(::Type{GaussianProcess}, X::_GPInput, y::AbstractVector{<:Real};
    noise::NoiseModel = ImprovedMLHGP(), corr::Union{Bool, MultiOutput} = false, kwargs...) =
    _fit_so(noise, X, y; kwargs...)


## MO private helpers (defined first to avoid forward references) ##
#
# Insertion order matters: _fit_dual_pca_imlhgp_mo defined here alongside ResidualPCA helpers.

_fit_independent_mo(n::Homoscedastic, X::_GPInput, Y::AbstractMatrix{<:Real}; kwargs...) =
    IndependentHomoscedasticGP([_fit_so(n, X, Y[d, :]; kwargs...) for d in axes(Y, 1)])
_fit_independent_mo(n::MLHGP, X::_GPInput, Y::AbstractMatrix{<:Real}; kwargs...) =
    IndependentMLHGP([_fit_so(n, X, Y[d, :]; kwargs...) for d in axes(Y, 1)])
_fit_independent_mo(n::ImprovedMLHGP, X::_GPInput, Y::AbstractMatrix{<:Real}; kwargs...) =
    IndependentImprovedMLHGP([_fit_so(n, X, Y[d, :]; kwargs...) for d in axes(Y, 1)])

function _fit_residual_pca_mo(
        X::_GPInput,
        Y::AbstractMatrix{<:Real};
        pratio::Real = 1.0,
        v::Int = 1,
        kwargs...,
    )
    D, N = size(Y)

    # Step 0: standardize row-wise
    std_t = StatsBase.fit(ZScoreTransform, Y; dims = 2)
    Ỹ = StatsBase.transform(std_t, Y)
    T = eltype(Ỹ)
    X_in = ColVecs(_to_colmajor(X))
    P = length(X_in[1])
    X_mat = Matrix{T}(X_in.X)

    # Step 1: D independent signal GPs (homoscedastic).
    # kwargs flows through to fit(AbstractHomoscedasticGP); v= is absorbed by our signature.
    signal_init = [fit(AbstractHomoscedasticGP, X_in, Ỹ[d, :]; kwargs...) for d in 1:D]
    μ̂ = T.(stack(mean(gp.ρ(X_in)) for gp in signal_init; dims = 1))  # D×N

    # Step 2: residuals, explicit centering, PCA on residuals (standardized space).
    R = Ỹ .- μ̂                                              # D×N
    R .-= mean(R; dims = 2)                                  # center rows explicitly
    pca_r = MultivariateStats.fit(MultivariateStats.PCA, R; mean = 0, maxoutdim = D)
    λ = MultivariateStats.principalvars(pca_r)
    W_full = MultivariateStats.projection(pca_r)             # D×D

    cum = cumsum(λ) ./ sum(λ)
    K = something(findfirst(≥(T(pratio)), T.(cum)), length(λ))

    W = W_full[:, 1:K]                                       # D×K noise loadings
    λ_pc = λ[1:K]
    λ_trunc = λ[K + 1:end]
    W_trunc = W_full[:, K + 1:end]
    λ_res = isempty(λ_trunc) ? zeros(T, D) : W_trunc .^ 2 * λ_trunc

    # Step 3: PC scores of residuals, pseudo-targets (IMLHGP-style).
    Z = W' * R                                               # K×N
    s_v = T(correction_factor(v))
    pseudo = [abs.(Z[k, :]) .^ v for k in 1:K]              # K vectors length N

    # Step 4: K noise moment GPs (one per PC, standard homoscedastic GP).
    noise_gps = [fit(AbstractHomoscedasticGP, X_in, pseudo[k]; kwargs...) for k in 1:K]

    # Step 5: per-point per-output aleatoric noise at training points.
    σ²_z_train = T.(stack(
        moment_to_noise_var(mean(noise_gps[k].ρ(X_in)), v, s_v)
        for k in 1:K; dims = 1
    ))                                                        # K×N
    ϵ²_train = W .^ 2 * σ²_z_train .+ λ_res                 # D×N aleatoric per-point

    # Step 5 (cont.): refit signal GPs with estimated per-point het noise.
    # Use the kernel from each signal GP (so the refit uses the same optimized kernel).
    δ_max_val = T(get(kwargs, :δ_max, 1e-3))
    signal_refit = Vector{SOHomoscedasticGP{T, P}}(undef, D)
    for d in 1:D
        k_d = signal_init[d].kernel
        ϵ_d = sqrt.(max.(ϵ²_train[d, :], zero(T)))
        θ_f = (signal_init[d].θ..., ϵ = ϵ_d)
        ρ_f, δ_used = _fit_with_jitter(0, δ_max_val) do δ_curr
            build_het_post(k_d, θ_f, X_in, Ỹ[d, :], δ_curr)
        end
        if δ_used > 0
            θ_f = (θ_f..., ϵ = sqrt.(θ_f.ϵ .^ 2 .+ δ_used))
        end
        lml = -het_loss(k_d, θ_f, X_in, Ỹ[d, :], 0)
        signal_refit[d] = SOHomoscedasticGP{T, P}(ρ_f, θ_f, T(lml), k_d, X_mat, Vector{T}(Ỹ[d, :]))
    end

    return ResidualPCAImprovedMLHGP{T, P, D}(std_t, W, λ_pc, λ_res, signal_refit, noise_gps, v)
end

function _fit_residual_pca_mlhgp_mo(
        X::_GPInput,
        Y::AbstractMatrix{<:Real};
        pratio::Real = 1.0,
        max_iter::Int = 20,
        tol::Real = 1.0e-4,
        kwargs...,
    )
    D = size(Y, 1)

    # Step 0: standardize row-wise
    std_t = StatsBase.fit(ZScoreTransform, Y; dims = 2)
    Ỹ = StatsBase.transform(std_t, Y)
    T = eltype(Ỹ)
    X_in = ColVecs(_to_colmajor(X))
    P = length(X_in[1])
    X_mat = Matrix{T}(X_in.X)

    # Step 1: D independent signal GPs (homoscedastic)
    signal_init = [fit(AbstractHomoscedasticGP, X_in, Ỹ[d, :]; kwargs...) for d in 1:D]
    μ̂ = T.(stack(mean(gp.ρ(X_in)) for gp in signal_init; dims = 1))  # D×N

    # Step 2: residuals, centering, PCA on noise residuals
    R = Ỹ .- μ̂
    R .-= mean(R; dims = 2)
    pca_r = MultivariateStats.fit(MultivariateStats.PCA, R; mean = 0, maxoutdim = D)
    λ = MultivariateStats.principalvars(pca_r)
    W_full = MultivariateStats.projection(pca_r)

    cum = cumsum(λ) ./ sum(λ)
    K = something(findfirst(≥(T(pratio)), T.(cum)), length(λ))

    W = W_full[:, 1:K]
    λ_pc = λ[1:K]
    λ_trunc = λ[K + 1:end]
    W_trunc = W_full[:, K + 1:end]
    λ_res = isempty(λ_trunc) ? zeros(T, D) : W_trunc .^ 2 * λ_trunc

    # Step 3: PC scores + AbstractMLHGP EM loop per PC (Kersting 2007, Algorithm 1 in Zhang & Ni 2020)
    # Each fit(AbstractMLHGP, ...) call runs the full iterative EM loop internally.
    # All GPs inside fit(AbstractMLHGP,...) are HomoscedasticGPs; heteroscedasticity emerges from the loop.
    Z = W' * R  # K×N
    noise_gps = [fit(AbstractMLHGP, X_in, Z[k, :]; max_iter, tol, kwargs...) for k in 1:K]

    # Step 4: per-output aleatoric noise at training points from G2_k (log-variance GP)
    σ²_z_train = T.(stack(
        max.(0, exp.(mean(noise_gps[k].noise.ρ(X_in))))
        for k in 1:K; dims = 1
    ))  # K×N
    ϵ²_train = W .^ 2 * σ²_z_train .+ λ_res  # D×N

    # Step 5: refit D signal GPs with estimated per-point het noise
    δ_max_val = T(get(kwargs, :δ_max, 1e-3))
    signal_refit = Vector{SOHomoscedasticGP{T, P}}(undef, D)
    for d in 1:D
        k_d = signal_init[d].kernel
        ϵ_d = sqrt.(max.(ϵ²_train[d, :], zero(T)))
        θ_f = (signal_init[d].θ..., ϵ = ϵ_d)
        ρ_f, δ_used = _fit_with_jitter(0, δ_max_val) do δ_curr
            build_het_post(k_d, θ_f, X_in, Ỹ[d, :], δ_curr)
        end
        if δ_used > 0
            θ_f = (θ_f..., ϵ = sqrt.(θ_f.ϵ .^ 2 .+ δ_used))
        end
        lml = -het_loss(k_d, θ_f, X_in, Ỹ[d, :], 0)
        signal_refit[d] = SOHomoscedasticGP{T, P}(ρ_f, θ_f, T(lml), k_d, X_mat, Vector{T}(Ỹ[d, :]))
    end

    return ResidualPCAMLHGP{T, P, D}(std_t, W, λ_pc, λ_res, signal_refit, noise_gps)
end


function _fit_dual_pca_imlhgp_mo(
        X::_GPInput,
        Y::AbstractMatrix{<:Real};
        pratio_signal::Real = 1.0,
        pratio_noise::Real = 1.0,
        v::Int = 1,
        kwargs...,
    )
    D = size(Y, 1)

    # Step 0: standardize row-wise
    std_t = StatsBase.fit(ZScoreTransform, Y; dims = 2)
    Ỹ = StatsBase.transform(std_t, Y)
    T = eltype(Ỹ)
    X_in = ColVecs(_to_colmajor(X))
    P = length(X_in[1])
    X_mat = Matrix{T}(X_in.X)

    # Step 1: D independent HomoscedasticGPs → smoothed posterior means F̄
    signal_init_d = [fit(AbstractHomoscedasticGP, X_in, Ỹ[d, :]; kwargs...) for d in 1:D]
    F̄ = T.(stack(mean(gp.ρ(X_in)) for gp in signal_init_d; dims = 1))  # D×N

    # Step 2: signal PCA on F̄ (noise-immune: posterior means filter out het noise).
    # Center F̄ before PCA to capture directions of shared variation, not mean offsets.
    F̄_centered = F̄ .- mean(F̄; dims = 2)
    pca_f = MultivariateStats.fit(MultivariateStats.PCA, F̄_centered; mean = 0, maxoutdim = D)
    λ_f_all = MultivariateStats.principalvars(pca_f)
    V_full = MultivariateStats.projection(pca_f)   # D×D

    cum_f = cumsum(λ_f_all) ./ sum(λ_f_all)
    K_f = something(findfirst(≥(T(pratio_signal)), T.(cum_f)), length(λ_f_all))
    V = V_full[:, 1:K_f]     # D×K_f signal loadings
    λ_f = λ_f_all[1:K_f]

    # Step 3: latent signal projections (K_f × N)
    T_lat = V' * Ỹ   # avoid shadowing eltype T; use T_lat for latent score matrix

    # Step 4: K_f HomoscedasticGPs on rows of T_lat (initial latent signal fits)
    latent_init = [fit(AbstractHomoscedasticGP, X_in, T_lat[k, :]; kwargs...) for k in 1:K_f]
    T̂ = T.(stack(mean(gp.ρ(X_in)) for gp in latent_init; dims = 1))  # K_f × N

    # Step 5: signal reconstruction + residuals (center per row; do NOT rescale)
    Ŷ = V * T̂
    R = Ỹ .- Ŷ
    R .-= mean(R; dims = 2)

    # Step 6: noise PCA on R (same as _fit_residual_pca_mo)
    pca_r = MultivariateStats.fit(MultivariateStats.PCA, R; mean = 0, maxoutdim = D)
    λ_ϵ_all = MultivariateStats.principalvars(pca_r)
    W_full = MultivariateStats.projection(pca_r)   # D×D

    cum_ϵ = cumsum(λ_ϵ_all) ./ sum(λ_ϵ_all)
    K_ϵ = something(findfirst(≥(T(pratio_noise)), T.(cum_ϵ)), length(λ_ϵ_all))
    W = W_full[:, 1:K_ϵ]
    λ_ϵ = λ_ϵ_all[1:K_ϵ]
    λ_trunc = λ_ϵ_all[K_ϵ + 1:end]
    W_trunc = W_full[:, K_ϵ + 1:end]
    λ_res = isempty(λ_trunc) ? zeros(T, D) : W_trunc .^ 2 * λ_trunc

    # Step 7: PC scores of residuals + IMLHGP pseudo-targets
    Z = W' * R   # K_ϵ × N
    s_v = T(correction_factor(v))
    pseudo = [abs.(Z[k, :]) .^ v for k in 1:K_ϵ]

    # Step 8: K_ϵ noise moment GPs
    noise_gps = [fit(AbstractHomoscedasticGP, X_in, pseudo[k]; kwargs...) for k in 1:K_ϵ]
    σ²_z_train = T.(stack(
        moment_to_noise_var(mean(noise_gps[k].ρ(X_in)), v, s_v)
        for k in 1:K_ϵ; dims = 1
    ))  # K_ϵ × N

    # Step 9: coupling — project noise covariance to latent signal space.
    # ϵ²_T[k,n] = Σ_j (V'W)[k,j]² σ²_z[j,n] + Σ_d V[d,k]² λ_res[d]
    # Avoids materializing the full D×D×N covariance.
    C = V' * W                                 # K_f × K_ϵ
    V2_λres = (V .^ 2)' * λ_res               # K_f
    ϵ²_T_train = C .^ 2 * σ²_z_train .+ V2_λres  # K_f × N

    # Step 10: refit K_f latent signal GPs with heteroscedastic noise ϵ²_T
    δ_max_val = T(get(kwargs, :δ_max, 1e-3))
    signal_refit = Vector{SOHomoscedasticGP{T, P}}(undef, K_f)
    for k in 1:K_f
        k_k = latent_init[k].kernel
        ϵ_k = sqrt.(max.(ϵ²_T_train[k, :], zero(T)))
        θ_k = (latent_init[k].θ..., ϵ = ϵ_k)
        ρ_k, δ_used = _fit_with_jitter(0, δ_max_val) do δ_curr
            build_het_post(k_k, θ_k, X_in, T_lat[k, :], δ_curr)
        end
        if δ_used > 0
            θ_k = (θ_k..., ϵ = sqrt.(θ_k.ϵ .^ 2 .+ δ_used))
        end
        lml = -het_loss(k_k, θ_k, X_in, T_lat[k, :], 0)
        signal_refit[k] = SOHomoscedasticGP{T, P}(
            ρ_k, θ_k, T(lml), k_k, X_mat, Vector{T}(T_lat[k, :])
        )
    end

    return DualPCAImprovedMLHGP{T, P, D}(std_t, V, W, λ_f, λ_ϵ, λ_res, signal_refit, noise_gps, v)
end


function _fit_dual_pca_mlhgp_mo(
        X::_GPInput,
        Y::AbstractMatrix{<:Real};
        pratio_signal::Real = 1.0,
        pratio_noise::Real = 1.0,
        max_iter::Int = 20,
        tol::Real = 1.0e-4,
        kwargs...,
    )
    D = size(Y, 1)

    # Step 0: standardize row-wise
    std_t = StatsBase.fit(ZScoreTransform, Y; dims = 2)
    Ỹ = StatsBase.transform(std_t, Y)
    T = eltype(Ỹ)
    X_in = ColVecs(_to_colmajor(X))
    P = length(X_in[1])
    X_mat = Matrix{T}(X_in.X)

    # Step 1: D independent HomoscedasticGPs → smoothed posterior means F̄
    signal_init_d = [fit(AbstractHomoscedasticGP, X_in, Ỹ[d, :]; kwargs...) for d in 1:D]
    F̄ = T.(stack(mean(gp.ρ(X_in)) for gp in signal_init_d; dims = 1))  # D×N

    # Step 2: signal PCA on F̄ (noise-immune)
    F̄_centered = F̄ .- mean(F̄; dims = 2)
    pca_f = MultivariateStats.fit(MultivariateStats.PCA, F̄_centered; mean = 0, maxoutdim = D)
    λ_f_all = MultivariateStats.principalvars(pca_f)
    V_full = MultivariateStats.projection(pca_f)

    cum_f = cumsum(λ_f_all) ./ sum(λ_f_all)
    K_f = something(findfirst(≥(T(pratio_signal)), T.(cum_f)), length(λ_f_all))
    V = V_full[:, 1:K_f]
    λ_f = λ_f_all[1:K_f]

    # Step 3: latent signal projections
    T_lat = V' * Ỹ

    # Step 4: K_f HomoscedasticGPs on rows of T_lat (initial latent signal fits)
    latent_init = [fit(AbstractHomoscedasticGP, X_in, T_lat[k, :]; kwargs...) for k in 1:K_f]
    T̂ = T.(stack(mean(gp.ρ(X_in)) for gp in latent_init; dims = 1))

    # Step 5: signal reconstruction + residuals
    Ŷ = V * T̂
    R = Ỹ .- Ŷ
    R .-= mean(R; dims = 2)

    # Step 6: noise PCA on R
    pca_r = MultivariateStats.fit(MultivariateStats.PCA, R; mean = 0, maxoutdim = D)
    λ_ϵ_all = MultivariateStats.principalvars(pca_r)
    W_full = MultivariateStats.projection(pca_r)

    cum_ϵ = cumsum(λ_ϵ_all) ./ sum(λ_ϵ_all)
    K_ϵ = something(findfirst(≥(T(pratio_noise)), T.(cum_ϵ)), length(λ_ϵ_all))
    W = W_full[:, 1:K_ϵ]
    λ_ϵ = λ_ϵ_all[1:K_ϵ]
    λ_trunc = λ_ϵ_all[K_ϵ + 1:end]
    W_trunc = W_full[:, K_ϵ + 1:end]
    λ_res = isempty(λ_trunc) ? zeros(T, D) : W_trunc .^ 2 * λ_trunc

    # Step 7: PC scores + AbstractMLHGP EM loop per PC (each fit(AbstractMLHGP,...) runs the full loop)
    Z = W' * R   # K_ϵ × N
    noise_gps = [fit(AbstractMLHGP, X_in, Z[k, :]; max_iter, tol, kwargs...) for k in 1:K_ϵ]

    # Step 8: per-PC noise at training points from G2_k (log-variance GP)
    σ²_z_train = T.(stack(
        max.(0, exp.(mean(noise_gps[k].noise.ρ(X_in))))
        for k in 1:K_ϵ; dims = 1
    ))  # K_ϵ × N

    # Step 9: coupling — project noise covariance to latent signal space
    C = V' * W                                 # K_f × K_ϵ
    V2_λres = (V .^ 2)' * λ_res               # K_f
    ϵ²_T_train = C .^ 2 * σ²_z_train .+ V2_λres  # K_f × N

    # Step 10: refit K_f latent signal GPs with heteroscedastic noise ϵ²_T
    δ_max_val = T(get(kwargs, :δ_max, 1e-3))
    signal_refit = Vector{SOHomoscedasticGP{T, P}}(undef, K_f)
    for k in 1:K_f
        k_k = latent_init[k].kernel
        ϵ_k = sqrt.(max.(ϵ²_T_train[k, :], zero(T)))
        θ_k = (latent_init[k].θ..., ϵ = ϵ_k)
        ρ_k, δ_used = _fit_with_jitter(0, δ_max_val) do δ_curr
            build_het_post(k_k, θ_k, X_in, T_lat[k, :], δ_curr)
        end
        if δ_used > 0
            θ_k = (θ_k..., ϵ = sqrt.(θ_k.ϵ .^ 2 .+ δ_used))
        end
        lml = -het_loss(k_k, θ_k, X_in, T_lat[k, :], 0)
        signal_refit[k] = SOHomoscedasticGP{T, P}(
            ρ_k, θ_k, T(lml), k_k, X_mat, Vector{T}(T_lat[k, :])
        )
    end

    return DualPCAMLHGP{T, P, D}(std_t, V, W, λ_f, λ_ϵ, λ_res, signal_refit, noise_gps)
end


# Residual-PCA with a homoscedastic (input-constant) noise model. The per-PC noise variance
# is the PCA eigenvalue (σ²_z,k = Var(W[:,k]ᵀR) = λ_pc[k]); no noise-moment GPs, no `v`.
function _fit_residual_pca_hom_mo(
        X::_GPInput,
        Y::AbstractMatrix{<:Real};
        pratio::Real = 1.0,
        kwargs...,
    )
    D = size(Y, 1)

    # Step 0: standardize row-wise
    std_t = StatsBase.fit(ZScoreTransform, Y; dims = 2)
    Ỹ = StatsBase.transform(std_t, Y)
    T = eltype(Ỹ)
    X_in = ColVecs(_to_colmajor(X))
    P = length(X_in[1])
    X_mat = Matrix{T}(X_in.X)

    # Step 1: D independent signal GPs (homoscedastic)
    signal_init = [fit(AbstractHomoscedasticGP, X_in, Ỹ[d, :]; kwargs...) for d in 1:D]
    μ̂ = T.(stack(mean(gp.ρ(X_in)) for gp in signal_init; dims = 1))  # D×N

    # Step 2: residuals, centering, PCA on residuals
    R = Ỹ .- μ̂
    R .-= mean(R; dims = 2)
    pca_r = MultivariateStats.fit(MultivariateStats.PCA, R; mean = 0, maxoutdim = D)
    λ = MultivariateStats.principalvars(pca_r)
    W_full = MultivariateStats.projection(pca_r)

    cum = cumsum(λ) ./ sum(λ)
    K = something(findfirst(≥(T(pratio)), T.(cum)), length(λ))

    W = W_full[:, 1:K]
    λ_pc = λ[1:K]                                # constant per-PC noise variances
    λ_trunc = λ[K + 1:end]
    W_trunc = W_full[:, K + 1:end]
    λ_res = isempty(λ_trunc) ? zeros(T, D) : W_trunc .^ 2 * λ_trunc

    # Step 3: constant per-output aleatoric noise = [W diag(λ_pc) Vᵀ + diag(λ_res)]_dd
    ϵ²_train = W .^ 2 * λ_pc .+ λ_res           # D-vector

    # Step 4: refit D signal GPs with constant scalar noise → genuine homoscedastic GPs
    δ_max_val = T(get(kwargs, :δ_max, 1e-3))
    signal_refit = Vector{SOHomoscedasticGP{T, P}}(undef, D)
    for d in 1:D
        k_d = signal_init[d].kernel
        θ_d = (signal_init[d].θ..., ϵ = sqrt(max(ϵ²_train[d], zero(T))))
        ρ_d, δ_used = _fit_with_jitter(0, δ_max_val) do δ_curr
            build_post(k_d, θ_d, X_in, Ỹ[d, :], δ_curr)
        end
        if δ_used > 0
            θ_d = (θ_d..., ϵ = sqrt(θ_d.ϵ^2 + δ_used))
        end
        lml = -loss(k_d, θ_d, X_in, Ỹ[d, :], 0)
        signal_refit[d] = SOHomoscedasticGP{T, P}(ρ_d, θ_d, T(lml), k_d, X_mat, Vector{T}(Ỹ[d, :]))
    end

    return ResidualPCAHomoscedasticGP{T, P, D}(std_t, W, λ_pc, λ_res, signal_refit)
end


# DualPCA with a homoscedastic noise model. σ²_z,k = λ_ϵ[k] (constant), so the coupling term
# ϵ²_T is constant and latent signal GPs carry constant scalar noise.
function _fit_dual_pca_hom_mo(
        X::_GPInput,
        Y::AbstractMatrix{<:Real};
        pratio_signal::Real = 1.0,
        pratio_noise::Real = 1.0,
        kwargs...,
    )
    D = size(Y, 1)

    # Step 0: standardize row-wise
    std_t = StatsBase.fit(ZScoreTransform, Y; dims = 2)
    Ỹ = StatsBase.transform(std_t, Y)
    T = eltype(Ỹ)
    X_in = ColVecs(_to_colmajor(X))
    P = length(X_in[1])
    X_mat = Matrix{T}(X_in.X)

    # Step 1: D independent HomoscedasticGPs → smoothed posterior means F̄
    signal_init_d = [fit(AbstractHomoscedasticGP, X_in, Ỹ[d, :]; kwargs...) for d in 1:D]
    F̄ = T.(stack(mean(gp.ρ(X_in)) for gp in signal_init_d; dims = 1))  # D×N

    # Step 2: signal PCA on F̄
    F̄_centered = F̄ .- mean(F̄; dims = 2)
    pca_f = MultivariateStats.fit(MultivariateStats.PCA, F̄_centered; mean = 0, maxoutdim = D)
    λ_f_all = MultivariateStats.principalvars(pca_f)
    V_full = MultivariateStats.projection(pca_f)

    cum_f = cumsum(λ_f_all) ./ sum(λ_f_all)
    K_f = something(findfirst(≥(T(pratio_signal)), T.(cum_f)), length(λ_f_all))
    V = V_full[:, 1:K_f]
    λ_f = λ_f_all[1:K_f]

    # Step 3: latent signal projections
    T_lat = V' * Ỹ

    # Step 4: K_f HomoscedasticGPs on rows of T_lat
    latent_init = [fit(AbstractHomoscedasticGP, X_in, T_lat[k, :]; kwargs...) for k in 1:K_f]
    T̂ = T.(stack(mean(gp.ρ(X_in)) for gp in latent_init; dims = 1))

    # Step 5: signal reconstruction + residuals
    Ŷ = V * T̂
    R = Ỹ .- Ŷ
    R .-= mean(R; dims = 2)

    # Step 6: noise PCA on R → W, λ_ϵ (constant per-PC noise variances), λ_res
    pca_r = MultivariateStats.fit(MultivariateStats.PCA, R; mean = 0, maxoutdim = D)
    λ_ϵ_all = MultivariateStats.principalvars(pca_r)
    W_full = MultivariateStats.projection(pca_r)

    cum_ϵ = cumsum(λ_ϵ_all) ./ sum(λ_ϵ_all)
    K_ϵ = something(findfirst(≥(T(pratio_noise)), T.(cum_ϵ)), length(λ_ϵ_all))
    W = W_full[:, 1:K_ϵ]
    λ_ϵ = λ_ϵ_all[1:K_ϵ]
    λ_trunc = λ_ϵ_all[K_ϵ + 1:end]
    W_trunc = W_full[:, K_ϵ + 1:end]
    λ_res = isempty(λ_trunc) ? zeros(T, D) : W_trunc .^ 2 * λ_trunc

    # Step 7: constant coupling — project constant noise covariance to latent signal space
    C = V' * W                                 # K_f × K_ϵ
    V2_λres = (V .^ 2)' * λ_res               # K_f
    ϵ²_T = C .^ 2 * λ_ϵ .+ V2_λres            # K_f-vector (constant)

    # Step 8: refit K_f latent signal GPs with constant scalar noise
    δ_max_val = T(get(kwargs, :δ_max, 1e-3))
    signal_refit = Vector{SOHomoscedasticGP{T, P}}(undef, K_f)
    for k in 1:K_f
        k_k = latent_init[k].kernel
        θ_k = (latent_init[k].θ..., ϵ = sqrt(max(ϵ²_T[k], zero(T))))
        ρ_k, δ_used = _fit_with_jitter(0, δ_max_val) do δ_curr
            build_post(k_k, θ_k, X_in, T_lat[k, :], δ_curr)
        end
        if δ_used > 0
            θ_k = (θ_k..., ϵ = sqrt(θ_k.ϵ^2 + δ_used))
        end
        lml = -loss(k_k, θ_k, X_in, T_lat[k, :], 0)
        signal_refit[k] = SOHomoscedasticGP{T, P}(
            ρ_k, θ_k, T(lml), k_k, X_mat, Vector{T}(T_lat[k, :])
        )
    end

    return DualPCAHomoscedasticGP{T, P, D}(std_t, V, W, λ_f, λ_ϵ, λ_res, signal_refit)
end


## Shared MO input normalisation + coupling dispatch ##

# Coupled MO fits — dispatch on the (coupling × noise) spec pair. The spec's
# bundled hyperparameters (pratios / v / max_iter / tol) are unpacked here and
# never leak into the inner SO fits.
_fit_coupled(::Independent, n::NoiseModel, X_col::ColVecs, Y_mat; kwargs...) =
    _fit_independent_mo(n, X_col, Y_mat; kwargs...)

_fit_coupled(c::DualPCA, ::Homoscedastic, X_col::ColVecs, Y_mat; kwargs...) =
    _fit_dual_pca_hom_mo(X_col, Y_mat; c.pratio_signal, c.pratio_noise, kwargs...)
_fit_coupled(c::DualPCA, s::MLHGP, X_col::ColVecs, Y_mat; kwargs...) =
    _fit_dual_pca_mlhgp_mo(X_col, Y_mat; c.pratio_signal, c.pratio_noise, s.max_iter, s.tol, kwargs...)
_fit_coupled(c::DualPCA, s::ImprovedMLHGP, X_col::ColVecs, Y_mat; kwargs...) =
    _fit_dual_pca_imlhgp_mo(X_col, Y_mat; c.pratio_signal, c.pratio_noise, v = s.v, kwargs...)

_fit_coupled(c::ResidualPCA, ::Homoscedastic, X_col::ColVecs, Y_mat; kwargs...) =
    _fit_residual_pca_hom_mo(X_col, Y_mat; pratio = c.pratio, kwargs...)
_fit_coupled(c::ResidualPCA, s::MLHGP, X_col::ColVecs, Y_mat; kwargs...) =
    _fit_residual_pca_mlhgp_mo(X_col, Y_mat; pratio = c.pratio, s.max_iter, s.tol, kwargs...)
_fit_coupled(c::ResidualPCA, s::ImprovedMLHGP, X_col::ColVecs, Y_mat; kwargs...) =
    _fit_residual_pca_mo(X_col, Y_mat; pratio = c.pratio, v = s.v, kwargs...)

function _fit_mo_dispatch(
        noise::NoiseModel,
        coupling::MultiOutput,
        X_col::ColVecs,
        Y_mat::AbstractMatrix{<:Real};
        kwargs...,
    )
    size(Y_mat, 1) == 1 && return _fit_so(noise, X_col, vec(Y_mat); kwargs...)
    return _fit_coupled(coupling, noise, X_col, Y_mat; kwargs...)
end


## Unified MO router ##

"""
    fit(::Type{GaussianProcess}, X, Y; noise=ImprovedMLHGP(), corr=false, kwargs...)

Unified entry point for both SO (vector `y`) and MO (matrix / ColVecs / RowVecs `Y`).

**SO** (`y::AbstractVector{<:Real}`): `noise=` selects the model; `corr=` is ignored.

**MO** (`Y` multi-row): `noise::`[`NoiseModel`](@ref) selects the per-output/per-PC
noise model; `corr::`[`MultiOutput`](@ref) selects the output coupling.

| `corr`                        | Output coupling (per `noise` family)   |
|-------------------------------|----------------------------------------|
| `false` / `Independent()`     | `Independent*GP` (default)             |
| `true` / `DualPCA()`          | `DualPCA{ImprovedMLHGP,MLHGP,Hom}`     |
| `ResidualPCA()`               | `ResidualPCA{ImprovedMLHGP,MLHGP,Hom}` |

The PCA variance thresholds live on the coupling spec: `DualPCA(pratio_signal,
pratio_noise)`, `ResidualPCA(pratio)`. The noise-family hyperparameters live on
the noise spec: `ImprovedMLHGP(v)`, `MLHGP(max_iter, tol)`.
"""
function fit(
        ::Type{GaussianProcess},
        X::_GPInput,
        Y::_GPInput;
        noise::NoiseModel = ImprovedMLHGP(),
        corr::Union{Bool, MultiOutput} = false,
        kwargs...,
    )
    X_col = ColVecs(_to_colmajor(X))
    Y_mat = _to_colmajor_y(Y)
    return _fit_mo_dispatch(noise, _as_multioutput(corr), X_col, Y_mat; kwargs...)
end
