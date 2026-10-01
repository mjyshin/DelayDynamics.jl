## Shared PCA truncation ##

# Row-centered PCA of `R` (D×N) truncated at explained-variance ratio `pratio`: retained
# loadings `W` (D×K) and variances `λ_pc`, and dropped loadings and variances.
function _truncated_pca(R::AbstractMatrix{T}, pratio::Real) where {T}
    D = size(R, 1)
    pca = MultivariateStats.fit(MultivariateStats.PCA, R .- mean(R; dims = 2);
        mean = 0, maxoutdim = D)
    λ = MultivariateStats.principalvars(pca)
    W_full = MultivariateStats.projection(pca)
    K = something(findfirst(≥(T(pratio)), T.(cumsum(λ) ./ sum(λ))), length(λ))
    return W_full[:, 1:K], λ[1:K], W_full[:, (K + 1):end], λ[(K + 1):end]
end

# Per-output variance of the dropped components, for the `scale=false` ResidualPCA types
_dropped_diag(W_drop, λ_drop) = W_drop .^ 2 * λ_drop # TODO keeps only the diagonal of the dropped covariance; ResidualPCAGP keeps all of it

## MO fitting — Independent ##

function _fit_independent_mo(n::Homoscedastic, X::_GPInput, Y::AbstractMatrix{<:Real}; kwargs...)
    IndependentHomoscedasticGP([_fit_so(n, X, Y[d, :]; kwargs...) for d in axes(Y, 1)])
end
function _fit_independent_mo(n::MLHGP, X::_GPInput, Y::AbstractMatrix{<:Real}; kwargs...)
    IndependentMLHGP([_fit_so(n, X, Y[d, :]; kwargs...) for d in axes(Y, 1)])
end
function _fit_independent_mo(n::ImprovedMLHGP, X::_GPInput, Y::AbstractMatrix{<:Real}; kwargs...)
    IndependentImprovedMLHGP([_fit_so(n, X, Y[d, :]; kwargs...) for d in axes(Y, 1)])
end

## MO fitting — ResidualPCA ##

function _fit_residual_pca_mo(
        X::_GPInput,
        Y::AbstractMatrix{<:Real};
        pratio::Real = 1.0,
        v::Int = 1,
        kwargs...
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
    # kwargs flows through to fit(AbstractHomoscedasticGP). v= is absorbed by our signature.
    signal_init = [fit(AbstractHomoscedasticGP, X_in, Ỹ[d, :]; kwargs...) for d in 1:D]
    μ̂ = T.(stack(mean(gp.ρ(X_in)) for gp in signal_init; dims = 1))  # D×N

    # Step 2: residuals, LOO-corrected (see _loo_correct_residual: the in-sample
    # residual is attenuated by each point's own hat value H_ii, since the signal GP
    # was fit to the same data it's evaluated on), explicit centering, PCA on
    # residuals (standardized space).
    R = Ỹ .- μ̂                                              # D×N
    hat = T.(stack(_hat_diag(signal_init[d].ρ, signal_init[d].θ.ϵ^2) for d in 1:D; dims = 1))  # D×N
    R = _loo_correct_residual(R, hat)
    R .-= mean(R; dims = 2)                                  # center rows explicitly
    W, λ_pc, W_drop, λ_drop = _truncated_pca(R, pratio)      # D×K noise loadings
    λ_res = _dropped_diag(W_drop, λ_drop)
    K = length(λ_pc)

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
        signal_refit[d] = SOHomoscedasticGP{T, P}(
            ρ_f, θ_f, T(lml), k_d, X_mat, Vector{T}(Ỹ[d, :]))
    end

    return ResidualPCAImprovedMLHGP{T, P, D}(
        std_t, W, λ_pc, λ_res, signal_refit, noise_gps, v)
end

function _fit_residual_pca_mlhgp_mo(
        X::_GPInput,
        Y::AbstractMatrix{<:Real};
        pratio::Real = 1.0,
        max_iter::Int = 20,
        tol::Real = 1.0e-4,
        kwargs...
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

    # Step 2: LOO-corrected residuals (see core.jl's _loo_correct_residual), centering,
    # PCA on noise residuals
    R = Ỹ .- μ̂
    hat = T.(stack(_hat_diag(signal_init[d].ρ, signal_init[d].θ.ϵ^2) for d in 1:D; dims = 1))
    R = _loo_correct_residual(R, hat)
    R .-= mean(R; dims = 2)
    W, λ_pc, W_drop, λ_drop = _truncated_pca(R, pratio)      # D×K noise loadings
    λ_res = _dropped_diag(W_drop, λ_drop)
    K = length(λ_pc)

    # Step 3: PC scores + AbstractMLHGP EM loop per PC (Kersting 2007, Algorithm 1 in Zhang & Ni 2020)
    # Each fit(AbstractMLHGP, ...) call runs the full iterative EM loop internally.
    # All GPs inside fit(AbstractMLHGP,...) are HomoscedasticGPs. Heteroscedasticity emerges from the loop.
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
        signal_refit[d] = SOHomoscedasticGP{T, P}(
            ρ_f, θ_f, T(lml), k_d, X_mat, Vector{T}(Ỹ[d, :]))
    end

    return ResidualPCAMLHGP{T, P, D}(std_t, W, λ_pc, λ_res, signal_refit, noise_gps)
end

# Residual-PCA with a homoscedastic (input-constant) noise model. The per-PC noise variance
# is the PCA eigenvalue (σ²_z,k = Var(W[:,k]ᵀR) = λ_pc[k]). This model needs no noise-moment
# GPs and no `v`.
function _fit_residual_pca_hom_mo(
        X::_GPInput,
        Y::AbstractMatrix{<:Real};
        pratio::Real = 1.0,
        kwargs...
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

    # Step 2: LOO-corrected residuals (see core.jl's _loo_correct_residual), centering,
    # PCA on residuals
    R = Ỹ .- μ̂
    hat = T.(stack(_hat_diag(signal_init[d].ρ, signal_init[d].θ.ϵ^2) for d in 1:D; dims = 1))
    R = _loo_correct_residual(R, hat)
    R .-= mean(R; dims = 2)
    W, λ_pc, W_drop, λ_drop = _truncated_pca(R, pratio)   # λ_pc: constant per-PC noise variances
    λ_res = _dropped_diag(W_drop, λ_drop)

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
        signal_refit[d] = SOHomoscedasticGP{T, P}(
            ρ_d, θ_d, T(lml), k_d, X_mat, Vector{T}(Ỹ[d, :]))
    end

    return ResidualPCAHomoscedasticGP{T, P, D}(std_t, W, λ_pc, λ_res, signal_refit)
end

## MO fitting — DualPCA ##

function _fit_dual_pca_imlhgp_mo(
        X::_GPInput,
        Y::AbstractMatrix{<:Real};
        pratio_signal::Real = 1.0,
        pratio_noise::Real = 1.0,
        v::Int = 1,
        kwargs...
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
    T_lat = V' * Ỹ   # avoid shadowing eltype T. Use T_lat for latent score matrix

    # Step 4: K_f HomoscedasticGPs on rows of T_lat (initial latent signal fits)
    latent_init = [fit(AbstractHomoscedasticGP, X_in, T_lat[k, :]; kwargs...)
                   for k in 1:K_f]
    T̂ = T.(stack(mean(gp.ρ(X_in)) for gp in latent_init; dims = 1))  # K_f × N

    # Step 5: LOO-corrected latent residual (see core.jl's _loo_correct_residual — the
    # latent signal GPs were fit to the same T_lat they're evaluated on here), projected
    # back to D-space before noise PCA. R = (Ỹ - Ŷ) + V·(e_lat_corr - e_lat) equals the
    # orthogonal-complement part of Ỹ (untouched, no smoothing bias) plus the
    # LOO-corrected latent residual re-expressed in D-space.
    e_lat = T_lat .- T̂                                                # K_f×N
    hat_lat = T.(stack(
        _hat_diag(latent_init[k].ρ, latent_init[k].θ.ϵ^2) for k in 1:K_f; dims = 1))
    e_lat_corr = _loo_correct_residual(e_lat, hat_lat)
    Ŷ = V * T̂
    R = Ỹ .- Ŷ .+ V * (e_lat_corr .- e_lat)
    R .-= mean(R; dims = 2)

    # Step 6: noise PCA on R (same as _fit_residual_pca_mo)
    pca_r = MultivariateStats.fit(MultivariateStats.PCA, R; mean = 0, maxoutdim = D)
    λ_ϵ_all = MultivariateStats.principalvars(pca_r)
    W_full = MultivariateStats.projection(pca_r)   # D×D

    cum_ϵ = cumsum(λ_ϵ_all) ./ sum(λ_ϵ_all)
    K_ϵ = something(findfirst(≥(T(pratio_noise)), T.(cum_ϵ)), length(λ_ϵ_all))
    W = W_full[:, 1:K_ϵ]
    λ_ϵ = λ_ϵ_all[1:K_ϵ]
    λ_trunc = λ_ϵ_all[(K_ϵ + 1):end]
    W_trunc = W_full[:, (K_ϵ + 1):end]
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

    return DualPCAImprovedMLHGP{T, P, D}(
        std_t, V, W, λ_f, λ_ϵ, λ_res, signal_refit, noise_gps, v)
end

function _fit_dual_pca_mlhgp_mo(
        X::_GPInput,
        Y::AbstractMatrix{<:Real};
        pratio_signal::Real = 1.0,
        pratio_noise::Real = 1.0,
        max_iter::Int = 20,
        tol::Real = 1.0e-4,
        kwargs...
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
    latent_init = [fit(AbstractHomoscedasticGP, X_in, T_lat[k, :]; kwargs...)
                   for k in 1:K_f]
    T̂ = T.(stack(mean(gp.ρ(X_in)) for gp in latent_init; dims = 1))

    # Step 5: LOO-corrected latent residual (see core.jl's _loo_correct_residual),
    # projected back to D-space before noise PCA (see _fit_dual_pca_imlhgp_mo for the
    # derivation of this formula).
    e_lat = T_lat .- T̂
    hat_lat = T.(stack(
        _hat_diag(latent_init[k].ρ, latent_init[k].θ.ϵ^2) for k in 1:K_f; dims = 1))
    e_lat_corr = _loo_correct_residual(e_lat, hat_lat)
    Ŷ = V * T̂
    R = Ỹ .- Ŷ .+ V * (e_lat_corr .- e_lat)
    R .-= mean(R; dims = 2)

    # Step 6: noise PCA on R
    pca_r = MultivariateStats.fit(MultivariateStats.PCA, R; mean = 0, maxoutdim = D)
    λ_ϵ_all = MultivariateStats.principalvars(pca_r)
    W_full = MultivariateStats.projection(pca_r)

    cum_ϵ = cumsum(λ_ϵ_all) ./ sum(λ_ϵ_all)
    K_ϵ = something(findfirst(≥(T(pratio_noise)), T.(cum_ϵ)), length(λ_ϵ_all))
    W = W_full[:, 1:K_ϵ]
    λ_ϵ = λ_ϵ_all[1:K_ϵ]
    λ_trunc = λ_ϵ_all[(K_ϵ + 1):end]
    W_trunc = W_full[:, (K_ϵ + 1):end]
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

# DualPCA with a homoscedastic noise model. σ²_z,k = λ_ϵ[k] is constant, so the coupling
# term ϵ²_T is constant. Latent signal GPs carry constant scalar noise.
function _fit_dual_pca_hom_mo(
        X::_GPInput,
        Y::AbstractMatrix{<:Real};
        pratio_signal::Real = 1.0,
        pratio_noise::Real = 1.0,
        kwargs...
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
    latent_init = [fit(AbstractHomoscedasticGP, X_in, T_lat[k, :]; kwargs...)
                   for k in 1:K_f]
    T̂ = T.(stack(mean(gp.ρ(X_in)) for gp in latent_init; dims = 1))

    # Step 5: LOO-corrected latent residual (see core.jl's _loo_correct_residual),
    # projected back to D-space before noise PCA (see _fit_dual_pca_imlhgp_mo for the
    # derivation of this formula).
    e_lat = T_lat .- T̂
    hat_lat = T.(stack(
        _hat_diag(latent_init[k].ρ, latent_init[k].θ.ϵ^2) for k in 1:K_f; dims = 1))
    e_lat_corr = _loo_correct_residual(e_lat, hat_lat)
    Ŷ = V * T̂
    R = Ỹ .- Ŷ .+ V * (e_lat_corr .- e_lat)
    R .-= mean(R; dims = 2)

    # Step 6: noise PCA on R → W, λ_ϵ (constant per-PC noise variances), λ_res
    pca_r = MultivariateStats.fit(MultivariateStats.PCA, R; mean = 0, maxoutdim = D)
    λ_ϵ_all = MultivariateStats.principalvars(pca_r)
    W_full = MultivariateStats.projection(pca_r)

    cum_ϵ = cumsum(λ_ϵ_all) ./ sum(λ_ϵ_all)
    K_ϵ = something(findfirst(≥(T(pratio_noise)), T.(cum_ϵ)), length(λ_ϵ_all))
    W = W_full[:, 1:K_ϵ]
    λ_ϵ = λ_ϵ_all[1:K_ϵ]
    λ_trunc = λ_ϵ_all[(K_ϵ + 1):end]
    W_trunc = W_full[:, (K_ϵ + 1):end]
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

## MO fitting — ResidualCopula ##

# Exact LOO standardized residuals `z` and hat diagonal `H` of an SO GP at its training
# points (Rasmussen & Williams §5.4.2); `H` uses the same identity as `_hat_diag`.
function _loo_z_and_hat(m)
    ρ = _signal_post(m)
    c = diag(inv(ρ.data.C))
    return ρ.data.α ./ sqrt.(c), 1 .- _train_noise_var(m) .* c
end

# Correlation of the normal scores Φ⁻¹(U), U ~ C: exact for the Gaussian copula, Monte Carlo otherwise
_normal_scores_cor(C::GaussianCopula) = Matrix(params(C).Σ)
function _normal_scores_cor(C::Copulas.Copula)
    cor(quantile.(Normal(), rand(Random.Xoshiro(0), C, 100_000)); dims = 2)
end

# LOO standardized residuals of `base` (D×N), the training points where every output's
# hat value is ≤ `default_loo_hat_max`, and the mean of 1 - H_ii over all points.
function _loo_scores(base::_IndependentMOGP{T}) where {T}
    zh = [_loo_z_and_hat(m) for m in base.models]
    Z = T.(stack(first.(zh); dims = 1))                     # posterior data can be promoted
    H = T.(stack(last.(zh); dims = 1))
    keep = vec(all(H .<= default_loo_hat_max; dims = 1))
    count(keep) > size(Z, 1) || throw(ArgumentError(
        "only $(count(keep)) training points have every hat value ≤ $default_loo_hat_max; " *
        "the signal GPs interpolate the data and the noise dependence cannot be fit"))
    return Z, keep, mean(1 .- H)
end

function _fit_residual_copula_mo(
        c::ResidualCopula, n::NoiseModel, X_col::ColVecs, Y_mat::AbstractMatrix{<:Real};
        kwargs...
)
    base = _fit_independent_mo(n, X_col, Y_mat; kwargs...)
    Z, keep, mean_a = _loo_scores(base)
    copula = fit(c.family, Copulas.pseudos(Z[:, keep]))
    return ResidualCopulaGP(base, copula, _normal_scores_cor(copula), mean_a)
end

## MO fitting — ResidualPCA (scaled residuals) ##

# Per-PC variance models σ_k²(x) for the PC scores `S` (K×N), one per noise family
_fit_pc_var(::Homoscedastic, X, S; kwargs...) = SOHomoscedasticGP{eltype(S), length(X[1])}[]
function _fit_pc_var(n::ImprovedMLHGP, X, S; kwargs...)
    [fit(AbstractHomoscedasticGP, X, abs.(S[k, :]) .^ n.v; kwargs...) for k in axes(S, 1)]
end
function _fit_pc_var(n::MLHGP, X, S; kwargs...)
    [fit(AbstractMLHGP, X, S[k, :]; n.max_iter, n.tol, kwargs...) for k in axes(S, 1)]
end

function _fit_scaled_residual_pca_mo(
        c::ResidualPCA, n::NoiseModel, X_col::ColVecs, Y_mat::AbstractMatrix{<:Real};
        kwargs...
)
    base = _fit_independent_mo(n, X_col, Y_mat; kwargs...)
    Z, keep, mean_a = _loo_scores(base)
    Zk = Z[:, keep]
    W, λ_pc, W_drop, λ_drop = _truncated_pca(Zk, c.pratio)
    S = W' * (Zk .- mean(Zk; dims = 2))                      # K×N_kept PC scores
    pcs = _fit_pc_var(n, ColVecs(X_col.X[:, keep]), S; kwargs...)
    return ResidualPCAGP(base, W, λ_pc, W_drop .* sqrt.(λ_drop'), pcs, mean_a)
end

## MO dispatch — routes (coupling × noise) spec pairs to the family-specific fit ##
#
# The spec's bundled hyperparameters (pratios / v / max_iter / tol) are unpacked here and
# never leak into the inner SO fits.

function _fit_coupled(::Independent, n::NoiseModel, X_col::ColVecs, Y_mat; kwargs...)
    _fit_independent_mo(n, X_col, Y_mat; kwargs...)
end

function _fit_coupled(c::DualPCA, ::Homoscedastic, X_col::ColVecs, Y_mat; kwargs...)
    _fit_dual_pca_hom_mo(X_col, Y_mat; c.pratio_signal, c.pratio_noise, kwargs...)
end
function _fit_coupled(c::DualPCA, s::MLHGP, X_col::ColVecs, Y_mat; kwargs...)
    _fit_dual_pca_mlhgp_mo(
        X_col, Y_mat; c.pratio_signal, c.pratio_noise, s.max_iter, s.tol, kwargs...)
end
function _fit_coupled(c::DualPCA, s::ImprovedMLHGP, X_col::ColVecs, Y_mat; kwargs...)
    _fit_dual_pca_imlhgp_mo(
        X_col, Y_mat; c.pratio_signal, c.pratio_noise, v = s.v, kwargs...)
end

function _fit_residual_pca(
        c::ResidualPCA, ::Homoscedastic, X_col::ColVecs, Y_mat; kwargs...)
    _fit_residual_pca_hom_mo(X_col, Y_mat; pratio = c.pratio, kwargs...)
end
function _fit_residual_pca(c::ResidualPCA, s::MLHGP, X_col::ColVecs, Y_mat; kwargs...)
    _fit_residual_pca_mlhgp_mo(
        X_col, Y_mat; pratio = c.pratio, s.max_iter, s.tol, kwargs...)
end
function _fit_residual_pca(
        c::ResidualPCA, s::ImprovedMLHGP, X_col::ColVecs, Y_mat; kwargs...)
    _fit_residual_pca_mo(X_col, Y_mat; pratio = c.pratio, v = s.v, kwargs...)
end

function _fit_coupled(c::ResidualPCA, n::NoiseModel, X_col::ColVecs, Y_mat; kwargs...)
    c.scale && return _fit_scaled_residual_pca_mo(c, n, X_col, Y_mat; kwargs...)
    return _fit_residual_pca(c, n, X_col, Y_mat; kwargs...)
end

function _fit_coupled(c::ResidualCopula, n::NoiseModel, X_col::ColVecs, Y_mat; kwargs...)
    _fit_residual_copula_mo(c, n, X_col, Y_mat; kwargs...)
end

function _fit_mo_dispatch(
        noise::NoiseModel,
        coupling::MultiOutput,
        X_col::ColVecs,
        Y_mat::AbstractMatrix{<:Real};
        kwargs...
)
    if size(Y_mat, 1) == 1
        coupling isa Independent ||
            @warn "$(nameof(typeof(coupling))) coupling requested " *
                  "but output has only 1 variable — correlation is undefined for a single " *
                  "output; fitting an independent single-output GP instead."
        return _fit_so(noise, X_col, vec(Y_mat); kwargs...)
    end
    return _fit_coupled(coupling, noise, X_col, Y_mat; kwargs...)
end
