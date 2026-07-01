## Unified fit entry points ##
#
# Public API selectors (consumed here, never passed to inner fits):
#   noise::Symbol            — which noise model to use for each scalar component / PC
#   corr::Union{Bool,Symbol} — output coupling strategy:
#                               false       → Independent* (default)
#                               true/:dual  → DualPCAImprovedMLHGP (new default)
#                               :residual   → ResidualPCA* (old corr=true behavior)
#   pratio_trend::Real       — PCA variance-threshold for signal basis (corr=:dual only)
#   pratio_noise::Real       — PCA variance-threshold for noise basis (any corr≠false)
#   pratio::Real             — deprecated alias for pratio_noise
#
# Deprecated shims (still accepted):
#   method::Symbol (MISO-only router) → noise = method
#   pca::Bool → corr = :dual (was corr=true before)
#
# The inner helpers receive ONLY kwargs that flow to optimize_loss.
# They NEVER receive noise/corr/pratio*/method.

## noise-symbol → concrete abstract type map ##

function _noise_to_type(noise::Symbol)
    if noise === :heteroscedastic || noise === :imlhgp
        return ImprovedMLHGP
    elseif noise === :mlhgp
        return MLHGP
    elseif noise === :homoscedastic
        return HomoscedasticGP
    else
        throw(ArgumentError(
            "Unknown noise :$noise. Valid: :heteroscedastic (=:imlhgp), :mlhgp, :homoscedastic."))
    end
end

function _noise_to_method_sym(noise::Symbol)
    if noise === :heteroscedastic || noise === :imlhgp
        return :imlhgp
    elseif noise === :mlhgp
        return :mlhgp
    elseif noise === :homoscedastic
        return :homoscedastic
    else
        throw(ArgumentError(
            "Unknown noise :$noise. Valid: :heteroscedastic (=:imlhgp), :mlhgp, :homoscedastic."))
    end
end


## MISO dispatches ##

"""
    fit(::Type{HeteroscedasticGP}, X, y; kwargs...)

Train a heteroscedastic GP using the default algorithm (currently [`ImprovedMLHGP`](@ref)).
"""
fit(::Type{HeteroscedasticGP}, X::_GPInput, y::AbstractVector{<:Real};
    noise::Symbol = :heteroscedastic, multiple::Symbol = :independent,
    corr::Bool = false, pca::Bool = false, pratio::Real = 1.0, kwargs...) =
    fit(ImprovedMLHGP, X, y; kwargs...)

"""
    fit(::Type{GaussianProcess}, X, y; noise=:heteroscedastic, kwargs...)

Unified entry point for all MISO GP algorithms.

| `noise`            | Dispatches to                                  |
|--------------------|------------------------------------------------|
| `:heteroscedastic` | `fit(HeteroscedasticGP, ...)` (default: IMLHGP)|
| `:imlhgp`          | `fit(ImprovedMLHGP, ...)`                      |
| `:mlhgp`           | `fit(MLHGP, ...)`                              |
| `:homoscedastic`   | `fit(HomoscedasticGP, ...)`                    |

The legacy `method=` keyword is accepted as an alias for `noise=`.
"""
function fit(
        ::Type{GaussianProcess},
        X::_GPInput,
        y::AbstractVector{<:Real};
        noise::Symbol = :heteroscedastic,
        method::Symbol = noise,          # deprecated alias; noise= takes precedence
        multiple::Symbol = :independent, # MISO ignores this
        corr::Bool = false,              # MISO ignores this
        pca::Bool = false,               # MISO ignores this
        pratio::Real = 1.0,              # MISO ignores this
        kwargs...,
    )
    # Resolve: if user passed method= but not noise=, treat as noise=
    eff_noise = (noise === :heteroscedastic && method !== :heteroscedastic) ? method : noise
    if eff_noise === :heteroscedastic
        return fit(HeteroscedasticGP, X, y; kwargs...)
    elseif eff_noise === :imlhgp
        return fit(ImprovedMLHGP, X, y; kwargs...)
    elseif eff_noise === :mlhgp
        return fit(MLHGP, X, y; kwargs...)
    elseif eff_noise === :homoscedastic
        return fit(HomoscedasticGP, X, y; kwargs...)
    else
        throw(ArgumentError(
            "Unknown noise/method :$eff_noise. Valid: :heteroscedastic, :imlhgp, :mlhgp, :homoscedastic."))
    end
end


## MIMO private helpers (defined first to avoid forward references) ##
#
# Insertion order matters: _fit_dual_pca_imlhgp_mimo defined here alongside ResidualPCA helpers.

function _fit_independent_mimo(
        method::Symbol,
        X::_GPInput,
        Y::AbstractMatrix{<:Real};
        kwargs...,
    )
    D = size(Y, 1)
    if method === :heteroscedastic || method === :imlhgp
        return IndependentImprovedMLHGP(
            [fit(ImprovedMLHGP, X, Y[d, :]; kwargs...) for d in 1:D]
        )
    elseif method === :mlhgp
        return IndependentMLHGP([fit(MLHGP, X, Y[d, :]; kwargs...) for d in 1:D])
    elseif method === :homoscedastic
        return IndependentHomoscedasticGP(
            [fit(HomoscedasticGP, X, Y[d, :]; kwargs...) for d in 1:D]
        )
    else
        throw(ArgumentError(
            "Unknown noise method :$method. Valid: :heteroscedastic, :imlhgp, :mlhgp, :homoscedastic."))
    end
end

function _fit_residual_pca_mimo(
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
    X_mat = Matrix{T}(reduce(hcat, X_in))

    # Step 1: D independent trend GPs (homoscedastic).
    # kwargs flows through to fit(HomoscedasticGP); v= is absorbed by our signature.
    trend_init = [fit(HomoscedasticGP, X_in, Ỹ[d, :]; kwargs...) for d in 1:D]
    μ̂ = stack(mean(gp.ρ(X_in)) for gp in trend_init; dims = 1)  # D×N

    # Step 2: residuals, explicit centering, PCA on residuals (standardized space).
    R = Ỹ .- μ̂                                              # D×N
    R .-= mean(R; dims = 2)                                  # center rows explicitly
    pca_r = MultivariateStats.fit(MultivariateStats.PCA, R; mean = 0, maxoutdim = D)
    λ = MultivariateStats.principalvars(pca_r)
    V_full = MultivariateStats.projection(pca_r)             # D×D

    cum = cumsum(λ) ./ sum(λ)
    K = something(findfirst(≥(T(pratio)), T.(cum)), length(λ))

    V = V_full[:, 1:K]                                       # D×K noise loadings
    λ_pc = λ[1:K]
    λ_trunc = λ[K + 1:end]
    V_trunc = V_full[:, K + 1:end]
    λ_res = isempty(λ_trunc) ? zeros(T, D) : V_trunc .^ 2 * λ_trunc

    # Step 3: PC scores of residuals, pseudo-targets (IMLHGP-style).
    Z = V' * R                                               # K×N
    s_v = correction_factor(v)
    pseudo = [abs.(Z[k, :]) .^ v for k in 1:K]              # K vectors length N

    # Step 4: K noise moment GPs (one per PC, standard homoscedastic GP).
    noise_gps = [fit(HomoscedasticGP, X_in, pseudo[k]; kwargs...) for k in 1:K]

    # Step 5: per-point per-output aleatoric noise at training points.
    σ²_z_train = stack(
        moment_to_noise_var(mean(noise_gps[k].ρ(X_in)), v, s_v)
        for k in 1:K; dims = 1
    )                                                        # K×N
    ε²_train = V .^ 2 * σ²_z_train .+ λ_res                 # D×N aleatoric per-point

    # Step 5 (cont.): refit trend GPs with estimated per-point het noise.
    # Use the kernel from each trend GP (so the refit uses the same optimized kernel).
    δ_max_val = T(get(Dict(kwargs), :δ_max, 1e-3))
    trend_refit = Vector{MISOHomoscedasticGP{T, P}}(undef, D)
    for d in 1:D
        k_d = trend_init[d].kernel
        ϵ_d = sqrt.(max.(ε²_train[d, :], zero(T)))
        θ_f = (trend_init[d].θ..., ϵ = ϵ_d)
        ρ_f, δ_used = _fit_with_jitter(0, δ_max_val) do δ_curr
            build_het_post(k_d, θ_f, X_in, Ỹ[d, :], δ_curr)
        end
        if δ_used > 0
            θ_f = (θ_f..., ϵ = sqrt.(θ_f.ϵ .^ 2 .+ δ_used))
        end
        lml = -het_loss(k_d, θ_f, X_in, Ỹ[d, :], 0)
        trend_refit[d] = MISOHomoscedasticGP{T, P}(ρ_f, θ_f, T(lml), k_d, X_mat, Vector{T}(Ỹ[d, :]))
    end

    return ResidualPCAImprovedMLHGP{T, P, D}(std_t, V, λ_pc, λ_res, trend_refit, noise_gps, v)
end

function _fit_residual_pca_mlhgp_mimo(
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
    X_mat = Matrix{T}(reduce(hcat, X_in))

    # Step 1: D independent trend GPs (homoscedastic)
    trend_init = [fit(HomoscedasticGP, X_in, Ỹ[d, :]; kwargs...) for d in 1:D]
    μ̂ = stack(mean(gp.ρ(X_in)) for gp in trend_init; dims = 1)  # D×N

    # Step 2: residuals, centering, PCA on noise residuals
    R = Ỹ .- μ̂
    R .-= mean(R; dims = 2)
    pca_r = MultivariateStats.fit(MultivariateStats.PCA, R; mean = 0, maxoutdim = D)
    λ = MultivariateStats.principalvars(pca_r)
    V_full = MultivariateStats.projection(pca_r)

    cum = cumsum(λ) ./ sum(λ)
    K = something(findfirst(≥(T(pratio)), T.(cum)), length(λ))

    V = V_full[:, 1:K]
    λ_pc = λ[1:K]
    λ_trunc = λ[K + 1:end]
    V_trunc = V_full[:, K + 1:end]
    λ_res = isempty(λ_trunc) ? zeros(T, D) : V_trunc .^ 2 * λ_trunc

    # Step 3: PC scores + MLHGP EM loop per PC (Kersting 2007, Algorithm 1 in Zhang & Ni 2020)
    # Each fit(MLHGP, ...) call runs the full iterative EM loop internally.
    # All GPs inside fit(MLHGP,...) are HomoscedasticGPs; heteroscedasticity emerges from the loop.
    Z = V' * R  # K×N
    noise_gps = [fit(MLHGP, X_in, Z[k, :]; max_iter, tol, kwargs...) for k in 1:K]

    # Step 4: per-output aleatoric noise at training points from G2_k (log-variance GP)
    σ²_z_train = stack(
        max.(0, exp.(mean(noise_gps[k].noise.ρ(X_in))))
        for k in 1:K; dims = 1
    )  # K×N
    ε²_train = V .^ 2 * σ²_z_train .+ λ_res  # D×N

    # Step 5: refit D trend GPs with estimated per-point het noise
    δ_max_val = T(get(Dict(kwargs), :δ_max, 1e-3))
    trend_refit = Vector{MISOHomoscedasticGP{T, P}}(undef, D)
    for d in 1:D
        k_d = trend_init[d].kernel
        ϵ_d = sqrt.(max.(ε²_train[d, :], zero(T)))
        θ_f = (trend_init[d].θ..., ϵ = ϵ_d)
        ρ_f, δ_used = _fit_with_jitter(0, δ_max_val) do δ_curr
            build_het_post(k_d, θ_f, X_in, Ỹ[d, :], δ_curr)
        end
        if δ_used > 0
            θ_f = (θ_f..., ϵ = sqrt.(θ_f.ϵ .^ 2 .+ δ_used))
        end
        lml = -het_loss(k_d, θ_f, X_in, Ỹ[d, :], 0)
        trend_refit[d] = MISOHomoscedasticGP{T, P}(ρ_f, θ_f, T(lml), k_d, X_mat, Vector{T}(Ỹ[d, :]))
    end

    return ResidualPCAMLHGP{T, P, D}(std_t, V, λ_pc, λ_res, trend_refit, noise_gps)
end


function _fit_dual_pca_imlhgp_mimo(
        X::_GPInput,
        Y::AbstractMatrix{<:Real};
        pratio_trend::Real = 1.0,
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
    X_mat = Matrix{T}(reduce(hcat, X_in))

    # Step 1: D independent HomoscedasticGPs → smoothed posterior means F̄
    trend_init_d = [fit(HomoscedasticGP, X_in, Ỹ[d, :]; kwargs...) for d in 1:D]
    F̄ = stack(mean(gp.ρ(X_in)) for gp in trend_init_d; dims = 1)  # D×N

    # Step 2: signal PCA on F̄ (noise-immune: posterior means filter out het noise).
    # Center F̄ before PCA to capture directions of shared variation, not mean offsets.
    F̄_centered = F̄ .- mean(F̄; dims = 2)
    pca_f = MultivariateStats.fit(MultivariateStats.PCA, F̄_centered; mean = 0, maxoutdim = D)
    λ_f_all = MultivariateStats.principalvars(pca_f)
    W_full = MultivariateStats.projection(pca_f)   # D×D

    cum_f = cumsum(λ_f_all) ./ sum(λ_f_all)
    K_f = something(findfirst(≥(T(pratio_trend)), T.(cum_f)), length(λ_f_all))
    W = W_full[:, 1:K_f]     # D×K_f signal loadings
    λ_f = λ_f_all[1:K_f]

    # Step 3: latent trend projections (K_f × N)
    T_lat = W' * Ỹ   # avoid shadowing eltype T; use T_lat for latent score matrix

    # Step 4: K_f HomoscedasticGPs on rows of T_lat (initial latent trend fits)
    latent_init = [fit(HomoscedasticGP, X_in, T_lat[k, :]; kwargs...) for k in 1:K_f]
    T̂ = stack(mean(gp.ρ(X_in)) for gp in latent_init; dims = 1)  # K_f × N

    # Step 5: trend reconstruction + residuals (center per row; do NOT rescale)
    Ŷ = W * T̂
    R = Ỹ .- Ŷ
    R .-= mean(R; dims = 2)

    # Step 6: noise PCA on R (same as _fit_residual_pca_mimo)
    pca_r = MultivariateStats.fit(MultivariateStats.PCA, R; mean = 0, maxoutdim = D)
    λ_ε_all = MultivariateStats.principalvars(pca_r)
    V_full = MultivariateStats.projection(pca_r)   # D×D

    cum_ε = cumsum(λ_ε_all) ./ sum(λ_ε_all)
    K_ε = something(findfirst(≥(T(pratio_noise)), T.(cum_ε)), length(λ_ε_all))
    V = V_full[:, 1:K_ε]
    λ_ε = λ_ε_all[1:K_ε]
    λ_trunc = λ_ε_all[K_ε + 1:end]
    V_trunc = V_full[:, K_ε + 1:end]
    λ_res = isempty(λ_trunc) ? zeros(T, D) : V_trunc .^ 2 * λ_trunc

    # Step 7: PC scores of residuals + IMLHGP pseudo-targets
    Z = V' * R   # K_ε × N
    s_v = correction_factor(v)
    pseudo = [abs.(Z[k, :]) .^ v for k in 1:K_ε]

    # Step 8: K_ε noise moment GPs
    noise_gps = [fit(HomoscedasticGP, X_in, pseudo[k]; kwargs...) for k in 1:K_ε]
    σ²_z_train = stack(
        moment_to_noise_var(mean(noise_gps[k].ρ(X_in)), v, s_v)
        for k in 1:K_ε; dims = 1
    )  # K_ε × N

    # Step 9: coupling — project noise covariance to latent trend space.
    # ε²_T[k,n] = Σ_j (W'V)[k,j]² σ²_z[j,n] + Σ_d W[d,k]² λ_res[d]
    # Avoids materializing the full D×D×N covariance.
    C = W' * V                                 # K_f × K_ε
    W2_λres = (W .^ 2)' * λ_res               # K_f
    ε²_T_train = C .^ 2 * σ²_z_train .+ W2_λres  # K_f × N

    # Step 10: refit K_f latent trend GPs with heteroscedastic noise ε²_T
    δ_max_val = T(get(Dict(kwargs), :δ_max, 1e-3))
    trend_refit = Vector{MISOHomoscedasticGP{T, P}}(undef, K_f)
    for k in 1:K_f
        k_k = latent_init[k].kernel
        ϵ_k = sqrt.(max.(ε²_T_train[k, :], zero(T)))
        θ_k = (latent_init[k].θ..., ϵ = ϵ_k)
        ρ_k, δ_used = _fit_with_jitter(0, δ_max_val) do δ_curr
            build_het_post(k_k, θ_k, X_in, T_lat[k, :], δ_curr)
        end
        if δ_used > 0
            θ_k = (θ_k..., ϵ = sqrt.(θ_k.ϵ .^ 2 .+ δ_used))
        end
        lml = -het_loss(k_k, θ_k, X_in, T_lat[k, :], 0)
        trend_refit[k] = MISOHomoscedasticGP{T, P}(
            ρ_k, θ_k, T(lml), k_k, X_mat, Vector{T}(T_lat[k, :])
        )
    end

    return DualPCAImprovedMLHGP{T, P, D}(std_t, W, V, λ_f, λ_ε, λ_res, trend_refit, noise_gps, v)
end


## Shared MIMO input normalisation + coupling dispatch ##

function _fit_mimo_dispatch(
        noise_sym::Symbol,
        corr::Union{Bool, Symbol},
        X_col::ColVecs,
        Y_mat::AbstractMatrix{<:Real};
        pratio_trend::Real = 1.0,
        pratio_noise::Real = 1.0,
        kwargs...,
    )
    D = size(Y_mat, 1)
    D == 1 && return fit(_noise_to_type(noise_sym), X_col, vec(Y_mat); kwargs...)

    corr_eff = corr === true ? :dual : corr
    if corr_eff === :dual
        return _fit_dual_pca_imlhgp_mimo(X_col, Y_mat; pratio_trend, pratio_noise, kwargs...)
    elseif corr_eff === :residual
        if noise_sym === :mlhgp
            return _fit_residual_pca_mlhgp_mimo(X_col, Y_mat; pratio = pratio_noise, kwargs...)
        else
            return _fit_residual_pca_mimo(X_col, Y_mat; pratio = pratio_noise, kwargs...)
        end
    else
        return _fit_independent_mimo(noise_sym, X_col, Y_mat; kwargs...)
    end
end


## Concrete-type MIMO dispatches ##
#
# All of pca/noise/multiple/pratio/corr/method are consumed HERE — never passed into
# the inner MISO fits — so they never bleed to optimize_loss.

function fit(
        ::Type{HomoscedasticGP},
        X::_GPInput,
        Y::_GPInput;
        noise::Symbol = :homoscedastic,
        corr::Union{Bool, Symbol} = false,
        pratio::Real = 1.0,
        kwargs...,
    )
    X_col = ColVecs(_to_colmajor(X))
    Y_mat = _to_colmajor_y(Y)
    return _fit_mimo_dispatch(:homoscedastic, corr, X_col, Y_mat; pratio_noise = pratio, kwargs...)
end

function fit(
        ::Type{MLHGP},
        X::_GPInput,
        Y::_GPInput;
        noise::Symbol = :mlhgp,
        corr::Union{Bool, Symbol} = false,
        pratio::Real = 1.0,
        kwargs...,
    )
    X_col = ColVecs(_to_colmajor(X))
    Y_mat = _to_colmajor_y(Y)
    return _fit_mimo_dispatch(:mlhgp, corr, X_col, Y_mat; pratio_noise = pratio, kwargs...)
end

function fit(
        ::Type{ImprovedMLHGP},
        X::_GPInput,
        Y::_GPInput;
        noise::Symbol = :imlhgp,
        corr::Union{Bool, Symbol} = false,
        pratio::Real = 1.0,
        kwargs...,
    )
    X_col = ColVecs(_to_colmajor(X))
    Y_mat = _to_colmajor_y(Y)
    return _fit_mimo_dispatch(:imlhgp, corr, X_col, Y_mat; pratio_noise = pratio, kwargs...)
end

function fit(
        ::Type{HeteroscedasticGP},
        X::_GPInput,
        Y::_GPInput;
        noise::Symbol = :heteroscedastic,
        corr::Union{Bool, Symbol} = false,
        pratio::Real = 1.0,
        kwargs...,
    )
    X_col = ColVecs(_to_colmajor(X))
    Y_mat = _to_colmajor_y(Y)
    return _fit_mimo_dispatch(:imlhgp, corr, X_col, Y_mat; pratio_noise = pratio, kwargs...)
end


## Unified MIMO router ##

"""
    fit(::Type{GaussianProcess}, X, Y; noise=:heteroscedastic, corr=false,
        pratio_trend=1.0, pratio_noise=1.0, kwargs...)

Unified entry point for both MISO (vector `y`) and MIMO (matrix / ColVecs / RowVecs `Y`).

**MISO** (`y::AbstractVector{<:Real}`): `noise=` selects the model; `corr=`, `pratio_*=`
are ignored.

**MIMO** (`Y` multi-row):

| `noise`            | Noise model per output / PC          |
|--------------------|--------------------------------------|
| `:heteroscedastic` | Improved MLHGP (default)             |
| `:imlhgp`          | Improved MLHGP                       |
| `:mlhgp`           | Original MLHGP                       |
| `:homoscedastic`   | Homoscedastic GP                     |

| `corr`       | `noise`      | Output coupling                          |
|--------------|--------------|------------------------------------------|
| `false`      | any          | `Independent*GP` (default)              |
| `true`/`:dual` | `:imlhgp`  | `DualPCAImprovedMLHGP`                  |
| `:residual`  | `:imlhgp`   | `ResidualPCAImprovedMLHGP`              |
| `:residual`  | `:mlhgp`    | `ResidualPCAMLHGP`                      |

`pratio_trend` controls the signal PCA variance threshold (DualPCA only).
`pratio_noise` controls the noise PCA variance threshold (any `corr≠false`).
`pratio` is a deprecated alias for `pratio_noise`.

**Deprecated shims (still accepted):**
- `method=:mlhgp` → `noise=:mlhgp` (MISO only)
- `pca=true` → `corr=:dual`
- `pratio=x` → `pratio_noise=x`
"""
function fit(
        ::Type{GaussianProcess},
        X::_GPInput,
        Y::_GPInput;
        noise::Symbol = :heteroscedastic,
        method::Symbol = noise,                  # deprecated alias; noise= takes precedence
        corr::Union{Bool, Symbol} = false,
        pca::Bool = false,                       # deprecated: maps to corr=:dual
        pratio::Real = 1.0,                      # deprecated alias for pratio_noise
        pratio_trend::Real = 1.0,
        pratio_noise::Real = pratio,
        kwargs...,
    )
    X_col = ColVecs(_to_colmajor(X))
    Y_mat = _to_colmajor_y(Y)
    eff_noise = (noise === :heteroscedastic && method !== :heteroscedastic) ? method : noise
    # pca=true maps to :dual (was corr=true, which now also means :dual)
    eff_corr = pca ? :dual : corr === true ? :dual : corr
    # Scalar-output shortcut → MISO
    if size(Y_mat, 1) == 1
        return fit(GaussianProcess, X_col, vec(Y_mat); noise = eff_noise, kwargs...)
    end
    return _fit_mimo_dispatch(eff_noise, eff_corr, X_col, Y_mat; pratio_trend, pratio_noise, kwargs...)
end
