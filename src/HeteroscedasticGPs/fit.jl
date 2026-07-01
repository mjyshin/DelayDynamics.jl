## Unified fit entry points ##
#
# Public API selectors (consumed here, never passed to inner fits):
#   noise::Symbol  — which noise model to use for each scalar component / PC
#   corr::Bool     — true → ResidualPCA coupled noise; false → independent per output
#   pratio::Real   — PCA variance-threshold (only used when corr=true)
#
# Deprecated shim (still accepted):
#   method::Symbol (MISO-only router) → noise = method  (already the same symbol set)
#
# The inner helpers (_fit_independent_mimo, _fit_residual_pca_mimo,
# _fit_residual_pca_mlhgp_mimo) and the MISO fits receive ONLY kwargs that flow to
# optimize_loss: (kernel, θ_init, δ, δ_max, v, optimizer, backend, ...)
# They NEVER receive noise/corr/pratio/method.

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


## Shared MIMO input normalisation + coupling dispatch ##

function _fit_mimo_dispatch(
        noise_sym::Symbol,
        corr::Bool,
        X_col::ColVecs,
        Y_mat::AbstractMatrix{<:Real};
        pratio::Real = 1.0,
        kwargs...,              # only optimizer-level kwargs reach here
    )
    D = size(Y_mat, 1)
    D == 1 && return fit(_noise_to_type(noise_sym), X_col, vec(Y_mat); kwargs...)

    # corr=true → ResidualPCA family; noise_sym selects MLHGP vs IMLHGP variant
    if corr
        if noise_sym === :mlhgp
            return _fit_residual_pca_mlhgp_mimo(X_col, Y_mat; pratio, kwargs...)
        else
            return _fit_residual_pca_mimo(X_col, Y_mat; pratio, kwargs...)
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
        noise::Symbol = :homoscedastic,   # accepted for API uniformity; concrete type wins
        corr::Bool = false,
        pratio::Real = 1.0,
        kwargs...,
    )
    X_col = ColVecs(_to_colmajor(X))
    Y_mat = _to_colmajor_y(Y)
    return _fit_mimo_dispatch(:homoscedastic, corr, X_col, Y_mat; pratio, kwargs...)
end

function fit(
        ::Type{MLHGP},
        X::_GPInput,
        Y::_GPInput;
        noise::Symbol = :mlhgp,           # accepted for API uniformity; concrete type wins
        corr::Bool = false,
        pratio::Real = 1.0,
        kwargs...,
    )
    X_col = ColVecs(_to_colmajor(X))
    Y_mat = _to_colmajor_y(Y)
    return _fit_mimo_dispatch(:mlhgp, corr, X_col, Y_mat; pratio, kwargs...)
end

function fit(
        ::Type{ImprovedMLHGP},
        X::_GPInput,
        Y::_GPInput;
        noise::Symbol = :imlhgp,          # accepted for API uniformity; concrete type wins
        corr::Bool = false,
        pratio::Real = 1.0,
        kwargs...,
    )
    X_col = ColVecs(_to_colmajor(X))
    Y_mat = _to_colmajor_y(Y)
    return _fit_mimo_dispatch(:imlhgp, corr, X_col, Y_mat; pratio, kwargs...)
end

function fit(
        ::Type{HeteroscedasticGP},
        X::_GPInput,
        Y::_GPInput;
        noise::Symbol = :heteroscedastic, # accepted for API uniformity; concrete type wins
        corr::Bool = false,
        pratio::Real = 1.0,
        kwargs...,
    )
    X_col = ColVecs(_to_colmajor(X))
    Y_mat = _to_colmajor_y(Y)
    return _fit_mimo_dispatch(:imlhgp, corr, X_col, Y_mat; pratio, kwargs...)
end


## Unified MIMO router ##

"""
    fit(::Type{GaussianProcess}, X, Y; noise=:heteroscedastic, corr=false,
        pratio=1.0, kwargs...)

Unified entry point for both MISO (vector `y`) and MIMO (matrix / ColVecs / RowVecs `Y`).

**MISO** (`y::AbstractVector{<:Real}`): `noise=` selects the model; `corr=` and
`pratio=` are ignored.

**MIMO** (`Y` multi-row):

| `noise`            | Noise model per output / PC          |
|--------------------|--------------------------------------|
| `:heteroscedastic` | Improved MLHGP (default)             |
| `:imlhgp`          | Improved MLHGP                       |
| `:mlhgp`           | Original MLHGP                       |
| `:homoscedastic`   | Homoscedastic GP                     |

| `corr` | `noise`        | Output coupling                          |
|--------|----------------|------------------------------------------|
| `false` | any           | `Independent*GP` (default)              |
| `true`  | `:imlhgp`     | `ResidualPCAImprovedMLHGP` (default)    |
| `true`  | `:mlhgp`      | `ResidualPCAMLHGP`                      |

`pratio` controls the PCA variance threshold for `corr=true`.

**Deprecated shim (still accepted):** `method=:mlhgp` → `noise=:mlhgp` (MISO only).
"""
function fit(
        ::Type{GaussianProcess},
        X::_GPInput,
        Y::_GPInput;
        noise::Symbol = :heteroscedastic,
        method::Symbol = noise,          # deprecated alias; noise= takes precedence
        corr::Bool = false,
        pca::Bool = false,               # deprecated: maps to corr=true
        pratio::Real = 1.0,
        kwargs...,
    )
    X_col = ColVecs(_to_colmajor(X))
    Y_mat = _to_colmajor_y(Y)
    eff_noise = (noise === :heteroscedastic && method !== :heteroscedastic) ? method : noise
    eff_corr = corr || pca
    # Scalar-output shortcut → MISO
    if size(Y_mat, 1) == 1
        return fit(GaussianProcess, X_col, vec(Y_mat); noise = eff_noise, kwargs...)
    end
    return _fit_mimo_dispatch(eff_noise, eff_corr, X_col, Y_mat; pratio, kwargs...)
end
