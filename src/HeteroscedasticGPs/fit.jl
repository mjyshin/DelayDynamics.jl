## Unified fit entry points ##
#
# Public API selectors (consumed here, never passed to inner fits):
#   noise::Symbol    — which noise model to use for each scalar component
#   multiple::Symbol — how to couple outputs (MIMO only)
#   pratio::Real     — PCA variance-threshold (only used by multiple=:pca)
#
# Deprecated shims (still accepted, emitting a compat mapping):
#   pca::Bool   → multiple = pca ? :pca : :independent
#   method::Symbol (MISO-only router) → noise = method  (already the same symbol set)
#
# The inner helpers (_fit_indep_mimo, _fit_pca_mimo, fit(CholeskyHetGP,...))
# and the MISO fits receive ONLY kwargs that flow to optimize_loss:
# (kernel, θ_init, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace, v, ...)
# They NEVER receive noise/multiple/pca/pratio/method.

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
    pca::Bool = false, pratio::Real = 1.0, kwargs...) =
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

function _fit_indep_mimo(
        method::Symbol,
        X::_GPInput,
        Y::AbstractMatrix{<:Real};
        kwargs...,
    )
    D = size(Y, 1)
    if method === :heteroscedastic || method === :imlhgp
        return IndepImprovedMLHGP(
            [fit(ImprovedMLHGP, X, Y[d, :]; kwargs...) for d in 1:D]
        )
    elseif method === :mlhgp
        return IndepMLHGP([fit(MLHGP, X, Y[d, :]; kwargs...) for d in 1:D])
    elseif method === :homoscedastic
        return IndepHomoscedasticGP(
            [fit(HomoscedasticGP, X, Y[d, :]; kwargs...) for d in 1:D]
        )
    else
        throw(ArgumentError(
            "Unknown noise method :$method. Valid: :heteroscedastic, :imlhgp, :mlhgp, :homoscedastic."))
    end
end

function _fit_pca_mimo(
        method::Symbol,
        X::_GPInput,
        Y::AbstractMatrix{<:Real};
        pratio::Real = 1.0,
        kwargs...,
    )
    D = size(Y, 1)

    std_t = StatsBase.fit(ZScoreTransform, Y; dims = 2)
    Ỹ     = StatsBase.transform(std_t, Y)
    T     = eltype(Ỹ)

    pca    = MultivariateStats.fit(MultivariateStats.PCA, Ỹ; mean = 0, maxoutdim = D)
    λ      = MultivariateStats.principalvars(pca)
    W_full = MultivariateStats.projection(pca)

    cum = cumsum(λ) ./ sum(λ)
    R   = something(findfirst(≥(T(pratio)), T.(cum)), length(λ))

    W       = W_full[:, 1:R]
    λ_pc    = λ[1:R]
    λ_trunc = λ[R + 1:end]
    W_trunc = W_full[:, R + 1:end]
    λ_res   = isempty(λ_trunc) ? zeros(T, D) : W_trunc .^ 2 * λ_trunc

    C = W' * Ỹ

    if method === :heteroscedastic || method === :imlhgp
        return PCAImprovedMLHGP(
            std_t, W, λ_pc, λ_res,
            [fit(ImprovedMLHGP, X, C[r, :]; kwargs...) for r in 1:R],
        )
    elseif method === :mlhgp
        return PCAMLHGP(
            std_t, W, λ_pc, λ_res,
            [fit(MLHGP, X, C[r, :]; kwargs...) for r in 1:R],
        )
    elseif method === :homoscedastic
        return PCAHomoscedasticGP(
            std_t, W, λ_pc, λ_res,
            [fit(HomoscedasticGP, X, C[r, :]; kwargs...) for r in 1:R],
        )
    else
        throw(ArgumentError(
            "Unknown noise method :$method. Valid: :heteroscedastic, :imlhgp, :mlhgp, :homoscedastic."))
    end
end


## Shared MIMO input normalisation + coupling dispatch ##
#
# All concrete-type MIMO entry points and the unified GaussianProcess router
# share this logic: normalise X/Y, reduce D=1 to MISO, then dispatch on `multiple`.

function _fit_mimo_dispatch(
        noise_sym::Symbol,      # after resolving pca/method/noise
        multiple::Symbol,
        X_col::ColVecs,
        Y_mat::AbstractMatrix{<:Real};
        pratio::Real = 1.0,
        kwargs...,              # only optimizer-level kwargs reach here
    )
    D = size(Y_mat, 1)
    D == 1 && return fit(_noise_to_type(noise_sym), X_col, vec(Y_mat); kwargs...)

    if multiple === :independent
        return _fit_indep_mimo(noise_sym, X_col, Y_mat; kwargs...)
    elseif multiple === :pca
        return _fit_pca_mimo(noise_sym, X_col, Y_mat; pratio, kwargs...)
    elseif multiple === :cholesky
        return fit(CholeskyHetGP, X_col, Y_mat; kwargs...)
    else
        throw(ArgumentError(
            "Unknown multiple :$multiple. Valid: :independent, :pca, :cholesky."))
    end
end


## Concrete-type MIMO dispatches ##
#
# Each function converts X/Y ONCE at entry, then delegates to _fit_mimo_dispatch.
# noise=/multiple=/pca=/pratio= are consumed HERE and never forwarded to inner
# MISO fits (which would bleed them to optimize_loss).
#
# The `noise=` kwarg is accepted on concrete-type dispatches for API uniformity
# (so users can write fit(ImprovedMLHGP, X, Y; noise=:imlhgp, multiple=:pca)
# without a MethodError), but the concrete type already specifies the noise model
# so `noise` is not read — the linter "unused argument" hints on it are expected.

function fit(
        ::Type{HomoscedasticGP},
        X::_GPInput,
        Y::_GPInput;
        noise::Symbol = :homoscedastic,   # accepted for API uniformity; concrete type wins
        multiple::Symbol = :independent,
        pca::Bool = false,
        pratio::Real = 1.0,
        kwargs...,
    )
    X_col = ColVecs(_to_colmajor(X))
    Y_mat = _to_colmajor_y(Y)
    return _fit_mimo_dispatch(:homoscedastic, pca ? :pca : multiple, X_col, Y_mat; pratio, kwargs...)
end

function fit(
        ::Type{MLHGP},
        X::_GPInput,
        Y::_GPInput;
        noise::Symbol = :mlhgp,           # accepted for API uniformity; concrete type wins
        multiple::Symbol = :independent,
        pca::Bool = false,
        pratio::Real = 1.0,
        kwargs...,
    )
    X_col = ColVecs(_to_colmajor(X))
    Y_mat = _to_colmajor_y(Y)
    return _fit_mimo_dispatch(:mlhgp, pca ? :pca : multiple, X_col, Y_mat; pratio, kwargs...)
end

function fit(
        ::Type{ImprovedMLHGP},
        X::_GPInput,
        Y::_GPInput;
        noise::Symbol = :imlhgp,          # accepted for API uniformity; concrete type wins
        multiple::Symbol = :independent,
        pca::Bool = false,
        pratio::Real = 1.0,
        kwargs...,
    )
    X_col = ColVecs(_to_colmajor(X))
    Y_mat = _to_colmajor_y(Y)
    return _fit_mimo_dispatch(:imlhgp, pca ? :pca : multiple, X_col, Y_mat; pratio, kwargs...)
end

function fit(
        ::Type{HeteroscedasticGP},
        X::_GPInput,
        Y::_GPInput;
        noise::Symbol = :heteroscedastic, # accepted for API uniformity; concrete type wins
        multiple::Symbol = :independent,
        pca::Bool = false,
        pratio::Real = 1.0,
        kwargs...,
    )
    X_col = ColVecs(_to_colmajor(X))
    Y_mat = _to_colmajor_y(Y)
    return _fit_mimo_dispatch(:imlhgp, pca ? :pca : multiple, X_col, Y_mat; pratio, kwargs...)
end


## Unified MIMO router ##

"""
    fit(::Type{GaussianProcess}, X, Y; noise=:heteroscedastic, multiple=:independent,
        pratio=1.0, kwargs...)

Unified entry point for both MISO (vector `y`) and MIMO (matrix / ColVecs / RowVecs `Y`).

**MISO** (`y::AbstractVector{<:Real}`): `noise=` selects the model;
`multiple=` and `pratio=` are ignored.

**MIMO** (`Y` multi-row):

| `noise`            | Noise model per output / PC          |
|--------------------|--------------------------------------|
| `:heteroscedastic` | Improved MLHGP (default)             |
| `:imlhgp`          | Improved MLHGP                       |
| `:mlhgp`           | Original MLHGP                       |
| `:homoscedastic`   | Homoscedastic GP                     |

| `multiple`         | Output coupling                      |
|--------------------|--------------------------------------|
| `:independent`     | D independent MISO GPs (default)     |
| `:pca`             | PCA projection, R scores             |
| `:cholesky`        | CholeskyHetGP (correlated het noise) |

`pratio` controls the PCA variance threshold (only for `multiple=:pca`).

**Deprecated shims (still accepted):**
- `pca=true` → `multiple=:pca`
- `method=:mlhgp` → `noise=:mlhgp`  (MISO only)
"""
function fit(
        ::Type{GaussianProcess},
        X::_GPInput,
        Y::_GPInput;
        noise::Symbol = :heteroscedastic,
        method::Symbol = noise,          # deprecated alias
        multiple::Symbol = :independent,
        pca::Bool = false,
        pratio::Real = 1.0,
        kwargs...,
    )
    X_col = ColVecs(_to_colmajor(X))
    Y_mat = _to_colmajor_y(Y)
    # Scalar-output shortcut → MISO
    if size(Y_mat, 1) == 1
        eff_noise = (noise === :heteroscedastic && method !== :heteroscedastic) ? method : noise
        return fit(GaussianProcess, X_col, vec(Y_mat); noise = eff_noise, kwargs...)
    end
    # Resolve deprecated pca= flag
    eff_multiple = pca ? :pca : multiple
    # Resolve deprecated method= alias (for MIMO, method= is less natural but still accepted)
    eff_noise = (noise === :heteroscedastic && method !== :heteroscedastic) ? method : noise
    return _fit_mimo_dispatch(eff_noise, eff_multiple, X_col, Y_mat; pratio, kwargs...)
end
