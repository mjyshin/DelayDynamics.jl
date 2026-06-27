## Unified fit entry point ##

"""
    fit(::Type{HeteroscedasticGP}, X, y; kwargs...)

Train a heteroscedastic GP using the default algorithm (currently [`ImprovedMLHGP`](@ref)).
This is the single definition that controls which algorithm `:heteroscedastic` maps to;
changing it here automatically propagates to `fit(GaussianProcess, ...; method=:heteroscedastic)`.
"""
fit(
    ::Type{HeteroscedasticGP},
    X::Union{AbstractMatrix{<:Real}, AbstractVector{<:AbstractVector}},
    y::AbstractVector{<:Real}; kwargs...
) =
    fit(ImprovedMLHGP, X, y; kwargs...)

"""
    fit(::Type{GaussianProcess}, X, y; method=:heteroscedastic, kwargs...)
    fit(::Type{GaussianProcess}, X, Y::AbstractMatrix; method=:heteroscedastic, pca=false, pratio=1.0, kwargs...)

Unified entry point for all GP algorithms.

**MISO** (vector `y`):

| `method`           | Dispatches to                                  |
|--------------------|------------------------------------------------|
| `:heteroscedastic` | `fit(HeteroscedasticGP, ...)` (default: IMLHGP)|
| `:imlhgp`          | `fit(ImprovedMLHGP, ...)`                      |
| `:mlhgp`           | `fit(MLHGP, ...)`                              |
| `:homoscedastic`   | `fit(HomoscedasticGP, ...)`                    |

**MIMO** (matrix `Y`, D×N):
- `pca=false` → `Indep*GP` (D independent MISO GPs)
- `pca=true`  → `PCA*GP`   (R PCs, `pratio` controls variance threshold)
- If `size(Y, 1) == 1`, reduces to the MISO case.
"""
function fit(
        ::Type{GaussianProcess},
        X::Union{AbstractMatrix{<:Real}, AbstractVector{<:AbstractVector}},
        y::AbstractVector{<:Real};
        method::Symbol = :heteroscedastic,
        kwargs...,
    )
    if method === :heteroscedastic
        return fit(HeteroscedasticGP, X, y; kwargs...)
    elseif method === :imlhgp
        return fit(ImprovedMLHGP, X, y; kwargs...)
    elseif method === :mlhgp
        return fit(MLHGP, X, y; kwargs...)
    elseif method === :homoscedastic
        return fit(HomoscedasticGP, X, y; kwargs...)
    else
        throw(
            ArgumentError(
                "Unknown method :$method. Valid: :heteroscedastic, :imlhgp, :mlhgp, :homoscedastic."
            )
        )
    end
end

## MIMO fit helpers (defined before the public dispatcher to avoid forward refs) ##

function _fit_indep_mimo(
        method::Symbol,
        X,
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
        throw(
            ArgumentError(
                "Unknown method :$method. Valid: :heteroscedastic, :imlhgp, :mlhgp, :homoscedastic."
            )
        )
    end
end

function _fit_pca_mimo(
        method::Symbol,
        X,
        Y::AbstractMatrix{<:Real};
        pratio::Real = 1.0,
        kwargs...,
    )
    D = size(Y, 1)

    # Standardize Y row-wise; extract T from the result.
    std_t = StatsBase.fit(ZScoreTransform, Y; dims = 2)
    Ỹ     = StatsBase.transform(std_t, Y)              # D×N, eltype = float(eltype(Y))
    T     = eltype(Ỹ)

    # PCA on standardized outputs (mean is already 0 after z-score).
    pca    = MultivariateStats.fit(MultivariateStats.PCA, Ỹ; mean = 0, maxoutdim = D)
    λ      = MultivariateStats.principalvars(pca)       # D eigenvalues
    W_full = MultivariateStats.projection(pca)          # D×D

    cum = cumsum(λ) ./ sum(λ)
    R   = something(findfirst(≥(T(pratio)), T.(cum)), D)

    W       = W_full[:, 1:R]                            # D×R retained loadings
    λ_pc    = λ[1:R]                                    # R retained eigenvalues
    λ_trunc = λ[R + 1:end]                              # D-R truncated eigenvalues
    W_trunc = W_full[:, R + 1:end]                      # D×(D-R)
    λ_res   = isempty(λ_trunc) ? zeros(T, D) :
              W_trunc .^ 2 * λ_trunc                    # D per-output residual (std space)

    C = W' * Ỹ                                          # R×N  PC scores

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
        throw(
            ArgumentError(
                "Unknown method :$method. Valid: :heteroscedastic, :imlhgp, :mlhgp, :homoscedastic."
            )
        )
    end
end

function fit(
        ::Type{GaussianProcess},
        X::Union{AbstractMatrix{<:Real}, AbstractVector{<:AbstractVector}},
        Y::AbstractMatrix{<:Real};
        method::Symbol = :heteroscedastic,
        pca::Bool = false,
        pratio::Real = 1.0,
        kwargs...,
    )
    size(Y, 1) == 1 && return fit(GaussianProcess, X, vec(Y); method, kwargs...)
    return pca ? _fit_pca_mimo(method, X, Y; pratio, kwargs...) :
                 _fit_indep_mimo(method, X, Y; kwargs...)
end
