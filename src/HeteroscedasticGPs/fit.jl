## Unified fit entry points ##

## MISO dispatches ##

"""
    fit(::Type{HeteroscedasticGP}, X, y; kwargs...)

Train a heteroscedastic GP using the default algorithm (currently [`ImprovedMLHGP`](@ref)).
"""
fit(::Type{HeteroscedasticGP}, X::_GPInput, y::AbstractVector{<:Real}; pca::Bool = false, pratio::Real = 1.0, kwargs...) =
    fit(ImprovedMLHGP, X, y; kwargs...)

"""
    fit(::Type{GaussianProcess}, X, y; method=:heteroscedastic, kwargs...)

Unified entry point for all MISO GP algorithms.

| `method`           | Dispatches to                                  |
|--------------------|------------------------------------------------|
| `:heteroscedastic` | `fit(HeteroscedasticGP, ...)` (default: IMLHGP)|
| `:imlhgp`          | `fit(ImprovedMLHGP, ...)`                      |
| `:mlhgp`           | `fit(MLHGP, ...)`                              |
| `:homoscedastic`   | `fit(HomoscedasticGP, ...)`                    |
"""
function fit(
        ::Type{GaussianProcess},
        X::_GPInput,
        y::AbstractVector{<:Real};
        method::Symbol = :heteroscedastic,
        pca::Bool = false,
        pratio::Real = 1.0,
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
        throw(
            ArgumentError(
                "Unknown method :$method. Valid: :heteroscedastic, :imlhgp, :mlhgp, :homoscedastic."
            )
        )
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
        throw(
            ArgumentError(
                "Unknown method :$method. Valid: :heteroscedastic, :imlhgp, :mlhgp, :homoscedastic."
            )
        )
    end
end


## Concrete-type MIMO dispatches ##
#
# Each function converts both X (to ColVecs) and Y (to D×N matrix) ONCE at entry,
# then calls the helpers directly — never chains through another MIMO dispatch — so
# raw-matrix ambiguity warnings fire at most once per argument regardless of which
# entry point the user called.
#
# Julia's dispatch prefers y::AbstractVector{<:Real} (more specific than _GPInput)
# for the existing MISO dispatches, so these MIMO overloads only fire for matrix /
# ColVecs / RowVecs / Vector{Vector} targets.

function fit(
        ::Type{HomoscedasticGP},
        X::_GPInput,
        Y::_GPInput;
        pca::Bool = false,
        pratio::Real = 1.0,
        kwargs...,
    )
    X_col = ColVecs(_to_colmajor(X))
    Y_mat = _to_colmajor_y(Y)
    size(Y_mat, 1) == 1 && return fit(HomoscedasticGP, X_col, vec(Y_mat); kwargs...)
    return pca ? _fit_pca_mimo(:homoscedastic, X_col, Y_mat; pratio, kwargs...) :
                 _fit_indep_mimo(:homoscedastic, X_col, Y_mat; kwargs...)
end

function fit(
        ::Type{MLHGP},
        X::_GPInput,
        Y::_GPInput;
        pca::Bool = false,
        pratio::Real = 1.0,
        kwargs...,
    )
    X_col = ColVecs(_to_colmajor(X))
    Y_mat = _to_colmajor_y(Y)
    size(Y_mat, 1) == 1 && return fit(MLHGP, X_col, vec(Y_mat); kwargs...)
    return pca ? _fit_pca_mimo(:mlhgp, X_col, Y_mat; pratio, kwargs...) :
                 _fit_indep_mimo(:mlhgp, X_col, Y_mat; kwargs...)
end

function fit(
        ::Type{ImprovedMLHGP},
        X::_GPInput,
        Y::_GPInput;
        pca::Bool = false,
        pratio::Real = 1.0,
        kwargs...,
    )
    X_col = ColVecs(_to_colmajor(X))
    Y_mat = _to_colmajor_y(Y)
    size(Y_mat, 1) == 1 && return fit(ImprovedMLHGP, X_col, vec(Y_mat); kwargs...)
    return pca ? _fit_pca_mimo(:imlhgp, X_col, Y_mat; pratio, kwargs...) :
                 _fit_indep_mimo(:imlhgp, X_col, Y_mat; kwargs...)
end

function fit(
        ::Type{HeteroscedasticGP},
        X::_GPInput,
        Y::_GPInput;
        pca::Bool = false,
        pratio::Real = 1.0,
        kwargs...,
    )
    X_col = ColVecs(_to_colmajor(X))
    Y_mat = _to_colmajor_y(Y)
    size(Y_mat, 1) == 1 && return fit(HeteroscedasticGP, X_col, vec(Y_mat); kwargs...)
    return pca ? _fit_pca_mimo(:imlhgp, X_col, Y_mat; pratio, kwargs...) :
                 _fit_indep_mimo(:imlhgp, X_col, Y_mat; kwargs...)
end


## Unified MIMO router ##

"""
    fit(::Type{GaussianProcess}, X, Y; method=:heteroscedastic, pca=false, pratio=1.0, kwargs...)

Unified entry point for both MISO (vector `y`) and MIMO (matrix/ColVecs/RowVecs `Y`).

**MISO** (`y::AbstractVector{<:Real}`): see the vector-y overload above.

**MIMO** (`Y` is a matrix or ColVecs/RowVecs/Vector{Vector}):
- `pca=false` → `Indep*GP` (D independent MISO GPs per output)
- `pca=true`  → `PCA*GP`   (R PC scores, `pratio` controls variance threshold)
- If `size(Y, 1) == 1`, the single-row matrix is reduced to a MISO GP (same as vector).

Both X and Y accept `ColVecs`, `RowVecs`, `Vector{Vector}`, raw `AbstractMatrix`
(with an ambiguity warning), or a plain `AbstractVector` (treated as P=1 / D=1).
"""
function fit(
        ::Type{GaussianProcess},
        X::_GPInput,
        Y::_GPInput;
        method::Symbol = :heteroscedastic,
        pca::Bool = false,
        pratio::Real = 1.0,
        kwargs...,
    )
    X_col = ColVecs(_to_colmajor(X))
    Y_mat = _to_colmajor_y(Y)
    size(Y_mat, 1) == 1 && return fit(GaussianProcess, X_col, vec(Y_mat); method, kwargs...)
    return pca ? _fit_pca_mimo(method, X_col, Y_mat; pratio, kwargs...) :
                 _fit_indep_mimo(method, X_col, Y_mat; kwargs...)
end
