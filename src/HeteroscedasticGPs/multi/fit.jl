## Shared PCA truncation ##

# Row-centered PCA of `R` (D×N) at explained-variance ratio `pratio`: kept and dropped loadings/variances
function _truncated_pca(R::AbstractMatrix{T}, pratio::Real) where {T}
    D = size(R, 1)
    pca = MultivariateStats.fit(MultivariateStats.PCA, R .- mean(R; dims = 2);
        mean = 0, maxoutdim = D)
    λ = MultivariateStats.principalvars(pca)
    W_full = MultivariateStats.projection(pca)
    K = something(findfirst(≥(T(pratio)), T.(cumsum(λ) ./ sum(λ))), length(λ))
    return W_full[:, 1:K], λ[1:K], W_full[:, (K + 1):end], λ[(K + 1):end]
end

## Public fit targets ##

"""
    fit(IndependentMOGP, X, Y; noise = ImprovedMLHGP(), kwargs...) -> IndependentMOGP

Fit one single-output GP per row of `Y` (`ColVecs`, `RowVecs` or a column-major matrix),
each with noise model `noise` and the keywords of `fit(HomoscedasticGP, …)`. A one-row `Y`
gives a one-model `IndependentMOGP`.
"""
function fit(::Type{IndependentMOGP}, X::_GPInput, Y::_GPInput;
        noise::AbstractNoiseModel = ImprovedMLHGP(), kwargs...)
    _fit_independent(noise, ColVecs(_to_colmajor(X)), _to_colmajor_y(Y); kwargs...)
end

"""
    fit(ResidualCopulaGP, X, Y; multi = ResidualCopula(), noise = ImprovedMLHGP(), kwargs...)

Fit an [`IndependentMOGP`](@ref) as for `fit(IndependentMOGP, …)` and couple its noise with
the copula family of `multi`. `Y` needs at least two rows.
"""
function fit(::Type{ResidualCopulaGP}, X::_GPInput, Y::_GPInput;
        multi::ResidualCopula = ResidualCopula(), noise::AbstractNoiseModel = ImprovedMLHGP(),
        kwargs...)
    _fit_coupled(multi, noise, ColVecs(_to_colmajor(X)), _check_coupled_y(Y); kwargs...)
end

"""
    fit(ResidualPCAGP, X, Y; multi = ResidualPCA(), noise = ImprovedMLHGP(), kwargs...)

Fit an [`IndependentMOGP`](@ref) as for `fit(IndependentMOGP, …)` and couple its noise
through the residual principal components selected by `multi`. `Y` needs at least two rows.
"""
function fit(::Type{ResidualPCAGP}, X::_GPInput, Y::_GPInput;
        multi::ResidualPCA = ResidualPCA(), noise::AbstractNoiseModel = ImprovedMLHGP(), kwargs...)
    _fit_coupled(multi, noise, ColVecs(_to_colmajor(X)), _check_coupled_y(Y); kwargs...)
end

function _check_coupled_y(Y)
    Y_mat = _to_colmajor_y(Y)
    size(Y_mat, 1) ≥ 2 || throw(ArgumentError(
        "a coupled multi-output GP needs at least 2 outputs, got $(size(Y_mat, 1))"))
    return Y_mat
end

## MO fitting — Independent ##

function _fit_independent(noise::AbstractNoiseModel, X::_GPInput, Y::AbstractMatrix{<:Real}; kwargs...)
    IndependentMOGP([_fit(noise, X, Y[d, :]; kwargs...) for d in axes(Y, 1)])
end

## MO fitting — ResidualCopula ##

# Exact LOO standardized residuals and hat diagonal of a single-output GP (R&W §5.4.2)
function _loo_z_and_hat(m)
    ρ = latent(m)
    c = _inv_diag(ρ)
    return ρ.data.α ./ sqrt.(c), 1 .- _train_noise_var(m) .* c
end

# Correlation of the normal scores Φ⁻¹(U), U ~ C: exact for the Gaussian copula, Monte Carlo otherwise
_normal_scores_cor(C::GaussianCopula) = Matrix(params(C).Σ)
function _normal_scores_cor(C::Copulas.Copula)
    cor(quantile.(Normal(), rand(Random.Xoshiro(0), C, 100_000)); dims = 2)
end

# LOO standardized residuals of `base` (D×N), the points with every hat value ≤
# `default_loo_hat_max` (all, with a warning, if ≤ D remain), and the mean of 1 - H_ii
function _loo_scores(base::IndependentMOGP{T}) where {T}
    zh = [_loo_z_and_hat(m) for m in base.models]
    Z = stack(first.(zh); dims = 1)
    H = stack(last.(zh); dims = 1)
    keep = vec(all(H .<= default_loo_hat_max; dims = 1))
    if count(keep) <= size(Z, 1)
        @warn "Only $(count(keep)) training points have every hat value ≤ " *
              "$default_loo_hat_max; fitting the noise dependence on all points. " *
              "See the `mean_a` field of `ResidualCopulaGP`."
        keep = trues(size(Z, 2))
    end
    return Z, keep, mean(1 .- H)
end

function _fit_coupled(
        c::ResidualCopula, n::AbstractNoiseModel, X_col::ColVecs, Y_mat::AbstractMatrix{<:Real};
        kwargs...
)
    base = _fit_independent(n, X_col, Y_mat; kwargs...)
    Z, keep, mean_a = _loo_scores(base)
    copula = fit(c.family, Copulas.pseudos(Z[:, keep]))
    return ResidualCopulaGP(base, copula, _normal_scores_cor(copula), mean_a)
end

## MO fitting — ResidualPCA ##

# Per-PC variance models σ_k²(x) for the PC scores `S` (K×N), one per noise family
_fit_pc_var(::Homoscedastic, X, S; kwargs...) = HomoscedasticGP{eltype(S), length(X[1])}[]
function _fit_pc_var(n::ImprovedMLHGP, X, S; kwargs...)
    # BRANCH-LOCAL: the noise-GP lengthscale floor also on the PC variance GPs
    _NOISE_L[] in (:floor,) && (_FLOOR_L[] = eltype(S)(_FLOOR_C[]) .* _median_spacing(X.X))
    _NOISE_L[] === :knn && (_FLOOR_L[] = eltype(S).(_knn_floor(X.X)))
    try
        [_fit(Homoscedastic(), X, abs.(S[k, :]) .^ n.v; kwargs...) for k in axes(S, 1)]
    finally
        _FLOOR_L[] = nothing
    end
end
function _fit_pc_var(n::MLHGP, X, S; kwargs...)
    [_fit(n, X, S[k, :]; kwargs...) for k in axes(S, 1)]
end

# LOO posterior mean of a homoscedastic GP at its own training inputs (R&W eq. 5.12)
_loo_mean(gp::HomoscedasticGP) = gp.y .- gp.ρ.data.α ./ _inv_diag(gp.ρ)

# LOO prediction of a PC variance model's σ_k² at its training inputs
function _loo_pc_var(n::ImprovedMLHGP, m)
    s_v = eltype(m.y)(correction_factor(n.v))
    max.(moment_to_noise_var(_loo_mean(m), n.v, s_v), _noise_min_var(m, n.v, s_v))
end
_loo_pc_var(::MLHGP, m) = exp.(_loo_mean(m.noise))

# Whether each PC's x-varying variance beats its constant variance λ_k in LOO log score
_pc_varying(::Homoscedastic, pcs, S, λ_pc) = falses(length(λ_pc))
function _pc_varying(n::AbstractNoiseModel, pcs, S, λ_pc)
    map(axes(S, 1)) do k
        σ² = _loo_pc_var(n, pcs[k])
        sum(logpdf.(Normal.(0, sqrt.(σ²)), S[k, :])) >
        sum(logpdf.(Normal(0, sqrt(λ_pc[k])), S[k, :]))
    end
end

function _fit_coupled(
        c::ResidualPCA, n::AbstractNoiseModel, X_col::ColVecs, Y_mat::AbstractMatrix{<:Real};
        kwargs...
)
    base = _fit_independent(n, X_col, Y_mat; kwargs...)
    Z, keep, mean_a = _loo_scores(base)
    Zk = Z[:, keep]
    W, λ_pc, W_drop, λ_drop = _truncated_pca(Zk, c.pratio)
    S = W' * (Zk .- mean(Zk; dims = 2))                      # K×N_kept PC scores
    pcs = _fit_pc_var(n, ColVecs(X_col.X[:, keep]), S; kwargs...)
    varying = _pc_varying(n, pcs, S, λ_pc)
    return ResidualPCAGP(base, W, λ_pc, W_drop .* sqrt.(λ_drop'), pcs, varying, mean_a)
end

function _fit_coupled(
        ::Independent, n::AbstractNoiseModel, X_col::ColVecs, Y_mat; kwargs...)
    _fit_independent(n, X_col, Y_mat; kwargs...)
end
