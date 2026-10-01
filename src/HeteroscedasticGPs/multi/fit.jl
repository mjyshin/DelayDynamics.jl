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

## MO fitting — ResidualCopula ##

# Exact LOO standardized residuals `z` and hat diagonal `H` of an SO GP at its training
# points (Rasmussen & Williams §5.4.2); `H` uses the same identity as `_hat_diag`.
function _loo_z_and_hat(m)
    ρ = _signal_post(m)
    c = _inv_diag(ρ)
    return ρ.data.α ./ sqrt.(c), 1 .- _train_noise_var(m) .* c
end

# Correlation of the normal scores Φ⁻¹(U), U ~ C: exact for the Gaussian copula, Monte Carlo otherwise
_normal_scores_cor(C::GaussianCopula) = Matrix(params(C).Σ)
function _normal_scores_cor(C::Copulas.Copula)
    cor(quantile.(Normal(), rand(Random.Xoshiro(0), C, 100_000)); dims = 2)
end

# LOO standardized residuals of `base` (D×N), the training points where every output's
# hat value is ≤ `default_loo_hat_max` (all points, with a warning, if too few), and the
# mean of 1 - H_ii over all points.
function _loo_scores(base::_IndependentMOGP{T}) where {T}
    zh = [_loo_z_and_hat(m) for m in base.models]
    Z = T.(stack(first.(zh); dims = 1))                     # posterior data can be promoted
    H = T.(stack(last.(zh); dims = 1))
    keep = vec(all(H .<= default_loo_hat_max; dims = 1))
    if count(keep) <= size(Z, 1)
        @warn "Only $(count(keep)) training points have every hat value ≤ " *
              "$default_loo_hat_max; fitting the noise dependence on all points. " *
              "See the `mean_a` field of `ResidualCopulaGP`."
        keep = trues(size(Z, 2))
    end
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

## MO fitting — ResidualPCA ##

# Per-PC variance models σ_k²(x) for the PC scores `S` (K×N), one per noise family
_fit_pc_var(::Homoscedastic, X, S; kwargs...) = SOHomoscedasticGP{eltype(S), length(X[1])}[]
function _fit_pc_var(n::ImprovedMLHGP, X, S; kwargs...)
    [fit(AbstractHomoscedasticGP, X, abs.(S[k, :]) .^ n.v; kwargs...) for k in axes(S, 1)]
end
function _fit_pc_var(n::MLHGP, X, S; kwargs...)
    [fit(AbstractMLHGP, X, S[k, :]; n.max_iter, n.tol, kwargs...) for k in axes(S, 1)]
end

# LOO posterior mean of an SO homoscedastic GP at its own training inputs (R&W eq. 5.12)
_loo_mean(gp::SOHomoscedasticGP) = gp.y .- gp.ρ.data.α ./ _inv_diag(gp.ρ)

# LOO prediction of a PC variance model's σ_k² at its training inputs
function _loo_pc_var(n::ImprovedMLHGP, m)
    moment_to_noise_var(_loo_mean(m), n.v, correction_factor(n.v))
end
_loo_pc_var(::MLHGP, m) = exp.(_loo_mean(m.noise))

# Whether each PC's x-varying variance beats its constant variance λ_k in LOO log score
_pc_varying(::Homoscedastic, pcs, S, λ_pc) = falses(length(λ_pc))
function _pc_varying(n::NoiseModel, pcs, S, λ_pc)
    map(axes(S, 1)) do k
        σ² = _loo_pc_var(n, pcs[k])
        sum(logpdf.(Normal.(0, sqrt.(σ²)), S[k, :])) >
        sum(logpdf.(Normal(0, sqrt(λ_pc[k])), S[k, :]))
    end
end

function _fit_residual_pca_mo(
        c::ResidualPCA, n::NoiseModel, X_col::ColVecs, Y_mat::AbstractMatrix{<:Real};
        kwargs...
)
    base = _fit_independent_mo(n, X_col, Y_mat; kwargs...)
    Z, keep, mean_a = _loo_scores(base)
    Zk = Z[:, keep]
    W, λ_pc, W_drop, λ_drop = _truncated_pca(Zk, c.pratio)
    S = W' * (Zk .- mean(Zk; dims = 2))                      # K×N_kept PC scores
    pcs = _fit_pc_var(n, ColVecs(X_col.X[:, keep]), S; kwargs...)
    varying = _pc_varying(n, pcs, S, λ_pc)
    return ResidualPCAGP(base, W, λ_pc, W_drop .* sqrt.(λ_drop'), pcs, varying, mean_a)
end

## MO dispatch — routes (coupling × noise) spec pairs to the family-specific fit ##
#
# The spec's bundled hyperparameters (pratios / v / max_iter / tol) are unpacked here and
# never leak into the inner SO fits.

function _fit_coupled(::Independent, n::NoiseModel, X_col::ColVecs, Y_mat; kwargs...)
    _fit_independent_mo(n, X_col, Y_mat; kwargs...)
end

function _fit_coupled(c::ResidualPCA, n::NoiseModel, X_col::ColVecs, Y_mat; kwargs...)
    _fit_residual_pca_mo(c, n, X_col, Y_mat; kwargs...)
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
