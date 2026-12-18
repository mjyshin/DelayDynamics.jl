## Shared PCA truncation ##

# Row-centered PCA of `R` (D×N) at explained-variance ratio `pratio`: kept and dropped
# loadings/variances. Before the `pratio` split, only the leading directions that explain
# 99 % of the variance are kept; the rest is dropped on purpose. `R` holds LOO residuals
# scaled by their total LOO variance, so signal-fit error adds about the hat value to every
# eigenvalue, and the smallest directions are mostly that error. The joint law already
# carries it through σ²_f, so modelling those directions counts it twice: keeping them made
# the held-out joint log score worse by 0.04–0.12 nats per point where the cut is active.
function _truncated_pca(R::AbstractMatrix{T}, pratio::Real) where {T}
    E = eigen(Symmetric(Statistics.covm(R .- mean(R; dims = 2), 0, 2)))
    ord = sortperm(E.values; rev = true)
    k = something(findfirst(≥(sum(E.values) * T(0.99)), cumsum(E.values[ord])), length(ord))
    λ, W_full = E.values[ord[1:k]], E.vectors[:, ord[1:k]]
    K = something(findfirst(≥(T(pratio)), T.(cumsum(λ) ./ sum(λ))), length(λ))
    return W_full[:, 1:K], λ[1:K], W_full[:, (K + 1):end], λ[(K + 1):end]
end

## Public fit ##

"""
    fit(multi::AbstractMultiOutput, X, Y) -> IndependentMOGP | ResidualCopulaGP | ResidualPCAGP

Fit one GP per output with the noise spec of `multi`, and couple their noise as `multi`
says: [`Independent`](@ref) gives an [`IndependentMOGP`](@ref), [`ResidualCopula`](@ref)
a [`ResidualCopulaGP`](@ref) and [`ResidualPCA`](@ref) a [`ResidualPCAGP`](@ref). `X` and
`Y` are vectors of points, as in AbstractGPs (`ColVecs`, `RowVecs`, or a vector of
vectors): `Y[i]` holds the `D` outputs at `X[i]`; a vector of reals is one output
(`D = 1`). A coupled spec needs `D ≥ 2`.
"""
function fit(multi::AbstractMultiOutput, X::AbstractVector, Y::AbstractVector)
    _fit_coupled(multi, _noise(multi), ColVecs(_to_colmajor(X)), _check_y(multi, Y))
end

_check_y(::Independent, Y) = _to_colmajor(Y)
_check_y(::AbstractMultiOutput, Y) = _check_coupled_y(Y)

function _check_coupled_y(Y)
    Y_mat = _to_colmajor(Y)
    size(Y_mat, 1) ≥ 2 || throw(ArgumentError(
        "a coupled multi-output GP needs at least 2 outputs, got $(size(Y_mat, 1))"))
    return Y_mat
end

## MO fitting — Independent ##

function _fit_independent(noise::AbstractNoiseModel, X::AbstractVector, Y::AbstractMatrix{<:Real})
    IndependentMOGP([_fit(noise, X, Y[d, :]) for d in axes(Y, 1)])
end

## MO fitting — ResidualCopula ##

# Exact LOO standardized residuals and hat diagonal of a single-output GP (R&W §5.4.2)
function _loo_z_and_hat(m)
    ρ = latent(m)
    c = _inv_diag(ρ)
    return ρ.data.α ./ sqrt.(c), 1 .- _train_noise_var(m) .* c
end

# Correlation of the normal scores Φ⁻¹(U), U ~ C: exact for the Gaussian copula, Monte Carlo otherwise
_normal_scores_cor(C::GaussianCopula) = Matrix(only(params(C)))    # (Σ,) in every version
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
        c::ResidualCopula, n::AbstractNoiseModel, X_col::ColVecs, Y_mat::AbstractMatrix{<:Real})
    base = _fit_independent(n, X_col, Y_mat)
    Z, keep, mean_a = _loo_scores(base)
    copula = fit(c.family, Copulas.pseudos(Z[:, keep]))
    return ResidualCopulaGP(base, copula, _normal_scores_cor(copula), mean_a)
end

## MO fitting — ResidualPCA ##

# Per-PC variance models σ_k²(x) for the PC scores `S` (K×N), one per noise family
_fit_pc_var(::Homoscedastic, X, S) = HomoscedasticGP{eltype(S), length(X[1])}[]
function _fit_pc_var(n::ImprovedMLHGP, X, S)
    l_floor = _noise_l_floor(n, X.X)
    [_fit(_homoscedastic(n), X, abs.(S[k, :]) .^ n.v; l_floor) for k in axes(S, 1)]
end
_fit_pc_var(n::MLHGP, X, S) = [_fit(n, X, S[k, :]) for k in axes(S, 1)]

# LOO posterior mean of a homoscedastic GP at its own training inputs (R&W eq. 5.12)
_loo_mean(gp::HomoscedasticGP) = gp.y .- gp.ρ.data.α ./ _inv_diag(gp.ρ)

# LOO prediction of a PC variance model's σ_k² at its training inputs
function _loo_pc_var(n::ImprovedMLHGP, m)
    s_v = eltype(m.y)(correction_factor(n.v))
    max.(moment_to_noise_var(_loo_mean(m), n.v, s_v), _noise_var_min(m, n.v, s_v))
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
        c::ResidualPCA, n::AbstractNoiseModel, X_col::ColVecs, Y_mat::AbstractMatrix{<:Real})
    base = _fit_independent(n, X_col, Y_mat)
    Z, keep, mean_a = _loo_scores(base)
    Zk = Z[:, keep]
    W, λ_pc, W_drop, λ_drop = _truncated_pca(Zk, c.pratio)
    S = W' * (Zk .- mean(Zk; dims = 2))                      # K×N_kept PC scores
    pcs = _fit_pc_var(n, ColVecs(X_col.X[:, keep]), S)
    varying = _pc_varying(n, pcs, S, λ_pc)
    return ResidualPCAGP(base, W, λ_pc, W_drop .* sqrt.(λ_drop'), pcs, varying, mean_a)
end

function _fit_coupled(::Independent, n::AbstractNoiseModel, X_col::ColVecs, Y_mat)
    _fit_independent(n, X_col, Y_mat)
end
