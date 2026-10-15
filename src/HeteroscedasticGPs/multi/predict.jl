## Independent ##
#
# All delegate to the inner SO models. Each model returns a Vector{T} (length N)
# for mean/var/rand. stack(...; dims=1) assembles these into a D×N matrix.
#
# Shared helpers avoid repeating the stack logic across the three Independent types.

function _indep_mean(fgp::FiniteMOGP)
    stack(mean(m(ColVecs(fgp.X))) for m in fgp.gp.models; dims = 1)
end
function _indep_var(fgp::FiniteMOGP)
    # AbstractGPs computes posterior var as diag(K) - diag(A'A). This can dip
    # slightly below zero from floating-point roundoff (worse in Float32).
    # That would otherwise blow up sqrt() downstream in std()/marginals().
    stack(begin
              v = var(m(ColVecs(fgp.X)))
              max.(zero(eltype(v)), v)
          end for m in fgp.gp.models; dims = 1)
end
# One prediction per model for both moments (mean and var share the cross-kernel rows)
function _indep_mean_and_var(fgp::FiniteMOGP)
    mvs = [mean_and_var(m(ColVecs(fgp.X))) for m in fgp.gp.models]
    σ² = stack(last.(mvs); dims = 1)
    return stack(first.(mvs); dims = 1), max.(zero(eltype(σ²)), σ²)
end
function _indep_rand(rng::Random.AbstractRNG, fgp::FiniteMOGP)
    T = eltype(fgp.X)
    max_jitter = T(default_sample_δmax)
    stack(
        begin
            samp, δ_used = _fit_with_jitter(zero(T), max_jitter) do δ_curr
                rand(rng, m(ColVecs(fgp.X), δ_curr))
            end
            δ_used > 0 &&
                @debug "GP sample required jitter to avoid PosDefException" δ_used
            samp
        end
        for m in fgp.gp.models; dims = 1
    )
end

function Statistics.mean(fgp::FiniteMOGP{
        T, P, D, <:IndependentHomoscedasticGP}) where {T, P, D}
    _indep_mean(fgp)
end
function Statistics.mean(fgp::FiniteMOGP{T, P, D, <:IndependentMLHGP}) where {T, P, D}
    _indep_mean(fgp)
end
function Statistics.mean(fgp::FiniteMOGP{
        T, P, D, <:IndependentImprovedMLHGP}) where {T, P, D}
    _indep_mean(fgp)
end

function Statistics.var(fgp::FiniteMOGP{
        T, P, D, <:IndependentHomoscedasticGP}) where {T, P, D}
    _indep_var(fgp)
end
function Statistics.var(fgp::FiniteMOGP{T, P, D, <:IndependentMLHGP}) where {T, P, D}
    _indep_var(fgp)
end
function Statistics.var(fgp::FiniteMOGP{
        T, P, D, <:IndependentImprovedMLHGP}) where {T, P, D}
    _indep_var(fgp)
end

# cov for Independent types: diagonal D×D×N tensor (outputs are uncorrelated).
_indep_cov(fgp::FiniteMOGP) = _diag_cov(Statistics.var(fgp))
function _diag_cov(σ²::AbstractMatrix{T}) where {T}
    D, N = size(σ²)
    Σ = zeros(T, D, D, N)
    @inbounds for n in 1:N, d in 1:D

        Σ[d, d, n] = σ²[d, n]
    end
    return Σ
end
function Statistics.cov(fgp::FiniteMOGP{
        T, P, D, <:IndependentHomoscedasticGP}) where {T, P, D}
    _indep_cov(fgp)
end
function Statistics.cov(fgp::FiniteMOGP{T, P, D, <:IndependentMLHGP}) where {T, P, D}
    _indep_cov(fgp)
end
function Statistics.cov(fgp::FiniteMOGP{
        T, P, D, <:IndependentImprovedMLHGP}) where {T, P, D}
    _indep_cov(fgp)
end

function Random.rand(rng::Random.AbstractRNG,
        fgp::FiniteMOGP{T, P, D, <:IndependentHomoscedasticGP}) where {T, P, D}
    _indep_rand(rng, fgp)
end
function Random.rand(rng::Random.AbstractRNG, fgp::FiniteMOGP{
        T, P, D, <:IndependentMLHGP}) where {T, P, D}
    _indep_rand(rng, fgp)
end
function Random.rand(rng::Random.AbstractRNG,
        fgp::FiniteMOGP{T, P, D, <:IndependentImprovedMLHGP}) where {T, P, D}
    _indep_rand(rng, fgp)
end

# std, mean_and_var, mean_and_std use the same expression for all FiniteMOGP types.
# They delegate to mean/var (or mean_and_var), which dispatch correctly per concrete type.
# mean_and_std routes through mean_and_var (rather than calling mean/std separately) so
# that any per-type mean_and_var override benefits mean_and_std too.
#
# mean_and_var/mean_and_std are NOT given a single bare `fgp::FiniteMOGP` fallback here
# (unlike std) — FiniteMOGP's own T/P/D parameters aren't structurally tied to the
# wrapped GP's own T/P/D, so a bare fallback genuinely conflicts (MethodError: ambiguous)
# with the per-type mean_and_var overrides below, even though one is clearly meant to be
# more specific. Each concrete type gets its own explicit method instead, matching the
# style already used for mean/var/cov throughout this file.
Statistics.std(fgp::FiniteMOGP) = sqrt.(Statistics.var(fgp))

"""
    mean_and_std(fgp::FiniteMOGP) -> (μ, σ)

Mean and standard deviation of a multi-output GP evaluated at query points (`gp(X)`),
each `D×N`. Computed via [`mean_and_var`](@ref), so it benefits from any per-type
`mean_and_var` override that avoids a redundant second prediction pass.
"""
function StatsBase.mean_and_std(fgp::FiniteMOGP)
    μ, σ² = mean_and_var(fgp)
    return μ, sqrt.(σ²)
end

function StatsBase.mean_and_var(fgp::FiniteMOGP{
        T, P, D, <:IndependentHomoscedasticGP}) where {T, P, D}
    _indep_mean_and_var(fgp)
end
function StatsBase.mean_and_var(fgp::FiniteMOGP{
        T, P, D, <:IndependentMLHGP}) where {T, P, D}
    _indep_mean_and_var(fgp)
end
function StatsBase.mean_and_var(fgp::FiniteMOGP{
        T, P, D, <:IndependentImprovedMLHGP}) where {T, P, D}
    _indep_mean_and_var(fgp)
end

function StatsBase.mean_and_cov(fgp::FiniteMOGP{
        T, P, D, <:_IndependentMOGP}) where {T, P, D}
    μ, σ² = _indep_mean_and_var(fgp)
    return μ, _diag_cov(σ²)
end

# At a single point every MO type's `rand` is Gaussian with its own `mean_and_cov`.
function _point_dists(gp::MOGaussianProcess, X::AbstractMatrix)
    μ, Σ = mean_and_cov(gp(X))
    T = eltype(μ)
    return [first(_fit_with_jitter(zero(T), T(default_sample_δmax)) do δ_curr
                MvNormal(μ[:, n], Symmetric(Σ[:, :, n] + δ_curr * I))
            end) for n in axes(μ, 2)]
end

_point_marginals(d::MvNormal) = Normal.(mean(d), sqrt.(var(d)))

# MO single-point marginals: mirror of `(gp::SOGaussianProcess)(x) → Normal`.
# Assumes the FiniteMOGP was created with a single query point (N=1).
function AbstractGPs.marginals(fgp::FiniteMOGP{T, P, D}) where {T, P, D}
    let (μ, σ) = mean_and_std(fgp)
        [Normal(μ[d, 1], σ[d, 1]) for d in 1:D]
    end
end

## ResidualCopula / ResidualPCA ##
#
# Both add coupled noise ϵ(x) ⊙ ξ to the independent signal posteriors of `base`:
# ξ = Φ⁻¹(U), U ~ copula, or ξ = W s(x) + δ. Copula marginals equal `base`'s.

const _FiniteScaledGP{T, P, D} = FiniteMOGP{T, P, D,
    <:Union{ResidualCopulaGP, ResidualPCAGP}}
const _FiniteCopulaGP{T, P, D} = FiniteMOGP{T, P, D, <:ResidualCopulaGP}
const _FiniteResidualPCAGP{T, P, D} = FiniteMOGP{T, P, D, <:ResidualPCAGP}

_base_fgp(fgp::_FiniteScaledGP) = FiniteMOGP(fgp.gp.base, fgp.X)

Statistics.mean(fgp::_FiniteCopulaGP) = mean(_base_fgp(fgp))
Statistics.var(fgp::_FiniteCopulaGP) = var(_base_fgp(fgp))
StatsBase.mean_and_var(fgp::_FiniteCopulaGP) = mean_and_var(_base_fgp(fgp))

# Signal posterior mean, signal (epistemic) variance, and noise variance ϵ², each D×N
function _base_parts(fgp::_FiniteScaledGP{T}) where {T}
    X = ColVecs(fgp.X)
    ms = fgp.gp.base.models
    fs = [mean_and_var(_signal_post(m)(X, zero(T))) for m in ms]
    μ = stack(first.(fs); dims = 1)
    σ²_f = max.(zero(T), stack(last.(fs); dims = 1))
    ϵ² = stack(_noise_var(m, X) for m in ms; dims = 1)
    return μ, σ²_f, ϵ²
end

"""
    cov(fgp::FiniteMOGP{<:ResidualCopulaGP}) -> D×D×N

Per-query predictive covariance `diag(σ_f²) + diag(ϵ) R_ns diag(ϵ)`. Signal (epistemic)
variance is uncorrelated across outputs; noise is correlated through the copula.
"""
function Statistics.cov(fgp::_FiniteCopulaGP)
    return last(mean_and_cov(fgp))
end

function StatsBase.mean_and_cov(fgp::_FiniteCopulaGP)
    μ, σ²_f, ϵ² = _base_parts(fgp)
    ϵ = sqrt.(ϵ²)
    R = fgp.gp.R_ns
    Σ = stack(ϵ[:, n] .* R .* ϵ[:, n]' + Diagonal(σ²_f[:, n]) for n in axes(ϵ, 2))
    return μ, Σ
end

# Joint signal draws (D×N) and noise scale ϵ (D×N) of `base` at `fgp.X`
function _signal_draws_and_scale(rng::Random.AbstractRNG, fgp::_FiniteScaledGP{T}) where {T}
    X = ColVecs(fgp.X)
    ms = fgp.gp.base.models
    # Same jitter-escalation mechanism as `_indep_rand`, on the noiseless signal posterior.
    F = stack(
        first(_fit_with_jitter(T(1e-10), T(default_epistemic_δmax)) do δ_curr
            rand(rng, _signal_post(m)(X, δ_curr))
        end) for m in ms; dims = 1)
    return F, sqrt.(stack(_noise_var(m, X) for m in ms; dims = 1))
end

function Random.rand(rng::Random.AbstractRNG, fgp::_FiniteCopulaGP{T}) where {T}
    F, ϵ = _signal_draws_and_scale(rng, fgp)
    ξ = quantile.(Normal(), rand(rng, fgp.gp.copula, size(F, 2)))
    return F .+ ϵ .* T.(ξ)
end

# y = μ + σ_f ⊙ randn + ϵ ⊙ Φ⁻¹(U), U ~ copula: the N = 1 case of `rand` above.
struct _CopulaPointDist{T, C} <: Sampleable{Multivariate, Continuous}
    μ::Vector{T}
    σ_f::Vector{T}
    ϵ::Vector{T}
    copula::C
end

# Promote to a common element type: Matern kernels currently return Float64 for a Float32
# GP's signal parts, while its noise part stays Float32 (see test_float32.jl's
# @test_broken)
function _CopulaPointDist(μ::Vector, σ_f::Vector, ϵ::Vector, copula)
    T = promote_type(eltype(μ), eltype(σ_f), eltype(ϵ))
    return _CopulaPointDist{T, typeof(copula)}(T.(μ), T.(σ_f), T.(ϵ), copula)
end

Base.length(d::_CopulaPointDist) = length(d.μ)
Base.eltype(::Type{<:_CopulaPointDist{T}}) where {T} = T

function Distributions._rand!(
        rng::Random.AbstractRNG, d::_CopulaPointDist, x::AbstractVector{<:Real})
    ξ = quantile.(Normal(), rand(rng, d.copula))
    x .= d.μ .+ d.σ_f .* randn(rng, eltype(d.μ), length(d.μ)) .+ d.ϵ .* ξ
end

function _point_dists(gp::ResidualCopulaGP, X::AbstractMatrix)
    μ, σ²_f, ϵ² = _base_parts(gp(X))
    σ_f, ϵ = sqrt.(σ²_f), sqrt.(ϵ²)
    return [_CopulaPointDist(μ[:, n], σ_f[:, n], ϵ[:, n], gp.copula) for n in axes(μ, 2)]
end

_point_marginals(d::_CopulaPointDist) = Normal.(d.μ, sqrt.(d.σ_f .^ 2 .+ d.ϵ .^ 2))

## ResidualPCA ##

# PC-score variances σ_k²(x) at `X` (K×N): `λ_pc[k]` unless `varying[k]`
function _pc_var(gp::ResidualPCAGP, X)
    σ² = repeat(gp.λ_pc, 1, length(X))
    for k in findall(gp.varying)
        σ²[k, :] = _pc_model_var(gp, gp.pcs[k], X)
    end
    return σ²
end
function _pc_model_var(gp::ResidualPCAGP{T, P, D, <:IndependentImprovedMLHGP}, m,
        X) where {T, P, D}
    v = first(gp.base.models).v
    _as_eltype(T, moment_to_noise_var(mean(m.ρ(X)), v, T(correction_factor(v))))
end
function _pc_model_var(::ResidualPCAGP{T, P, D, <:IndependentMLHGP}, m, X) where {T, P, D}
    _noise_var(m, X)
end

# Unnormalized shock factor: ξ ∝ W s + W_res r has covariance M(x) = W diag(σ²) Wᵀ + W_res W_resᵀ;
# returns σ_z (K×N) and the per-output scale sqrt(diag M) (D×N) that turns M into R(x)
function _shock_factor(gp::ResidualPCAGP, X)
    σ² = _pc_var(gp, X)
    return sqrt.(σ²), sqrt.(gp.W .^ 2 * σ² .+ vec(sum(abs2, gp.W_res; dims = 2)))
end

function StatsBase.mean_and_cov(fgp::_FiniteResidualPCAGP)
    gp = fgp.gp
    μ, σ²_f, ϵ² = _base_parts(fgp)
    σ_z, d = _shock_factor(gp, ColVecs(fgp.X))
    Σ_res = gp.W_res * gp.W_res'
    a = sqrt.(ϵ²) ./ d                                       # ϵ ⊙ diag(M)^(-1/2)
    Σ = stack(a[:, n] .* (gp.W * Diagonal(σ_z[:, n] .^ 2) * gp.W' + Σ_res) .* a[:, n]' +
              Diagonal(σ²_f[:, n]) for n in axes(a, 2))
    return μ, Σ
end

Statistics.mean(fgp::_FiniteResidualPCAGP) = mean(_base_fgp(fgp))
Statistics.var(fgp::_FiniteResidualPCAGP) = var(_base_fgp(fgp))
StatsBase.mean_and_var(fgp::_FiniteResidualPCAGP) = mean_and_var(_base_fgp(fgp))
Statistics.cov(fgp::_FiniteResidualPCAGP) = last(mean_and_cov(fgp))

function Random.rand(rng::Random.AbstractRNG, fgp::_FiniteResidualPCAGP{T}) where {T}
    gp = fgp.gp
    F, ϵ = _signal_draws_and_scale(rng, fgp)
    σ_z, d = _shock_factor(gp, ColVecs(fgp.X))
    N = size(F, 2)
    ξ = gp.W * (σ_z .* randn(rng, T, size(σ_z))) .+
        gp.W_res * randn(rng, T, size(gp.W_res, 2), N)
    return F .+ ϵ .* ξ ./ d
end
