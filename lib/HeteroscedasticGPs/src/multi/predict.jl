## Independent ##

const _FiniteIndependentGP = FiniteMOGP{<:AbstractFloat, <:IndependentMOGP}

function _indep_mean(fgp::FiniteMOGP)
    stack(mean(m(fgp.x)) for m in fgp.gp.models; dims = 1)
end
function _indep_var(fgp::FiniteMOGP)
    # Floor roundoff negatives of diag(K) - diag(A'A) (worse in Float32) before any `sqrt`
    stack(begin
              v = var(m(fgp.x))
              max.(zero(eltype(v)), v)
          end for m in fgp.gp.models; dims = 1)
end
# One prediction per model for both moments (mean and var share the cross-kernel rows)
function _indep_mean_and_var(fgp::FiniteMOGP)
    mvs = [mean_and_var(m(fgp.x)) for m in fgp.gp.models]
    σ² = stack(last.(mvs); dims = 1)
    return stack(first.(mvs); dims = 1), max.(zero(eltype(σ²)), σ²)
end
function _indep_rand(rng::Random.AbstractRNG, fgp::FiniteMOGP{T}) where {T}
    max_jitter = T(_sample_δmax)
    stack(
        begin
            samp, δ_used = _retry_with_jitter(zero(T), max_jitter) do δ_curr
                rand(rng, m(fgp.x, δ_curr))
            end
            δ_used > 0 &&
                @debug "GP sample required jitter to avoid PosDefException" δ_used
            samp
        end
        for m in fgp.gp.models; dims = 1
    )
end

Statistics.mean(fgp::_FiniteIndependentGP) = _indep_mean(fgp)
Statistics.var(fgp::_FiniteIndependentGP) = _indep_var(fgp)

Random.rand(rng::Random.AbstractRNG, fgp::_FiniteIndependentGP) = _indep_rand(rng, fgp)

# Each GP type defines its own `mean_and_var`; `std` and `mean_and_std` build on it.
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

StatsBase.mean_and_var(fgp::_FiniteIndependentGP) = _indep_mean_and_var(fgp)

"""
    marginals(fgp::FiniteMOGP) -> Vector

The law of the `D` outputs at each of the `N` points, each on its own: element `n` has the
distribution of `rand(gp([x[n]]))[:, 1]`, and there is no correlation across points. Every
element has `length`, `mean`, `var`, `std`, `cov` and `rand`; output `d`'s marginal is
`Normal(mean(m)[d], std(m)[d])`.

- [`IndependentMOGP`](@ref): a diagonal `MvNormal`. An output with zero variance is a
  point mass: `rand` gives its mean, but `logpdf` is not finite.
- [`ResidualPCAGP`](@ref): an `MvNormal`.
- [`ResidualCopulaGP`](@ref): a `Sampleable` with a copula over the noise. It is not a
  `Distribution`, because its density has no closed form.
"""
AbstractGPs.marginals(fgp::FiniteMOGP) = _marginals(fgp)

function _marginals(fgp::_FiniteIndependentGP)
    μ, σ² = _indep_mean_and_var(fgp)
    return [MvNormal(μ[:, n], Diagonal(σ²[:, n])) for n in axes(μ, 2)]
end

## ResidualCopula / ResidualPCA ##
# Both add coupled noise ϵ(x) ⊙ ξ to the independent signal posteriors of `base`:
# ξ = Φ⁻¹(U), U ~ copula, or ξ = W s(x) + δ. Copula marginals equal `base`'s.

const _FiniteScaledGP{T} = FiniteMOGP{T, <:Union{ResidualCopulaGP, ResidualPCAGP}}
const _FiniteCopulaGP{T} = FiniteMOGP{T, <:ResidualCopulaGP}
const _FiniteResidualPCAGP{T} = FiniteMOGP{T, <:ResidualPCAGP}

_base_fgp(fgp::_FiniteScaledGP) = FiniteMOGP(fgp.gp.base, fgp.x)

Statistics.mean(fgp::_FiniteCopulaGP) = mean(_base_fgp(fgp))
Statistics.var(fgp::_FiniteCopulaGP) = var(_base_fgp(fgp))
StatsBase.mean_and_var(fgp::_FiniteCopulaGP) = mean_and_var(_base_fgp(fgp))

# Signal posterior mean, signal (epistemic) variance, and noise variance ϵ², each D×N
function _base_parts(fgp::_FiniteScaledGP{T}) where {T}
    X = fgp.x
    ms = fgp.gp.base.models
    fs = [mean_and_var(latent(m)(X, zero(T))) for m in ms]
    μ = stack(first.(fs); dims = 1)
    σ²_f = max.(zero(T), stack(last.(fs); dims = 1))
    ϵ² = stack(_noise_var(m, X) for m in ms; dims = 1)
    return μ, σ²_f, ϵ²
end

# Joint signal draws (D×N) and noise scale ϵ (D×N) of `base` at `fgp.x`
function _signal_draws_and_scale(rng::Random.AbstractRNG, fgp::_FiniteScaledGP{T}) where {T}
    X = fgp.x
    ms = fgp.gp.base.models
    # Same jitter-escalation mechanism as `_indep_rand`, on the noiseless signal posterior.
    F = stack(
        first(_retry_with_jitter(T(1e-10), T(_epistemic_δmax)) do δ_curr
            rand(rng, latent(m)(X, δ_curr))
        end) for m in ms; dims = 1)
    return F, sqrt.(stack(_noise_var(m, X) for m in ms; dims = 1))
end

function Random.rand(rng::Random.AbstractRNG, fgp::_FiniteCopulaGP{T}) where {T}
    F, ϵ = _signal_draws_and_scale(rng, fgp)
    ξ = quantile.(Normal(), rand(rng, fgp.gp.copula, size(F, 2)))
    return F .+ ϵ .* T.(ξ)
end

# y = μ + σ_f ⊙ randn + ϵ ⊙ Φ⁻¹(U), U ~ copula: the N = 1 case of `rand` above. `R` is the
# normal-score correlation `R_ns` of the GP, for `cov`.
struct _CopulaPointDist{T, C} <: Sampleable{Multivariate, Continuous}
    μ::Vector{T}
    σ_f::Vector{T}
    ϵ::Vector{T}
    copula::C
    R::Matrix{T}
end

Base.length(d::_CopulaPointDist) = length(d.μ)
Base.eltype(::Type{<:_CopulaPointDist{T}}) where {T} = T
Statistics.mean(d::_CopulaPointDist) = d.μ
# Each output is Gaussian: signal variance σ_f² plus noise variance ϵ²
Statistics.var(d::_CopulaPointDist) = d.σ_f .^ 2 .+ d.ϵ .^ 2
Statistics.std(d::_CopulaPointDist) = sqrt.(var(d))
# Signal variance is uncorrelated across outputs; the noise is correlated through the copula
Statistics.cov(d::_CopulaPointDist) = d.ϵ .* d.R .* d.ϵ' + Diagonal(d.σ_f .^ 2)

function Distributions._rand!(
        rng::Random.AbstractRNG, d::_CopulaPointDist, x::AbstractVector{<:Real})
    ξ = quantile.(Normal(), rand(rng, d.copula))
    x .= d.μ .+ d.σ_f .* randn(rng, eltype(d.μ), length(d.μ)) .+ d.ϵ .* ξ
end

function _marginals(fgp::_FiniteCopulaGP)
    μ, σ²_f, ϵ² = _base_parts(fgp)
    σ_f, ϵ = sqrt.(σ²_f), sqrt.(ϵ²)
    gp = fgp.gp
    return [_CopulaPointDist(μ[:, n], σ_f[:, n], ϵ[:, n], gp.copula, gp.R_ns)
            for n in axes(μ, 2)]
end

## ResidualPCA ##

# PC-score variances σ_k²(x) at `X` (K×N): `λ_pc[k]` unless `varying[k]`
function _pc_var(gp::ResidualPCAGP, X)
    σ² = repeat(gp.λ_pc, 1, length(X))
    for k in findall(gp.varying)
        σ²[k, :] = _pc_model_var(gp, gp.pcs[k], X)
    end
    return σ²
end
_pc_model_var(gp::ResidualPCAGP, m, X) = _pc_model_var(first(gp.base.models), m, X)
function _pc_model_var(
        base_model::HeteroscedasticGP{T, P, <:ImprovedMLHGP}, m, X) where {T, P}
    v = base_model.spec.v
    s_v = T(correction_factor(v))
    max.(moment_to_noise_var(mean(m.ρ(X)), v, s_v), _noise_var_min(m, v, s_v))
end
_pc_model_var(::HeteroscedasticGP{T, P, <:MLHGP}, m, X) where {T, P} = _noise_var(m, X)

# Unnormalized shock factor: ξ ∝ W s + W_res r has covariance M(x) = W diag(σ²) Wᵀ + W_res W_resᵀ;
# returns σ_z (K×N) and the per-output scale sqrt(diag M) (D×N) that turns M into R(x)
function _shock_factor(gp::ResidualPCAGP, X)
    σ² = _pc_var(gp, X)
    return sqrt.(σ²), sqrt.(gp.W .^ 2 * σ² .+ vec(sum(abs2, gp.W_res; dims = 2)))
end

# Mean (D×N) and per-point covariance (D×D×N)
function _mean_and_cov(fgp::_FiniteResidualPCAGP)
    gp = fgp.gp
    μ, σ²_f, ϵ² = _base_parts(fgp)
    σ_z, d = _shock_factor(gp, fgp.x)
    Σ_res = gp.W_res * gp.W_res'
    a = sqrt.(ϵ²) ./ d                                       # ϵ ⊙ diag(M)^(-1/2)
    Σ = stack(a[:, n] .* (gp.W * Diagonal(σ_z[:, n] .^ 2) * gp.W' + Σ_res) .* a[:, n]' +
              Diagonal(σ²_f[:, n]) for n in axes(a, 2))
    return μ, Σ
end

Statistics.mean(fgp::_FiniteResidualPCAGP) = mean(_base_fgp(fgp))
Statistics.var(fgp::_FiniteResidualPCAGP) = var(_base_fgp(fgp))
StatsBase.mean_and_var(fgp::_FiniteResidualPCAGP) = mean_and_var(_base_fgp(fgp))

function _marginals(fgp::_FiniteResidualPCAGP{T}) where {T}
    μ, Σ = _mean_and_cov(fgp)
    return [first(_retry_with_jitter(zero(T), T(_sample_δmax)) do δ_curr
                MvNormal(μ[:, n], Symmetric(Σ[:, :, n] + δ_curr * I))
            end) for n in axes(μ, 2)]
end

function Random.rand(rng::Random.AbstractRNG, fgp::_FiniteResidualPCAGP{T}) where {T}
    gp = fgp.gp
    F, ϵ = _signal_draws_and_scale(rng, fgp)
    σ_z, d = _shock_factor(gp, fgp.x)
    N = size(F, 2)
    ξ = gp.W * (σ_z .* randn(rng, T, size(σ_z))) .+
        gp.W_res * randn(rng, T, size(gp.W_res, 2), N)
    return F .+ ϵ .* ξ ./ d
end
