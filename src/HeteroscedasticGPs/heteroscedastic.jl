## Shared het primitives ##

function build_het_post(
        k::Kernel, θ::NamedTuple, X::ColVecs, y::AbstractVector{<:Real}, jitter::Real)
    ρ_prior = build_prior(k, θ)
    posterior(ρ_prior(X, Diagonal(θ.ϵ .^ 2 .+ jitter)), y)
end

function het_loss(
        k::Kernel, θ::NamedTuple, X::ColVecs, y::AbstractVector{<:Real}, jitter::Real)
    ρ_prior = build_prior(k, θ)
    -logpdf(ρ_prior(X, Diagonal(θ.ϵ .^ 2 .+ jitter)), y)
end

"""
    correction_factor(v::Int) -> Float64

Return `s_v = √π / (2^(v/2) · Γ((v+1)/2))`, the reciprocal of the absolute-`v`-th-moment
scale factor of a centered Gaussian (`E[|X|ᵛ] = σᵛ / s_v`). The [`ImprovedMLHGP`](@ref) fit
uses it to back out a noise standard deviation via `σᵛ = s_v · mean(|residuals|ᵛ)`.
"""
correction_factor(v::Int) = sqrt(π) / (2^(v / 2) * gamma((v + 1) / 2))

"""
    default_noise_sd_min

Lower bound on an [`ImprovedMLHGP`](@ref) noise std, as a fraction of the noise GP's global
level `(s_v · m_z)^(1/v)` (`m_z`, the noise GP's constant mean, is the mean of `|r|ᵛ`). The
noise GP's mean can fall below 0 where the true noise is small. The bare `max(0, ·)` then
leaves almost no noise there: the signal refit interpolates those points and the predictive
density is overconfident (test NLPD ≈ 1e6 in one Williams (1996) benchmark case, n = 400).
The bound is active only below 1 % of the global level. It also applies to models loaded
from files written before it existed.
"""
const default_noise_sd_min = 0.01

# Minimum noise variance of an ImprovedMLHGP noise GP `noise_gp` (see `default_noise_sd_min`)
function _noise_var_min(noise_gp, v::Int, s_v::Real)
    level = max(noise_gp.θ.m * s_v, zero(s_v))^(1 / oftype(s_v, v))
    return (oftype(s_v, default_noise_sd_min) * level)^2
end

"""
    moment_to_noise_var(μ_z, v, s_v) -> AbstractVector

Convert a noise-moment GP mean prediction to a noise-variance vector.

Implements `g̃²ᵢ = max(0, μ_zᵢ · s_v)^(2/v)`, where `s_v = correction_factor(v)`.
The `max(0, ·)` clips non-physical negative predictions (Algorithm 2, Zhang & Ni 2020).
Callers then apply the lower bound [`default_noise_sd_min`](@ref).

**Do not replace this with a log/exp transform** (as in the original [`MLHGP`](@ref)). The
[`ImprovedMLHGP`](@ref)'s unbiasedness guarantee relies on fitting the noise GP on raw `|r|^v`
and using `correction_factor(v)` to de-bias the moment. A log/exp round-trip introduces
a Jensen-inequality bias (systematically underestimates noise) — exactly the flaw the
paper was designed to fix.

Note on scope: Zhang & Ni (2020)'s unbiasedness proof assumes `r` already has the
*correct* residual variance to convert. It does not cover — and this function does
nothing about — the separate, unrelated bias from `r` being an in-sample residual of a
signal GP evaluated at its own training points (see
[`ImprovedMLHGP`](@ref)'s `loo_correct` keyword and
`docs/src/coupled_noise.md` §4).
"""
function moment_to_noise_var(μ_z, v::Int, s_v::Real)
    m = max.(0, μ_z .* s_v)
    return m .^ (2 / eltype(m)(v))
end
