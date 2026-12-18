## Shared het primitives ##

"""
    correction_factor(v::Int) -> Float64

Return `s_v = √π / (2^(v/2) · Γ((v+1)/2))`, the reciprocal of the absolute-`v`-th-moment
scale factor of a centered Gaussian (`E[|X|ᵛ] = σᵛ / s_v`). The [`ImprovedMLHGP`](@ref) fit
uses it to back out a noise standard deviation via `σᵛ = s_v · mean(|residuals|ᵛ)`.
"""
correction_factor(v::Int) = sqrt(π) / (2^(v / 2) * gamma((v + 1) / 2))

# Minimum ImprovedMLHGP noise std, as a fraction of the noise GP's global level; see the
# `ImprovedMLHGP` docstring. It also applies to models saved before it existed.
const _noise_sd_min = 0.01

# Minimum noise variance of an ImprovedMLHGP noise GP `noise_gp`: `_noise_sd_min` times the
# global level `(s_v · m_z)^(1/v)`, squared
function _noise_var_min(noise_gp, v::Int, s_v::Real)
    level = max(noise_gp.θ.m * s_v, zero(s_v))^(1 / oftype(s_v, v))
    return (oftype(s_v, _noise_sd_min) * level)^2
end

"""
    moment_to_noise_var(μ_z, v, s_v) -> AbstractVector

Convert a noise-moment GP mean prediction to a noise-variance vector.

Implements `g̃²ᵢ = max(0, μ_zᵢ · s_v)^(2/v)`, where `s_v = correction_factor(v)`.
The `max(0, ·)` clips non-physical negative predictions (Algorithm 2, Zhang & Ni 2020).
Callers then apply the noise minimum `_noise_var_min`.

**Do not replace this with a log/exp transform** (as in the original [`MLHGP`](@ref)). The
[`ImprovedMLHGP`](@ref)'s unbiasedness guarantee relies on fitting the noise GP on raw `|r|^v`
and using `correction_factor(v)` to de-bias the moment. A log/exp round-trip introduces
a Jensen-inequality bias (systematically underestimates noise) — exactly the flaw the
paper was designed to fix.

Note on scope: Zhang & Ni (2020)'s unbiasedness proof assumes `r` already has the
*correct* residual variance to convert. It does not cover — and this function does
nothing about — the separate, unrelated bias from `r` being an in-sample residual of a
signal GP evaluated at its own training points (see
[`ImprovedMLHGP`](@ref)'s `loo_correct` keyword).
"""
function moment_to_noise_var(μ_z, v::Int, s_v::Real)
    m = max.(0, μ_z .* s_v)
    return m .^ (2 / eltype(m)(v))
end
