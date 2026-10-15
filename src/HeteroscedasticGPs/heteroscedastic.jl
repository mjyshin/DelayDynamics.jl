## Heteroscedastic GP ##

"""
    AbstractHeteroscedasticGP{T<:AbstractFloat}

Abstract family type for all heteroscedastic GPs. These are GPs with noise that depends
on the input. Concrete subtypes correspond to different noise-inference algorithms:
[`AbstractMLHGP`](@ref) (Kersting et al. 2007) and [`AbstractImprovedMLHGP`](@ref) (Zhang & Ni 2020).
Each of these is itself abstract, with `SO*` (concrete) and `MO*` (abstract) children.

The default algorithm via `fit(AbstractHeteroscedasticGP, ...)` is [`AbstractImprovedMLHGP`](@ref).
"""
abstract type AbstractHeteroscedasticGP{T <: AbstractFloat} <: GaussianProcess{T} end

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

Returns `s_v = √π / (2^(v/2) · Γ((v+1)/2))`, the reciprocal of the absolute-`v`-th-moment
scale factor of a centered Gaussian (`E[|X|ᵛ] = σᵛ / s_v`). Used by the
improved-AbstractMLHGP fit to back out a noise standard deviation via
`σᵛ = s_v · mean(|residuals|ᵛ)`.
"""
correction_factor(v::Int) = sqrt(π) / (2^(v / 2) * gamma((v + 1) / 2))

"""
    moment_to_noise_var(μ_z, v, s_v) -> AbstractVector

Convert a noise-moment GP mean prediction to a noise-variance vector.

Implements `g̃²ᵢ = max(0, μ_zᵢ · s_v)^(2/v)`, where `s_v = correction_factor(v)`.
The `max(0, ·)` clips non-physical negative predictions (Algorithm 2, Zhang & Ni 2020).

**Do not replace this with a log/exp transform** (as in the original AbstractMLHGP). The
improved AbstractMLHGP's unbiasedness guarantee relies on fitting the noise GP on raw `|r|^v`
and using `correction_factor(v)` to de-bias the moment. A log/exp round-trip introduces
a Jensen-inequality bias (systematically underestimates noise) — exactly the flaw the
paper was designed to fix.

Note on scope: Zhang & Ni (2020)'s unbiasedness proof assumes `r` already has the
*correct* residual variance to convert. It does not cover — and this function does
nothing about — the separate, unrelated bias from `r` being an in-sample residual of a
signal GP evaluated at its own training points (see
[`fit(::Type{AbstractImprovedMLHGP})`](@ref)'s `loo_correct` keyword and
`docs/src/coupled_noise.md` §4).
"""
function moment_to_noise_var(μ_z, v::Int, s_v::Real)
    m = max.(0, μ_z .* s_v)
    return m .^ (2 / eltype(m)(v))
end
