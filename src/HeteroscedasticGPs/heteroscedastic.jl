## Heteroscedastic GP ##

"""
    HeteroscedasticGP{T<:AbstractFloat}

Abstract family type for all heteroscedastic GPs — those with input-dependent noise.
Concrete subtypes correspond to different noise-inference algorithms:
[`MLHGP`](@ref) (Kersting et al. 2007) and [`ImprovedMLHGP`](@ref) (Zhang & Ni 2020).
Each of these is itself abstract with `MISO*` (concrete) and `MIMO*` (abstract) children.

The default algorithm via `fit(HeteroscedasticGP, ...)` is [`ImprovedMLHGP`](@ref).
"""
abstract type HeteroscedasticGP{T <: AbstractFloat} <: GaussianProcess{T} end


## Shared het primitives ##

build_het_post(k::Kernel, θ::NamedTuple, X::ColVecs, y::AbstractVector{<:Real}, δ::Real) = begin
    ρ_prior = build_prior(k, θ)
    posterior(ρ_prior(X, Diagonal(θ.ϵ .^ 2 .+ δ)), y)
end

het_loss(k::Kernel, θ::NamedTuple, X::ColVecs, y::AbstractVector{<:Real}, δ::Real) = begin
    ρ_prior = build_prior(k, θ)
    -logpdf(ρ_prior(X, Diagonal(θ.ϵ .^ 2 .+ δ)), y)
end

"""
    correction_factor(v::Int) -> Float64

Bias correction factor for the absolute-`v`-th moment of a centered Gaussian:
`E[|X|ᵛ] = σᵛ · (2^(v/2) · Γ((v+1)/2)) / √π`. Used by the improved-MLHGP fit to
back out a noise standard deviation from `mean(|residuals|ᵛ)`.
"""
correction_factor(v::Int) = sqrt(π) / (2^(v / 2) * gamma((v + 1) / 2))

"""
    moment_to_noise_var(μ_z, v, s_v) -> AbstractVector

Convert a noise-moment GP mean prediction to a noise-variance vector.

Implements `g̃²ᵢ = max(0, μ_zᵢ · s_v)^(2/v)`, where `s_v = correction_factor(v)`.
The `max(0, ·)` clips non-physical negative predictions (Algorithm 2, Zhang & Ni 2020).

**Do not replace this with a log/exp transform** (as in the original MLHGP). The
improved MLHGP's unbiasedness guarantee relies on fitting the noise GP on raw `|r|^v`
and using `correction_factor(v)` to de-bias the moment. A log/exp round-trip introduces
a Jensen-inequality bias (systematically underestimates noise) — exactly the flaw the
paper was designed to fix.
"""
moment_to_noise_var(μ_z, v::Int, s_v::Real) = max.(0, μ_z .* s_v) .^ (2 / v)
