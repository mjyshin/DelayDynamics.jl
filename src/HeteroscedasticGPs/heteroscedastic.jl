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
