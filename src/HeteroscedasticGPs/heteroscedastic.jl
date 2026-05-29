#======================#
#= Heteroscedastic GP =#
#======================#

"""
    HeteroscedasticGP{T<:AbstractFloat, P}

Abstract supertype for heteroscedastic Gaussian-process predictors — GP trend with
input-dependent noise. Concrete subtypes (e.g. [`ImprovedMLHGP`](@ref)) implement
the JuliaGPs-style query surface (`mean`, `var`, `std`, `mean_and_var`,
`mean_and_std`, `Distributions.Normal`).

Different concrete subtypes correspond to different inference algorithms for the
noise process: MLHGP (Kersting et al. 2007), improved MLHGP (Zhang & Ni 2020),
variational HGP, etc. The default (via `fit(HeteroscedasticGP, ...)`) is
[`ImprovedMLHGP`](@ref).
"""
abstract type HeteroscedasticGP{T<:AbstractFloat, P} <: GaussianProcess{T, P} end


#=========================#
#= Shared het primitives =#
#=========================#

build_het_post(k::Kernel, θ::NamedTuple, X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real}, δ::Real) = begin
    ρ_prior = build_prior(k, θ)
    posterior(ρ_prior(ColVecs(X), Diagonal(θ.ϵ.^2 .+ δ)), y)
end

het_loss(k::Kernel, θ::NamedTuple, X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real}, δ::Real) = begin
    ρ_prior = build_prior(k, θ)
    -logpdf(ρ_prior(ColVecs(X), Diagonal(θ.ϵ.^2 .+ δ)), y)
end

"""
    correction_factor(v::Int) -> Float64

Bias correction factor for the absolute-`v`-th moment of a centered Gaussian:
`E[|X|ᵛ] = σᵛ · (2^(v/2) · Γ((v+1)/2)) / √π`. Used by the improved-MLHGP fit to
back out a noise standard deviation from `mean(|residuals|ᵛ)`.
"""
correction_factor(v::Int) = sqrt(π) / (2^(v/2) * gamma((v + 1) / 2))
