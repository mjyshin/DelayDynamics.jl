#==============#
#= Statistics =#
#==============#
#
# JuliaGPs-style surface: every method dispatches on `GaussianProcess` (the union of
# `HomoscedasticGP` and any `HeteroscedasticGP <: GaussianProcess`). Two query forms:
#
# - Single point  : `mean(gp, x::AbstractVector)` returns a scalar
# - Batch         : `mean(gp, X::AbstractMatrix)` returns a vector (one entry per
#                   column of `X`)
#
# `var` and `std` include the *posterior predictive* noise component (i.e.
# `var(f(x) + ϵ)`), matching `AbstractGPs.mean_and_var` semantics for the
# noise-augmented posterior.


#==============================#
#= HomoscedasticGP           =#
#==============================#

"""
    mean(gp::HomoscedasticGP, X::AbstractMatrix)

Posterior mean at each column of `X`.
"""
Statistics.mean(gp::HomoscedasticGP, X::AbstractMatrix{<:Real}) =
    mean(gp.ρ(ColVecs(X)))
Statistics.mean(gp::HomoscedasticGP, x::AbstractVector{<:Real}) =
    mean(gp, reshape(x, :, 1))[1]

"""
    var(gp::HomoscedasticGP, X::AbstractMatrix)

Posterior predictive variance at each column of `X`, including the homoscedastic
noise `θ.ϵ²`.
"""
Statistics.var(gp::HomoscedasticGP, X::AbstractMatrix{<:Real}) =
    var(gp.ρ(ColVecs(X))) .+ gp.θ.ϵ^2
Statistics.var(gp::HomoscedasticGP, x::AbstractVector{<:Real}) =
    var(gp, reshape(x, :, 1))[1]

"""
    mean_and_var(gp::HomoscedasticGP, X::AbstractMatrix)

Posterior predictive mean and variance jointly.
"""
StatsBase.mean_and_var(gp::HomoscedasticGP, X::AbstractMatrix{<:Real}) = begin
    μ, σ² = mean_and_var(gp.ρ(ColVecs(X)))
    return μ, σ² .+ gp.θ.ϵ^2
end
StatsBase.mean_and_var(gp::HomoscedasticGP, x::AbstractVector{<:Real}) = begin
    μ, σ² = mean_and_var(gp, reshape(x, :, 1))
    return μ[1], σ²[1]
end


#==============================#
#= HeteroscedasticGP        =#
#==============================#
#
# For the abstract `HeteroscedasticGP`, defaults assume `gp.trend` and `gp.noise`
# are the two homoscedastic GPs and `gp.v` is the moment order — this matches
# `ImprovedMLHGP`. `MLHGP` overrides `var` and `mean_and_var` in mlhgp.jl.

"""
    mean(gp::HeteroscedasticGP, X::AbstractMatrix)

Posterior mean — delegates to the trend GP.
"""
Statistics.mean(gp::HeteroscedasticGP, X::AbstractMatrix{<:Real}) = mean(gp.trend, X)
Statistics.mean(gp::HeteroscedasticGP, x::AbstractVector{<:Real}) = mean(gp.trend, x)

"""
    var(gp::HeteroscedasticGP, X::AbstractMatrix)

Posterior predictive variance with input-dependent noise. The trend GP contributes
its latent-function variance (without the trend `ϵ²` — that constant is replaced
by the het noise process); the noise GP contributes
`(max(0, mean_noise(x)) · s_v)^(2/v)`.
"""
function Statistics.var(gp::HeteroscedasticGP, X::AbstractMatrix{<:Real})
    s_v = correction_factor(gp.v)
    σ²  = var(gp.trend.ρ(ColVecs(X)))                  # latent only (no trend ϵ²)
    ϵ²  = max.(0, mean(gp.noise, X) .* s_v) .^ (2/gp.v)
    return max.(zero(eltype(σ²)), σ² .+ ϵ²)
end
Statistics.var(gp::HeteroscedasticGP, x::AbstractVector{<:Real}) =
    var(gp, reshape(x, :, 1))[1]

"""
    mean_and_var(gp::HeteroscedasticGP, X::AbstractMatrix)

Joint mean and predictive variance.
"""
function StatsBase.mean_and_var(gp::HeteroscedasticGP, X::AbstractMatrix{<:Real})
    s_v   = correction_factor(gp.v)
    μ, σ² = mean_and_var(gp.trend.ρ(ColVecs(X)))       # latent only
    ϵ²    = max.(0, mean(gp.noise, X) .* s_v) .^ (2/gp.v)
    return μ, max.(zero(eltype(σ²)), σ² .+ ϵ²)
end
StatsBase.mean_and_var(gp::HeteroscedasticGP, x::AbstractVector{<:Real}) = begin
    μ, σ² = mean_and_var(gp, reshape(x, :, 1))
    return μ[1], σ²[1]
end


#====================#
#= Shared (std)    =#
#====================#

"""
    std(gp::GaussianProcess, x_or_X)

Posterior predictive standard deviation.
"""
Statistics.std(gp::GaussianProcess, X::AbstractMatrix{<:Real}) = sqrt.(var(gp, X))
Statistics.std(gp::GaussianProcess, x::AbstractVector{<:Real}) = sqrt(var(gp, x))

"""
    mean_and_std(gp::GaussianProcess, x_or_X)

Joint posterior predictive mean and standard deviation.
"""
StatsBase.mean_and_std(gp::GaussianProcess, X::AbstractMatrix{<:Real}) = begin
    μ, σ² = mean_and_var(gp, X)
    return μ, sqrt.(max.(σ², zero(eltype(σ²))))
end
StatsBase.mean_and_std(gp::GaussianProcess, x::AbstractVector{<:Real}) = begin
    μ, σ² = mean_and_var(gp, x)
    return μ, sqrt(max(σ², zero(σ²)))
end
