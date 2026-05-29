#==============#
#= Statistics =#
#==============#
#
# JuliaGPs-style surface: every method dispatches on `GPModel` (the union of
# `HomoscedasticGP` and any `HeteroscedasticGP <: GPModel`). Two query forms:
#
# - Single point  : `mean(m, x::AbstractVector)` returns a scalar
# - Batch         : `mean(m, X::AbstractMatrix)` returns a vector (one entry per
#                   column of `X`)
#
# `var` and `std` include the *posterior predictive* noise component (i.e.
# `var(f(x) + ε)`), matching `AbstractGPs.mean_and_var` semantics for the
# noise-augmented posterior.


#==============================#
#= HomoscedasticGP           =#
#==============================#

"""
    mean(m::HomoscedasticGP, X::AbstractMatrix)

Posterior mean at each column of `X`.
"""
Statistics.mean(m::HomoscedasticGP, X::AbstractMatrix{<:Real}) =
    mean(m.ρ(ColVecs(X)))
Statistics.mean(m::HomoscedasticGP, x::AbstractVector{<:Real}) =
    mean(m, reshape(x, :, 1))[1]

"""
    var(m::HomoscedasticGP, X::AbstractMatrix)

Posterior predictive variance at each column of `X`, including the homoscedastic
noise `θ.ϵ²`.
"""
Statistics.var(m::HomoscedasticGP, X::AbstractMatrix{<:Real}) =
    var(m.ρ(ColVecs(X))) .+ m.θ.ϵ^2
Statistics.var(m::HomoscedasticGP, x::AbstractVector{<:Real}) =
    var(m, reshape(x, :, 1))[1]

"""
    mean_and_var(m::HomoscedasticGP, X::AbstractMatrix)

Posterior predictive mean and variance jointly.
"""
StatsBase.mean_and_var(m::HomoscedasticGP, X::AbstractMatrix{<:Real}) = begin
    μ, σ² = mean_and_var(m.ρ(ColVecs(X)))
    return μ, σ² .+ m.θ.ϵ^2
end
StatsBase.mean_and_var(m::HomoscedasticGP, x::AbstractVector{<:Real}) = begin
    μ, σ² = mean_and_var(m, reshape(x, :, 1))
    return μ[1], σ²[1]
end


#==============================#
#= HeteroscedasticGP        =#
#==============================#
#
# For the abstract `HeteroscedasticGP`, defaults assume `m.trend` and `m.noise`
# are the two homoscedastic GPs and `m.v` is the moment order — this matches
# `ImprovedMLHGP`. Future concrete het types can override.

"""
    mean(m::HeteroscedasticGP, X::AbstractMatrix)

Posterior mean — delegates to the trend GP.
"""
Statistics.mean(m::HeteroscedasticGP, X::AbstractMatrix{<:Real}) = mean(m.trend, X)
Statistics.mean(m::HeteroscedasticGP, x::AbstractVector{<:Real}) = mean(m.trend, x)

"""
    var(m::HeteroscedasticGP, X::AbstractMatrix)

Posterior predictive variance with input-dependent noise. The trend GP contributes
its latent-function variance (without the trend `ϵ²` — that constant is replaced
by the het noise process); the noise GP contributes
`(max(0, mean_noise(x)) · s_v)^(2/v)`.
"""
function Statistics.var(m::HeteroscedasticGP, X::AbstractMatrix{<:Real})
    s_v = correction_factor(m.v)
    σ²  = var(m.trend.ρ(ColVecs(X)))                  # latent only (no trend ϵ²)
    ϵ²  = max.(0, mean(m.noise, X) .* s_v) .^ (2/m.v)
    return max.(zero(eltype(σ²)), σ² .+ ϵ²)
end
Statistics.var(m::HeteroscedasticGP, x::AbstractVector{<:Real}) =
    var(m, reshape(x, :, 1))[1]

"""
    mean_and_var(m::HeteroscedasticGP, X::AbstractMatrix)

Joint mean and predictive variance.
"""
function StatsBase.mean_and_var(m::HeteroscedasticGP, X::AbstractMatrix{<:Real})
    s_v   = correction_factor(m.v)
    μ, σ² = mean_and_var(m.trend.ρ(ColVecs(X)))       # latent only
    ϵ²    = max.(0, mean(m.noise, X) .* s_v) .^ (2/m.v)
    return μ, max.(zero(eltype(σ²)), σ² .+ ϵ²)
end
StatsBase.mean_and_var(m::HeteroscedasticGP, x::AbstractVector{<:Real}) = begin
    μ, σ² = mean_and_var(m, reshape(x, :, 1))
    return μ[1], σ²[1]
end


#====================#
#= Shared (std)    =#
#====================#

"""
    std(m::GPModel, x_or_X)

Posterior predictive standard deviation.
"""
Statistics.std(m::GPModel, X::AbstractMatrix{<:Real}) = sqrt.(var(m, X))
Statistics.std(m::GPModel, x::AbstractVector{<:Real}) = sqrt(var(m, x))

"""
    mean_and_std(m::GPModel, x_or_X)

Joint posterior predictive mean and standard deviation.
"""
StatsBase.mean_and_std(m::GPModel, X::AbstractMatrix{<:Real}) = begin
    μ, σ² = mean_and_var(m, X)
    return μ, sqrt.(max.(σ², zero(eltype(σ²))))
end
StatsBase.mean_and_std(m::GPModel, x::AbstractVector{<:Real}) = begin
    μ, σ² = mean_and_var(m, x)
    return μ, sqrt(max(σ², zero(σ²)))
end
