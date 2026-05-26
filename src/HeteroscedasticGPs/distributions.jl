#==========================#
#= Distribution surface   =#
#==========================#
#
# Match the `Distributions.Normal` constructor on top of the GP query surface.
# This is the JuliaGPs-style replacement for the old package-level `normalize`
# function (which also shadowed `LinearAlgebra.normalize`).

"""
    Distributions.Normal(m::GPModel, X::AbstractMatrix) -> Vector{Normal}
    Distributions.Normal(m::GPModel, x::AbstractVector) -> Normal

Posterior predictive Gaussian(s) at the supplied query input(s). Each column of
`X` produces one `Normal(μ, σ)`; a single vector `x` produces one scalar `Normal`.
"""
function Distributions.Normal(m::GPModel, X::AbstractMatrix{<:Real})
    μ, σ = mean_and_std(m, X)
    return Normal.(μ, σ)
end
function Distributions.Normal(m::GPModel, x::AbstractVector{<:Real})
    μ, σ = mean_and_std(m, x)
    return Normal(μ, σ)
end
