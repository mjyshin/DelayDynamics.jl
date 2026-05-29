#==========================#
#= Distribution surface   =#
#==========================#
#
# Match the `Distributions.Normal` constructor on top of the GP query surface.

"""
    Distributions.Normal(gp::GaussianProcess, X::AbstractMatrix) -> Vector{Normal}
    Distributions.Normal(gp::GaussianProcess, x::AbstractVector) -> Normal

Posterior predictive Gaussian(s) at the supplied query input(s). Each column of
`X` produces one `Normal(μ, σ)`; a single vector `x` produces one scalar `Normal`.
"""
function Distributions.Normal(gp::GaussianProcess, X::AbstractMatrix{<:Real})
    μ, σ = mean_and_std(gp, X)
    return Normal.(μ, σ)
end
function Distributions.Normal(gp::GaussianProcess, x::AbstractVector{<:Real})
    μ, σ = mean_and_std(gp, x)
    return Normal(μ, σ)
end
