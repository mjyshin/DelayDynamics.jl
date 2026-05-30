#=======================================#
#= GaussianProcess callable dispatch   =#
#=======================================#
#
# Concrete subtypes define their own batch callable:
#
#   (gp::HomoscedasticGP)(vecs::AbstractVector{<:AbstractVector})  → FiniteGP
#   (gp::ImprovedMLHGP)(vecs::AbstractVector{<:AbstractVector})    → FiniteGP
#   (gp::MLHGP)(vecs::AbstractVector{<:AbstractVector})            → FiniteGP
#
# These two methods complete the interface for ALL subtypes:

"""
    (gp::GaussianProcess)(x::AbstractVector{<:Real}) -> Normal

Evaluate the predictive distribution at a single input point `x`, returning a
`Distributions.Normal(μ, σ)`. Enables `mean(gp(x))`, `var(gp(x))`, `rand(gp(x))`.
"""
(gp::GaussianProcess)(x::AbstractVector{<:Real}) =
    first(marginals(gp(ColVecs(reshape(x, :, 1)))))

"""
    (gp::GaussianProcess)(X::AbstractMatrix{<:Real}) -> FiniteGP

Convenience overload for raw column-major matrices. Emits a warning and delegates
to `gp(ColVecs(X))`. Prefer `gp(ColVecs(X))` or `gp(RowVecs(X))` to suppress.
"""
function (gp::GaussianProcess)(X::AbstractMatrix{<:Real})
    @warn "Passing a raw `AbstractMatrix` to a `GaussianProcess` is ambiguous. " *
          "Use `gp(ColVecs(X))` for column-major or `gp(RowVecs(X))` for row-major " *
          "inputs to suppress this warning."
    return gp(ColVecs(X))
end


#==================================#
#= Normal constructors on GPs     =#
#==================================#
#
# These mirror the `gp(x) → Normal` callable but use explicit function syntax,
# making the intent clear when passing inputs separately from the GP.

"""
    Distributions.Normal(gp::GaussianProcess, x::AbstractVector{<:Real}) -> Normal

Marginal predictive distribution at a single input `x`. Equivalent to `gp(x)`.
"""
Distributions.Normal(gp::GaussianProcess, x::AbstractVector{<:Real}) = gp(x)

"""
    Distributions.Normal(gp::GaussianProcess, X::AbstractVector{<:AbstractVector}) -> Vector{Normal}

Marginal predictive distributions at multiple input points. Returns the vector of
per-point marginal `Normal` distributions from the GP posterior.
"""
Distributions.Normal(gp::GaussianProcess, X::AbstractVector{<:AbstractVector}) =
    marginals(gp(X))
