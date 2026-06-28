## MISOGaussianProcess callable dispatch ##
#
# Concrete MISO subtypes define their own batch callable:
#
#   (gp::MISOHomoscedasticGP)(vecs::AbstractVector{<:AbstractVector})  → FiniteGP
#   (gp::MISOImprovedMLHGP)(vecs::AbstractVector{<:AbstractVector})    → FiniteGP
#   (gp::MISOMLHGP)(vecs::AbstractVector{<:AbstractVector})            → FiniteGP
#
# MISOGaussianProcess is a Union alias for the three MISO concrete types.
# These two methods complete the interface for ALL MISO subtypes:

"""
    (gp::MISOGaussianProcess)(x::AbstractVector{<:Real}) -> Normal

Evaluate the predictive distribution at a single input point `x`, returning a
`Distributions.Normal(μ, σ)`. Enables `mean(gp(x))`, `var(gp(x))`, `rand(gp(x))`.
"""
(gp::MISOGaussianProcess)(x::AbstractVector{<:Real}) =
    first(marginals(gp(ColVecs(reshape(x, :, 1)))))

"""
    (gp::MISOGaussianProcess)(X::AbstractMatrix{<:Real}) -> FiniteGP

Convenience overload for raw column-major matrices. Emits a warning and delegates
to `gp(ColVecs(X))`. Prefer `gp(ColVecs(X))` or `gp(RowVecs(X))` to suppress.
"""
function (gp::MISOGaussianProcess)(X::AbstractMatrix{<:Real})
    @warn "Passing a raw `AbstractMatrix` to a `MISOGaussianProcess` is ambiguous. " *
        "Use `gp(ColVecs(X))` for column-major or `gp(RowVecs(X))` for row-major " *
        "inputs to suppress this warning."
    return gp(ColVecs(X))
end


## P=1 convenience callables ##
#
# When the GP has a 1-dimensional input space (P=1), the types of arguments become
# unambiguous and the user can omit the vector/ColVecs wrapping:
#
#   gp(0.5)          scalar input  → single point → Normal   (any-P needs gp([0.5]))
#   gp([0.5, 1.0])   plain Vector  → N=2 points  → FiniteGP (any-P treats as P-dim point)
#
# These P=1 overloads shadow the generic `(gp::MISOGaussianProcess)(x::AbstractVector)`
# because `MISO*GP{T, 1}` is more specific than the Union type.

(gp::MISOHomoscedasticGP{T, 1})(x::Real) where {T} =
    first(marginals(gp(ColVecs(reshape([float(x)], 1, 1)))))
(gp::MISOMLHGP{T, 1})(x::Real) where {T} =
    first(marginals(gp(ColVecs(reshape([float(x)], 1, 1)))))
(gp::MISOImprovedMLHGP{T, 1})(x::Real) where {T} =
    first(marginals(gp(ColVecs(reshape([float(x)], 1, 1)))))

(gp::MISOHomoscedasticGP{T, 1})(X::AbstractVector{<:Real}) where {T} =
    gp(ColVecs(reshape(float.(X), 1, :)))
(gp::MISOMLHGP{T, 1})(X::AbstractVector{<:Real}) where {T} =
    gp(ColVecs(reshape(float.(X), 1, :)))
(gp::MISOImprovedMLHGP{T, 1})(X::AbstractVector{<:Real}) where {T} =
    gp(ColVecs(reshape(float.(X), 1, :)))


## Normal constructors on GPs ##
#
# These mirror the `gp(x) → Normal` callable but use explicit function syntax,
# making the intent clear when passing inputs separately from the GP.

"""
    Distributions.Normal(gp::MISOGaussianProcess, x::AbstractVector{<:Real}) -> Normal

Marginal predictive distribution at a single input `x`. Equivalent to `gp(x)`.
"""
Distributions.Normal(gp::MISOGaussianProcess, x::AbstractVector{<:Real}) = gp(x)

"""
    Distributions.Normal(gp::MISOGaussianProcess, X::AbstractVector{<:AbstractVector}) -> Vector{Normal}

Marginal predictive distributions at multiple input points. Returns the vector of
per-point marginal `Normal` distributions from the GP posterior.
"""
Distributions.Normal(gp::MISOGaussianProcess, X::AbstractVector{<:AbstractVector}) =
    marginals(gp(X))

