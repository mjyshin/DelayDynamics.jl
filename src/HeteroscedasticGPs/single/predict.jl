## SOGaussianProcess callable dispatch ##
#
# Concrete SO subtypes define their own batch callable:
#
#   (gp::SOHomoscedasticGP)(vecs::AbstractVector{<:AbstractVector})  → FiniteGP
#   (gp::SOImprovedMLHGP)(vecs::AbstractVector{<:AbstractVector})    → FiniteGP
#   (gp::SOMLHGP)(vecs::AbstractVector{<:AbstractVector})            → FiniteGP
#
# SOGaussianProcess is a Union alias for the three SO concrete types.
# These two methods complete the interface for ALL SO subtypes:

# Floor-safe drop-in replacement for `AbstractGPs.marginals`. The direct variance formula
# `diag(K) - diag(A'A)` can dip fractionally negative from roundoff. `_indep_var` already
# guards against this same fact for the MO case (multi/predict.jl). Bare `marginals` does
# not floor this before `sqrt`, which risks a `DomainError`. The root cause is the same one
# `_indep_rand` guards against for joint/Cholesky sampling: heteroscedastic noise clamped
# to exactly 0 out-of-distribution (see `moment_to_noise_var`).
function _safe_marginals(fx)
    μ, σ² = AbstractGPs.mean_and_var(fx)
    T = eltype(σ²)
    return Normal.(μ, sqrt.(max.(zero(T), σ²)))
end

"""
    _point_dists(gp, X::AbstractMatrix) -> Vector

Predictive distribution of `gp` at each column of `X`, each on its own: one batched
prediction, but no correlation across columns. `rand(rng, _point_dists(gp, X)[n])` has the
distribution of `rand(rng, gp(X[:, n]))`. Used to draw many independent samples (e.g. one
per ensemble trajectory) from one prediction.
"""
_point_dists(gp::SOGaussianProcess, X::AbstractMatrix) = _safe_marginals(gp(ColVecs(X)))

"""
    _point_dist(gp, z::AbstractVector) -> Sampleable

[`_point_dists`](@ref) at the single input `z`.
"""
_point_dist(gp, z::AbstractVector) = only(_point_dists(gp, reshape(z, :, 1)))

"""
    _point_marginals(d) -> Vector{<:Normal}

Per-output marginal `Normal`s of a point distribution from [`_point_dists`](@ref).
"""
_point_marginals(d::Normal) = [d]

"""
    (gp::SOGaussianProcess)(x::AbstractVector{<:Real}) -> Normal

Evaluate the predictive distribution at a single input point `x`, returning a
`Distributions.Normal(μ, σ)`. Enables `mean(gp(x))`, `var(gp(x))`, `rand(gp(x))`.
"""
function (gp::SOGaussianProcess)(x::AbstractVector{<:Real})
    first(_safe_marginals(gp(ColVecs(reshape(x, :, 1)))))
end

"""
    (gp::SOGaussianProcess)(X::AbstractMatrix{<:Real}) -> FiniteGP

Convenience overload for raw column-major matrices. Emits a warning and delegates
to `gp(ColVecs(X))`. Prefer `gp(ColVecs(X))` or `gp(RowVecs(X))` to suppress.
"""
function (gp::SOGaussianProcess)(X::AbstractMatrix{<:Real})
    @warn "Passing a raw `AbstractMatrix` to a `SOGaussianProcess` is ambiguous. " *
          "Use `gp(ColVecs(X))` for column-major or `gp(RowVecs(X))` for row-major " *
          "inputs to suppress this warning."
    return gp(ColVecs(X))
end

## P=1 convenience callables ##
#
# When the GP has a 1-dimensional input space (P=1), the argument types become
# unambiguous. The user can omit the vector/ColVecs wrapping:
#
#   gp(0.5)          scalar input  → single point → Normal   (any-P needs gp([0.5]))
#   gp([0.5, 1.0])   plain Vector  → N=2 points  → FiniteGP (any-P treats as P-dim point)
#
# These P=1 overloads shadow the generic `(gp::SOGaussianProcess)(x::AbstractVector)`
# because `SO*GP{T, 1}` is more specific than the Union type.

function (gp::SOHomoscedasticGP{T, 1})(x::Real) where {T}
    first(_safe_marginals(gp(ColVecs(reshape([float(x)], 1, 1)))))
end
function (gp::SOMLHGP{T, 1})(x::Real) where {T}
    first(_safe_marginals(gp(ColVecs(reshape([float(x)], 1, 1)))))
end
function (gp::SOImprovedMLHGP{T, 1})(x::Real) where {T}
    first(_safe_marginals(gp(ColVecs(reshape([float(x)], 1, 1)))))
end

function (gp::SOHomoscedasticGP{T, 1})(X::AbstractVector{<:Real}) where {T}
    gp(ColVecs(reshape(float.(X), 1, :)))
end
function (gp::SOMLHGP{T, 1})(X::AbstractVector{<:Real}) where {T}
    gp(ColVecs(reshape(float.(X), 1, :)))
end
function (gp::SOImprovedMLHGP{T, 1})(X::AbstractVector{<:Real}) where {T}
    gp(ColVecs(reshape(float.(X), 1, :)))
end

## Normal constructors on GPs ##
#
# These mirror the `gp(x) → Normal` callable, but use explicit function syntax.
# This makes the intent clear when passing inputs separately from the GP.

"""
    Distributions.Normal(gp::SOGaussianProcess, x::AbstractVector{<:Real}) -> Normal

Marginal predictive distribution at a single input `x`. Always treats `x` as one
point. This differs from `gp(x)`: for P=1 GPs, `gp(x)` treats a length-N vector as
N separate scalar query points — see the P=1 convenience callables below.
"""
function Distributions.Normal(gp::SOGaussianProcess, x::AbstractVector{<:Real})
    only(_safe_marginals(gp(ColVecs(reshape(x, :, 1)))))
end

"""
    Distributions.Normal(gp::SOGaussianProcess, X::AbstractVector{<:AbstractVector}) -> Vector{Normal}

Marginal predictive distributions at multiple input points. Returns the vector of
per-point marginal `Normal` distributions from the GP posterior.
"""
function Distributions.Normal(gp::SOGaussianProcess, X::AbstractVector{<:AbstractVector})
    _safe_marginals(gp(X))
end
