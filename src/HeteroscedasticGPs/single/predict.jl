## Single-output callable dispatch ##

# `marginals` with the variance floored at 0 against roundoff where the noise clamps to 0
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
_point_dists(gp::_SingleOutputGP, X::AbstractMatrix) = _safe_marginals(gp(ColVecs(X)))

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
    (gp::Union{HomoscedasticGP, HeteroscedasticGP})(x::AbstractVector{<:Real}) -> Normal

Evaluate the predictive distribution at a single input point `x`, returning a
`Distributions.Normal(μ, σ)`. Enables `mean(gp(x))`, `var(gp(x))`, `rand(gp(x))`.
"""
function (gp::_SingleOutputGP)(x::AbstractVector{<:Real})
    first(_safe_marginals(gp(ColVecs(reshape(x, :, 1)))))
end

"""
    (gp::Union{HomoscedasticGP, HeteroscedasticGP})(X::AbstractMatrix{<:Real}) -> FiniteGP

Convenience overload for raw column-major matrices. Emits a warning and delegates
to `gp(ColVecs(X))`. Prefer `gp(ColVecs(X))` or `gp(RowVecs(X))` to suppress.
"""
function (gp::_SingleOutputGP)(X::AbstractMatrix{<:Real})
    @warn "Passing a raw `AbstractMatrix` to a single-output GP is ambiguous. " *
          "Use `gp(ColVecs(X))` for column-major or `gp(RowVecs(X))` for row-major " *
          "inputs to suppress this warning."
    return gp(ColVecs(X))
end

## P=1 callables: `gp(0.5)` → Normal, `gp([0.5, 1.0])` → FiniteGP ##

const _SingleOutputGP1{T} = Union{HomoscedasticGP{T, 1}, HeteroscedasticGP{T, 1}}

function (gp::_SingleOutputGP1)(x::Real)
    first(_safe_marginals(gp(ColVecs(reshape([float(x)], 1, 1)))))
end
(gp::_SingleOutputGP1)(X::AbstractVector{<:Real}) = gp(ColVecs(reshape(float.(X), 1, :)))

## Normal constructors on GPs ##

"""
    Distributions.Normal(gp::Union{HomoscedasticGP, HeteroscedasticGP}, x::AbstractVector{<:Real}) -> Normal

Marginal predictive distribution at a single input `x`. Always treats `x` as one
point. This differs from `gp(x)`: for P=1 GPs, `gp(x)` treats a length-N vector as
N separate scalar query points — see the P=1 convenience callables below.
"""
function Distributions.Normal(gp::_SingleOutputGP, x::AbstractVector{<:Real})
    only(_safe_marginals(gp(ColVecs(reshape(x, :, 1)))))
end

"""
    Distributions.Normal(gp::Union{HomoscedasticGP, HeteroscedasticGP}, X::AbstractVector{<:AbstractVector}) -> Vector{Normal}

Marginal predictive distributions at multiple input points. Returns the vector of
per-point marginal `Normal` distributions from the GP posterior.
"""
function Distributions.Normal(gp::_SingleOutputGP, X::AbstractVector{<:AbstractVector})
    _safe_marginals(gp(X))
end
