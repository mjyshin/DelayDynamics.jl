## Bandwidth specs ##

"""
    AbstractBandwidth

Supertype of the kernel specs passed as `bandwidth` to [`DiffusionMap`](@ref):
[`VariableBandwidth`](@ref) (default) or [`FixedBandwidth`](@ref).
"""
abstract type AbstractBandwidth end

"""
    FixedBandwidth(; epsilon=nothing)

The fixed-bandwidth Gaussian kernel `exp(-‖xᵢ-xⱼ‖²/epsilon)` of Coifman & Lafon [1].
`epsilon = nothing` uses the median squared k-NN distance, so that the kernel is `e⁻¹` at
the median neighbor distance.
The default `alpha` of a [`DiffusionMap`](@ref) with this kernel is `0.5`, and `alpha` must
be in `[0, 1]`.

[1] - R. R. Coifman and S. Lafon. "Diffusion maps". Applied and Computational Harmonic
Analysis 21 (2006), 5–30.
"""
struct FixedBandwidth <: AbstractBandwidth
    epsilon::Union{Nothing, Float64}
    function FixedBandwidth(epsilon::Union{Nothing, Real})
        _check_positive(:epsilon, epsilon)
        new(_float(epsilon))
    end
end
FixedBandwidth(; epsilon::Union{Nothing, Real} = nothing) = FixedBandwidth(epsilon)

"""
    VariableBandwidth(; k0=8, beta=-0.5, d=nothing, epsilon=nothing)

The variable-bandwidth kernel of Berry & Harlim [1], following the author's reference code
`VBDM.m` (github.com/tyrusberry/Diffusion-Forecast). The bandwidths `epsilon` and `ϵ₀` come
from the bandwidth sweep of [2], Appendix A, unless given.

- `k0::Int`: k-NN count for the pilot bandwidth `ρ₀`; [1] and [2] use 8 throughout.
- `beta::Float64`: bandwidth exponent, `ρ ∝ q₀^beta`; [1] fixes `-1/2` in every example.
- `d`: intrinsic dimension. `nothing` uses the BGH estimate, which is biased low: the sweep
  sums over the k-NN pairs only (measured 3-24 % low at `n_neighbors = ⌈√n⌉`).
- `epsilon`: main-kernel bandwidth. `nothing` selects it from the data.

The default `alpha` of a [`DiffusionMap`](@ref) with this kernel is `-d/4`, the
gradient-flow operator of [1] §2 (`c₁ = 1`); `alpha = 1/2 - d/4` gives Laplace-Beltrami. The
operator depends on `alpha`, `beta` and `d` through `c₁ = 2 - 2alpha + (d+2)beta` ([1]
Eq. 8). `t` counts steps of the generator matrix `1 + εL`, so one step is diffusion time
`epsilon`; use `λ^(τ/epsilon)` for time `τ`.

!!! warning
    `fit` warns but proceeds when [1] Corollary 1's conditions (`beta < 0`, `c₂ < 0`,
    `c₁ ≥ 0`) fail. Points with `≥ k0-1` exact duplicates among their neighbours get
    `ρ₀ = 0`; `fit` floors these to the smallest nonzero `ρ₀` and warns. The error bound of
    [1] does not hold at those points, and the estimate degrades as their fraction grows.

[1] - T. Berry and J. Harlim. "Variable bandwidth diffusion kernels". Applied and
Computational Harmonic Analysis 40 (2016), 68–96.

[2] - T. Berry, D. Giannakis and J. Harlim. "Nonparametric forecasting of low-dimensional
dynamical systems". Physical Review E 91 (2015), 032915.
"""
struct VariableBandwidth <: AbstractBandwidth
    k0::Int
    beta::Float64
    d::Union{Nothing, Float64}
    epsilon::Union{Nothing, Float64}
    function VariableBandwidth(k0::Integer, beta::Real, d::Union{Nothing, Real},
            epsilon::Union{Nothing, Real})
        k0 > 1 || throw(ArgumentError("k0 must be > 1, got $k0"))
        isfinite(beta) || throw(ArgumentError("beta must be finite, got $beta"))
        _check_positive(:d, d)
        _check_positive(:epsilon, epsilon)
        new(Int(k0), Float64(beta), _float(d), _float(epsilon))
    end
end
function VariableBandwidth(; k0::Integer = 8, beta::Real = -0.5,
        d::Union{Nothing, Real} = nothing, epsilon::Union{Nothing, Real} = nothing)
    VariableBandwidth(k0, beta, d, epsilon)
end

_float(::Nothing) = nothing
_float(x::Real) = Float64(x)
_check_positive(_, ::Nothing) = nothing
function _check_positive(name, x::Real)
    x > 0 || throw(ArgumentError("$name must be positive, got $x"))
    return nothing
end

## Spec ##

"""
    DiffusionMap(; n_components=2, bandwidth=VariableBandwidth(), alpha=nothing, t=1,
                 n_neighbors=nothing, maxiter=1000, tol=1e-10, sigma=nothing)

A diffusion map: the spec that `fit(DiffusionMap(; …), X)` fits to the `n_in × n` data
matrix `X`, returning a [`DiffusionMapModel`](@ref).

- `n_components::Int`: number of non-trivial eigenvectors to keep.
- `bandwidth::AbstractBandwidth`: the kernel, [`VariableBandwidth`](@ref) or
  [`FixedBandwidth`](@ref).
- `alpha`: density-normalization exponent. `nothing` uses the kernel's default (`0.5` for
  `FixedBandwidth`, `-d/4` for `VariableBandwidth`).
- `t::Int`: diffusion steps; the embedding is `λᵗ Ψ`.
- `n_neighbors`: k-NN size, excluding self (`VBDM.m`'s `k` includes it). `nothing` uses
  `ceil(Int, √n)`.
- `maxiter`, `tol`, `sigma`: ARPACK settings; see [`spectral_decomp`](@ref).
"""
struct DiffusionMap{B <: AbstractBandwidth}
    n_components::Int
    bandwidth::B
    alpha::Union{Nothing, Float64}
    t::Int
    n_neighbors::Union{Nothing, Int}
    maxiter::Int
    tol::Float64
    sigma::Union{Nothing, Float64}
    function DiffusionMap(n_components::Integer, bandwidth::B, alpha::Union{Nothing, Real},
            t::Integer, n_neighbors::Union{Nothing, Integer}, maxiter::Integer, tol::Real,
            sigma::Union{Nothing, Real}) where {B <: AbstractBandwidth}
        n_components > 0 ||
            throw(ArgumentError("n_components must be positive, got $n_components"))
        _check_alpha(bandwidth, alpha)
        t ≥ 0 || throw(ArgumentError("t must be nonneg, got $t"))
        _check_positive(:n_neighbors, n_neighbors)
        _check_positive(:maxiter, maxiter)
        _check_positive(:tol, tol)
        isnothing(sigma) || isfinite(sigma) ||
            throw(ArgumentError("sigma must be finite, got $sigma"))
        new{B}(Int(n_components), bandwidth, _float(alpha), Int(t),
            isnothing(n_neighbors) ? nothing : Int(n_neighbors), Int(maxiter),
            Float64(tol), _float(sigma))
    end
end
function DiffusionMap(; n_components::Integer = 2,
        bandwidth::AbstractBandwidth = VariableBandwidth(),
        alpha::Union{Nothing, Real} = nothing, t::Integer = 1,
        n_neighbors::Union{Nothing, Integer} = nothing, maxiter::Integer = 1000,
        tol::Real = 1e-10, sigma::Union{Nothing, Real} = nothing)
    DiffusionMap(n_components, bandwidth, alpha, t, n_neighbors, maxiter, tol, sigma)
end

_check_alpha(::AbstractBandwidth, ::Nothing) = nothing
function _check_alpha(::FixedBandwidth, alpha::Real)
    0 ≤ alpha ≤ 1 ||
        throw(ArgumentError("this package restricts alpha to 0 ≤ alpha ≤ 1, got $alpha"))
    return nothing
end
function _check_alpha(::VariableBandwidth, alpha::Real)
    isfinite(alpha) || throw(ArgumentError("alpha must be finite, got $alpha"))
    return nothing
end

# The resolved spec: every `nothing` replaced by the value `fit` used.
function _resolve(dm::DiffusionMap, bandwidth, alpha, n_neighbors)
    DiffusionMap(dm.n_components, bandwidth, alpha, dm.t, n_neighbors, dm.maxiter, dm.tol,
        dm.sigma)
end

## Fitted model ##

"""
    DiffusionMapModel{T<:AbstractFloat, B<:AbstractBandwidth}

A fitted diffusion map, returned by `fit(DiffusionMap(; …), X)`. Use [`predict`](@ref),
`size`, `eigvals` and `eigvecs`.

- `predict(model)`: the training embedding, `n_components × n`.
- `predict(model, X_new)`: the Nyström extension to new points.
- `size(model)`: `(n_in, n_components)`.
- `eigvals(model)`: the eigenvalues `λ`, descending; the trivial eigenvalue 1 is dropped.
  Markov eigenvalues for `FixedBandwidth`, eigenvalues `1 + εμ` of `L̂` for
  `VariableBandwidth`.
- `eigvecs(model)`: the eigenvectors `Ψ` at the training points (`n × n_components`),
  normalized to `(1/n)Σᵢ Ψⱼ(xᵢ)²wᵢ = 1` with `w` the unit-mean invariant-measure weight
  (`d(xᵢ)` of Coifman & Lafon Appendix A, `P(xᵢ) ∝ q^(c₁-1)` of `VBDM.m:134`).
- `model.method`: the [`DiffusionMap`](@ref) spec with every default resolved (`alpha`,
  `n_neighbors`, and the kernel's `epsilon` and `d`). `fit(model.method, X)` fits the same
  kernel again.
"""
struct DiffusionMapModel{T <: AbstractFloat, B <: AbstractBandwidth, P, K}
    method::DiffusionMap{B}
    λ::Vector{T}
    Ψ::Matrix{T}
    q_α::Vector{T}        # q(xᵢ)^alpha, the kernel density raised to alpha
    pilot::P              # nothing (fixed); (; ρ0, ρ, ρ_mean, ϵ0) (variable)
    tree::K               # KDTree over the training data
end

## Query interface ##

LinearAlgebra.eigvals(model::DiffusionMapModel) = model.λ
LinearAlgebra.eigvecs(model::DiffusionMapModel) = model.Ψ
Base.size(model::DiffusionMapModel) = (length(first(model.tree.data)), length(model.λ))
Base.size(model::DiffusionMapModel, i::Int) = size(model)[i]

_show_bandwidth(::FixedBandwidth) = "FixedBandwidth"
function _show_bandwidth(bw::VariableBandwidth)
    "VariableBandwidth, beta=$(bw.beta), d=$(round(bw.d; sigdigits = 3))"
end

function Base.show(io::IO, model::DiffusionMapModel{T}) where {T}
    m = model.method
    n_in, n_out = size(model)
    print(io, "DiffusionMapModel{$T} $n_in → $n_out  ",
        "(n=$(length(model.q_α)), $(_show_bandwidth(m.bandwidth)), ",
        "epsilon=$(round(m.bandwidth.epsilon; sigdigits = 3)), alpha=$(m.alpha), t=$(m.t))")
end
