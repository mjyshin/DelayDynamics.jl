## Bandwidth specs ##

"""
    AbstractBandwidth

Supertype of the kernel-bandwidth specs passed as `bandwidth=…` to
`fit(DiffusionMap, …)`:
[`VariableBandwidth`](@ref) (default) or [`FixedBandwidth`](@ref).
"""
abstract type AbstractBandwidth end

"""
    FixedBandwidth()

Select the fixed-bandwidth Gaussian kernel `exp(-‖xᵢ-xⱼ‖²/epsilon)` of Coifman & Lafon [1].
`epsilon = nothing` uses the median heuristic of [`_bw_median_fixed`](@ref), and
`alpha = nothing` uses `0.5`; this package restricts `alpha` to `[0, 1]`.

[1] - R. R. Coifman and S. Lafon. "Diffusion maps". Applied and Computational Harmonic
Analysis 21 (2006), 5–30.
"""
struct FixedBandwidth <: AbstractBandwidth end

"""
    VariableBandwidth(; k0=8, beta=-0.5, d=nothing)

Select the variable-bandwidth kernel of Berry & Harlim [1], following the author's
reference code `VBDM.m` (github.com/tyrusberry/Diffusion-Forecast). Bandwidths `epsilon`
and `ϵ₀` come from the BGH sweep [2] of [`select_bandwidth_bgh`](@ref) unless given.

- `k0::Int`: k-NN count for the pilot bandwidth `ρ₀`; [1] and [2] use 8 throughout.
- `beta::Float64`: bandwidth exponent, `ρ ∝ q₀^beta`; [1] fixes `-1/2` in every example.
- `d`: intrinsic dimension. `nothing` uses the BGH estimate, which is biased low (see
  [`select_bandwidth_bgh`](@ref)). A fitted model stores the resolved value.

`alpha = nothing` uses `-d/4`, the gradient-flow operator of [1] §2 (`c₁ = 1`);
`alpha = 1/2 - d/4` gives Laplace-Beltrami. The operator depends on `alpha`, `beta` and
`d` through `c₁ = 2 - 2alpha + (d+2)beta` ([1] Eq. 8). `t` counts steps of the generator
matrix `1 + εL`, so one step is diffusion time `epsilon`; use `λ^(τ/epsilon)` for time `τ`.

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
struct VariableBandwidth{D <: Union{Nothing, Real}} <: AbstractBandwidth
    k0::Int
    beta::Float64
    d::D
end
function VariableBandwidth(;
        k0::Integer = 8, beta::Real = -0.5, d::Union{Nothing, Real} = nothing)
    VariableBandwidth(Int(k0), Float64(beta), d)
end

## Fitted model ##

"""
    DiffusionMap{T<:AbstractFloat, B<:AbstractBandwidth, S, K}

Fitted diffusion map, returned by `fit(DiffusionMap, X, n_components; bandwidth)`.

# Fields
- `X`: training data (`n_in × n`), kept for the Nyström extension.
- `λ`: top-`n_out` non-trivial eigenvalues, descending; the trivial eigenvalue 1 is dropped.
  Markov eigenvalues for `FixedBandwidth`, eigenvalues `1 + εμ` of `L̂` for `VariableBandwidth`.
- `Ψ`: eigenvectors at the training points (`n × n_out`), normalized to
  `(1/n)Σᵢ Ψⱼ(xᵢ)²wᵢ = 1` with `w` the unit-mean invariant-measure weight (`d(xᵢ)` of
  Coifman & Lafon Appendix A, `P(xᵢ) ∝ q^(c₁-1)` of `VBDM.m:134`).
- `q_α`: `q(xᵢ)^alpha`, the kernel density raised to `alpha`, for the Nyström extension.
- `n_in`, `n_out`, `n_neighbors`: ambient and embedding dimensions, k-NN size.
- `epsilon`, `alpha`, `t`: main-kernel bandwidth, density exponent, diffusion steps.
- `bandwidth`: the spec, with `d` resolved for `VariableBandwidth`.
- `state`: `nothing` for `FixedBandwidth`; for `VariableBandwidth` a `NamedTuple` of the
  pilot bandwidths `ρ0`, normalized bandwidths `ρ`, pilot density `q0` (with its
  `(2πϵ₀)^{-d/2}` prefactor, diagnostic only), `ρ_mean = mean(q₀^beta)` before
  normalization (no prefactor), and the pilot bandwidth `ϵ0`.
- `tree`: `KDTree(X)` for the Nyström extension.
"""
struct DiffusionMap{T <: AbstractFloat, B <: AbstractBandwidth, S, K}
    X::Matrix{T}
    λ::Vector{T}
    Ψ::Matrix{T}
    q_α::Vector{T}
    n_in::Int
    n_out::Int
    n_neighbors::Int
    epsilon::T
    alpha::T
    t::Int
    bandwidth::B
    state::S
    tree::K

    function DiffusionMap(
            X::Matrix{T}, λ::Vector{T}, Ψ::Matrix{T}, q_α::Vector{T},
            n_neighbors::Int, epsilon::T, alpha::T, t::Int,
            bandwidth::AbstractBandwidth, state, tree = KDTree(X)
    ) where {T <: AbstractFloat}
        n_in, n = size(X)
        n_out = length(λ)
        size(Ψ, 1) == n ||
            throw(DimensionMismatch("Ψ has $(size(Ψ, 1)) rows but X has $n columns"))
        size(Ψ, 2) == n_out ||
            throw(DimensionMismatch("Ψ has $(size(Ψ, 2)) columns but λ has length $n_out"))
        length(q_α) == n ||
            throw(DimensionMismatch("q_α has length $(length(q_α)) but X has $n columns"))
        n_neighbors > 0 ||
            throw(ArgumentError("n_neighbors must be positive, got $n_neighbors"))
        epsilon > zero(T) || throw(ArgumentError("epsilon must be positive, got $epsilon"))
        t ≥ 0 || throw(ArgumentError("t must be nonneg, got $t"))
        _check_state(bandwidth, state, n, alpha)
        return new{T, typeof(bandwidth), typeof(state), typeof(tree)}(
            X, λ, Ψ, q_α, n_in, n_out, n_neighbors, epsilon, alpha, t, bandwidth, state, tree)
    end
end

# Bounds duplicated in `_fit`; the constructor is public and validates on its own.
function _check_state(::FixedBandwidth, state, _, alpha)
    state === nothing || throw(ArgumentError("FixedBandwidth carries no state"))
    zero(alpha) ≤ alpha ≤ one(alpha) ||
        throw(ArgumentError("this package restricts alpha to 0 ≤ alpha ≤ 1, got $alpha"))
end

function _check_state(bw::VariableBandwidth, state, n, _)
    for name in (:ρ0, :ρ, :q0)
        len = length(getfield(state, name))
        len == n ||
            throw(DimensionMismatch("$name has length $len but X has $n columns"))
    end
    bw.d isa Real && bw.d > 0 || throw(ArgumentError("d must be positive, got $(bw.d)"))
    bw.k0 > 1 || throw(ArgumentError("k0 must be > 1, got $(bw.k0)"))
    state.ϵ0 > 0 || throw(ArgumentError("ϵ0 must be positive, got $(state.ϵ0)"))
end

## Query interface ##

indim(model::DiffusionMap) = model.n_in
outdim(model::DiffusionMap) = model.n_out
Base.eltype(::DiffusionMap{T}) where {T} = T
Base.size(model::DiffusionMap) = (model.n_in, model.n_out)
Base.size(model::DiffusionMap, i::Int) = size(model)[i]

_show_bandwidth(::FixedBandwidth) = "FixedBandwidth"
function _show_bandwidth(bw::VariableBandwidth)
    "VariableBandwidth, beta=$(bw.beta), d=$(round(bw.d; sigdigits = 3))"
end

function Base.show(io::IO, model::DiffusionMap{T}) where {T}
    print(io, "DiffusionMap{$T} $(model.n_in) → $(model.n_out)  ",
        "(n=$(size(model.X, 2)), $(_show_bandwidth(model.bandwidth)), ",
        "epsilon=$(round(model.epsilon; sigdigits = 3)), alpha=$(model.alpha), t=$(model.t))")
end
