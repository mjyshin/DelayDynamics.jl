## Abstract type ##

"""
    DiffusionMap{T<:AbstractFloat}

Abstract supertype for diffusion map models. Concrete subtypes:
- [`FixedBwDiffusionMap`](@ref) — Coifman & Lafon (2006), fixed-bandwidth Gaussian kernel.
- [`VariableBwDiffusionMap`](@ref) — Berry & Harlim (2016), variable-bandwidth kernel.

Use `fit(DiffusionMap, X; kernel=VariableBandwidth())` (default) or
`kernel=FixedBandwidth()` for dispatch.
"""
abstract type DiffusionMap{T <: AbstractFloat} end

## Kernel spec ##

"""
    DiffusionKernel

Spec selecting the diffusion-map kernel, passed as `kernel=…` to
`fit(DiffusionMap, …)`: [`VariableBandwidth`](@ref) (default) or [`FixedBandwidth`](@ref).
"""
abstract type DiffusionKernel end

"""
    FixedBandwidth

Selects the fixed-bandwidth diffusion-map kernel (Coifman & Lafon 2006). Pass as
`kernel=FixedBandwidth()` to `fit(DiffusionMap, …)`.
"""
struct FixedBandwidth <: DiffusionKernel end

"""
    VariableBandwidth

Selects the variable-bandwidth diffusion-map kernel (Berry & Harlim 2016), the default.
Pass as `kernel=VariableBandwidth()` to `fit(DiffusionMap, …)`.
"""
struct VariableBandwidth <: DiffusionKernel end

## FixedBwDiffusionMap ##

"""
    FixedBwDiffusionMap{T<:AbstractFloat, K}

Fitted diffusion map using the fixed-bandwidth Gaussian kernel of Coifman & Lafon (2006).

# References
- Coifman & Lafon (2006) *Appl Comput Harmon Anal* 21:5–30.

# Fields
- `X`: training data matrix (`n_in × n`), retained for Nyström extension.
- `λ`: top-`n_out` non-trivial Markov eigenvalues, sorted descending ∈ (0,1).
- `Ψ`: Markov eigenvectors at training points (`n × n_out`); `ψ = D^{-1/2}ϕ`.
- `q_α`: `q_ϵ(xᵢ)^α` where `q_ϵ(xᵢ) = Σⱼ K_ϵ(xᵢ,xⱼ)`. Cached for Nyström α-normalization.
- `n_in`, `n_out`: ambient and embedding dimensions.
- `n_neighbors`: k-NN size; reused in Nyström.
- `ϵ`: Gaussian bandwidth in `K_ϵ(xᵢ,xⱼ) = exp(-‖xᵢ-xⱼ‖²/ϵ)`.
- `α`: density normalization exponent (0 = graph Laplacian, 0.5 = Fokker-Planck, 1 = Laplace-Beltrami).
- `t`: diffusion time; embedding is `[λ₁ᵗψ₁(xᵢ), …, λᵣᵗψᵣ(xᵢ)]`.
- `tree`: `KDTree(X)`, precomputed for Nyström.
"""
struct FixedBwDiffusionMap{T <: AbstractFloat, K} <: DiffusionMap{T}
    X::Matrix{T}    # n_in × n
    λ::Vector{T}    # n_out
    Ψ::Matrix{T}    # n × n_out
    q_α::Vector{T}    # n  — q_ϵ(xᵢ)^α for Nyström
    n_in::Int
    n_out::Int
    n_neighbors::Int
    ϵ::T
    α::T
    t::Int
    tree::K

    function FixedBwDiffusionMap{T}(
            X::Matrix{T},
            λ::Vector{T},
            Ψ::Matrix{T},
            q_α::Vector{T},
            n_neighbors::Int,
            ϵ::T,
            α::T,
            t::Int
    ) where {T <: AbstractFloat}
        n_in = size(X, 1)
        n = size(X, 2)
        n_out = length(λ)

        size(Ψ, 1) == n ||
            throw(DimensionMismatch("Ψ has $(size(Ψ, 1)) rows but X has $n columns"))
        size(Ψ, 2) == n_out ||
            throw(DimensionMismatch("Ψ has $(size(Ψ, 2)) columns but λ has length $n_out"))
        length(q_α) == n ||
            throw(DimensionMismatch("q_α has length $(length(q_α)) but X has $n columns"))
        n_neighbors > 0 ||
            throw(ArgumentError("n_neighbors must be positive, got $n_neighbors"))
        ϵ > zero(T) || throw(ArgumentError("ϵ must be positive, got $ϵ"))
        zero(T) ≤ α ≤ one(T) || throw(ArgumentError("α must satisfy 0 ≤ α ≤ 1, got $α"))
        t ≥ 0 || throw(ArgumentError("t must be nonneg, got $t"))

        tree = KDTree(X)
        return new{T, typeof(tree)}(X, λ, Ψ, q_α, n_in, n_out, n_neighbors, ϵ, α, t, tree)
    end
end

function FixedBwDiffusionMap(
        X::Matrix{T}, λ::Vector{T}, Ψ::Matrix{T}, q_α::Vector{T},
        n_neighbors::Int, ϵ::T, α::T, t::Int
) where {T <: AbstractFloat}
    return FixedBwDiffusionMap{T}(X, λ, Ψ, q_α, n_neighbors, ϵ, α, t)
end

## VariableBwDiffusionMap ##

"""
    VariableBwDiffusionMap{T<:AbstractFloat, K}

Fitted diffusion map using the variable-bandwidth kernel of Berry & Harlim (2016).
Implementation follows the author's MATLAB reference code (VBDM.m in Diffusion-Forecast).

# References
- Berry & Harlim (2016) *Appl Comput Harmon Anal* 40:68–96.
- Berry, Giannakis & Harlim (2015) *Phys Rev E* 91:032915 — BGH bandwidth selection.

# Fields
- `X`: training data (`n_in × n`).
- `λ`: top-`n_out` non-trivial eigenvalues of L̂, sorted descending. These lie in `(-1,1)`
  for a typical `n_out` (small compared to `n`). L̂'s full spectrum can go below `-1` if
  `n_out` is close to `n`.
- `Ψ`: eigenvectors of L̂ at training points (`n × n_out`), normalized so that
  `(1/n)Σᵢ Ψⱼ(xᵢ)² · q(xᵢ)^(c₁-1) = 1` (a `q^(c₁-1)`-weighted L²  norm, Berry, Giannakis &
  Harlim 2015, Appendix A). At the default `α=-d/4` (`c₁=1`) this weight is uniform to
  `O(ϵ)` and the normalization reduces to plain L²; for other `α` (e.g. the
  Laplace-Beltrami choice `α=1/2-d/4`, `c₁=0`) the weighting is required for `Ψ` to be
  orthonormal with respect to the sampling/invariant measure.
- `ρ0`: pilot bandwidths `ρ₀(xᵢ)`. Stored for Nyström pilot density computation.
- `ρ`: normalized bandwidth function `ρ(xᵢ) = q₀(xᵢ)^β / mean(q₀^β)`.
- `q0`: pilot density `q₀(xᵢ)` at training points. Retained for diagnostics; not read by
  `predict`, which recomputes an analogous quantity for new points from `ρ0`/`ϵ0`/`d`.
- `q_α`: `q(xᵢ)^α` where `q(xᵢ) = Σⱼ K^S(xᵢ,xⱼ)/ρ(xᵢ)^d`. Cached for Nyström α-normalization.
- `ρ_mean`: `mean(q₀^β)` before normalization; used to normalize `ρ(x̃)` for new points.
- `ϵ0`: pilot bandwidth (from pre-kernel BGH); used in Nyström pilot density computation.
- `d`: intrinsic dimension (estimated by BGH or user-supplied).
- `n_in`, `n_out`: ambient and embedding dimensions.
- `n_neighbors`: k-NN size for main kernel; reused in Nyström.
- `k0`: k-NN size for pilot bandwidth (default 8).
- `ϵ`: main kernel bandwidth.
- `α`: density normalization exponent.
- `β`: density estimation exponent; `ρ(xᵢ) ∝ q₀(xᵢ)^β`.
- `t`: diffusion time.
- `tree`: `KDTree(X)`, precomputed for Nyström.
"""
struct VariableBwDiffusionMap{T <: AbstractFloat, K} <: DiffusionMap{T}
    X::Matrix{T}    # n_in × n
    λ::Vector{T}    # n_out
    Ψ::Matrix{T}    # n × n_out
    ρ0::Vector{T}    # n  — pilot bandwidths
    ρ::Vector{T}    # n  — normalized bandwidth function
    q0::Vector{T}    # n  — pilot density
    q_α::Vector{T}    # n  — main density q(xᵢ)^α
    ρ_mean::T            # mean(q0^β) before normalization
    ϵ0::T            # pilot bandwidth (pre-kernel BGH)
    d::T
    n_in::Int
    n_out::Int
    n_neighbors::Int
    k0::Int
    ϵ::T
    α::T
    β::T
    t::Int
    tree::K

    function VariableBwDiffusionMap{T}(
            X::Matrix{T},
            λ::Vector{T},
            Ψ::Matrix{T},
            ρ0::Vector{T},
            ρ::Vector{T},
            q0::Vector{T},
            q_α::Vector{T},
            ρ_mean::T,
            ϵ0::T,
            d::T,
            n_neighbors::Int,
            k0::Int,
            ϵ::T,
            α::T,
            β::T,
            t::Int
    ) where {T <: AbstractFloat}
        n_in = size(X, 1)
        n = size(X, 2)
        n_out = length(λ)

        size(Ψ, 1) == n ||
            throw(DimensionMismatch("Ψ has $(size(Ψ, 1)) rows but X has $n columns"))
        size(Ψ, 2) == n_out ||
            throw(DimensionMismatch("Ψ has $(size(Ψ, 2)) columns but λ has length $n_out"))
        length(ρ0) == n ||
            throw(DimensionMismatch("ρ0 has length $(length(ρ0)) but X has $n columns"))
        length(ρ) == n ||
            throw(DimensionMismatch("ρ has length $(length(ρ)) but X has $n columns"))
        length(q0) == n ||
            throw(DimensionMismatch("q0 has length $(length(q0)) but X has $n columns"))
        length(q_α) == n ||
            throw(DimensionMismatch("q_α has length $(length(q_α)) but X has $n columns"))
        d > zero(T) || throw(ArgumentError("d must be positive, got $d"))
        n_neighbors > 0 ||
            throw(ArgumentError("n_neighbors must be positive, got $n_neighbors"))
        k0 > 1 || throw(ArgumentError("k0 must be > 1, got $k0"))
        ϵ0 > zero(T) || throw(ArgumentError("ϵ0 must be positive, got $ϵ0"))
        ϵ > zero(T) || throw(ArgumentError("ϵ must be positive, got $ϵ"))
        t ≥ 0 || throw(ArgumentError("t must be nonneg, got $t"))

        tree = KDTree(X)
        return new{T, typeof(tree)}(
            X, λ, Ψ, ρ0, ρ, q0, q_α, ρ_mean, ϵ0, d,
            n_in, n_out, n_neighbors, k0, ϵ, α, β, t, tree
        )
    end
end

function VariableBwDiffusionMap(
        X::Matrix{T}, λ::Vector{T}, Ψ::Matrix{T},
        ρ0::Vector{T}, ρ::Vector{T}, q0::Vector{T}, q_α::Vector{T},
        ρ_mean::T, ϵ0::T, d::T,
        n_neighbors::Int, k0::Int, ϵ::T, α::T, β::T, t::Int
) where {T <: AbstractFloat}
    return VariableBwDiffusionMap{T}(
        X, λ, Ψ, ρ0, ρ, q0, q_α, ρ_mean, ϵ0, d, n_neighbors, k0, ϵ, α, β, t)
end

## Query interface ##

indim(m::DiffusionMap) = m.n_in
outdim(m::DiffusionMap) = m.n_out
Base.eltype(::DiffusionMap{T}) where {T} = T
Base.size(m::DiffusionMap) = (m.n_in, m.n_out)
Base.size(m::DiffusionMap, i::Int) = size(m)[i]

function Base.show(io::IO, m::FixedBwDiffusionMap{T}) where {T}
    n = size(m.X, 2)
    return print(
        io, "FixedBwDiffusionMap{$T} $(m.n_in) → $(m.n_out)  ",
        "(n=$n, ϵ=$(round(m.ϵ; sigdigits = 3)), α=$(m.α), t=$(m.t))"
    )
end

function Base.show(io::IO, m::VariableBwDiffusionMap{T}) where {T}
    n = size(m.X, 2)
    return print(
        io, "VariableBwDiffusionMap{$T} $(m.n_in) → $(m.n_out)  ",
        "(n=$n, ϵ=$(round(m.ϵ; sigdigits = 3)), α=$(m.α), β=$(m.β), ",
        "d=$(round(m.d; sigdigits = 3)), t=$(m.t))"
    )
end
