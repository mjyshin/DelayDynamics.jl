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
- `λ`: top-`n_out` non-trivial Markov eigenvalues, sorted descending. `A` is similar to a
  row-stochastic matrix, so `spec(A) ⊆ [-1, 1]` with the trivial eigenvalue **exactly** 1
  (dropped). The top `n_out` are typically in `(0,1)`, but nothing guarantees it — deep in
  the spectrum they go negative.
- `Ψ`: Markov eigenvectors at training points (`n × n_out`); `ψ = D^{-1/2}ϕ`, normalized so
  that `(1/n)Σᵢ Ψⱼ(xᵢ)²·d(xᵢ)/mean(d) = 1` — the `d`-weighted (invariant-measure) L² norm
  of Coifman & Lafon Appendix A, which is the normalization under which Proposition 1's
  `‖Ψₜ(x)-Ψₜ(y)‖ = Dₜ(x,y)` isometry holds. The `(1/n)Σ` Monte-Carlo convention matches
  `VariableBwDiffusionMap`, so the two kernels return embeddings on the same scale.
- `q_α`: `q_ϵ(xᵢ)^alpha` where `q_ϵ(xᵢ) = Σⱼ K_ϵ(xᵢ,xⱼ)`. Cached for Nyström alpha-normalization.
- `n_in`, `n_out`: ambient and embedding dimensions.
- `n_neighbors`: k-NN size; reused in Nyström.
- `epsilon`: Gaussian bandwidth in `K_ϵ(xᵢ,xⱼ) = exp(-‖xᵢ-xⱼ‖²/epsilon)`.
- `alpha`: density normalization exponent (0 = graph Laplacian, 0.5 = Fokker-Planck, 1 = Laplace-Beltrami).
- `t`: diffusion time; embedding is `[λ₁ᵗψ₁(xᵢ), …, λᵣᵗψᵣ(xᵢ)]`. These are genuine Markov
  eigenvalues, so `t` is exactly Coifman & Lafon §2.2's number of diffusion steps —
  unlike `VariableBwDiffusionMap`'s `t`, which counts generator-matrix steps.
- `tree`: `KDTree(X)`, precomputed for Nyström.
"""
struct FixedBwDiffusionMap{T <: AbstractFloat, K} <: DiffusionMap{T}
    X::Matrix{T}    # n_in × n
    λ::Vector{T}    # n_out
    Ψ::Matrix{T}    # n × n_out
    q_α::Vector{T}    # n  — q_ϵ(xᵢ)^alpha for Nyström
    n_in::Int
    n_out::Int
    n_neighbors::Int
    epsilon::T
    alpha::T
    t::Int
    tree::K

    function FixedBwDiffusionMap{T}(
            X::Matrix{T},
            λ::Vector{T},
            Ψ::Matrix{T},
            q_α::Vector{T},
            n_neighbors::Int,
            epsilon::T,
            alpha::T,
            t::Int,
            tree = KDTree(X)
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
        epsilon > zero(T) || throw(ArgumentError("epsilon must be positive, got $epsilon"))
        # A package restriction, not a theorem — Coifman & Lafon §3.1 says only
        # "Fix alpha ∈ R". Duplicated in `fit`; the duplication is deliberate (this
        # constructor is a public entry point and must validate on its own). Keep in sync.
        zero(T) ≤ alpha ≤ one(T) ||
            throw(ArgumentError("this package restricts alpha to 0 ≤ alpha ≤ 1, got $alpha"))
        t ≥ 0 || throw(ArgumentError("t must be nonneg, got $t"))

        return new{T, typeof(tree)}(
            X, λ, Ψ, q_α, n_in, n_out, n_neighbors, epsilon, alpha, t, tree)
    end
end

# Not removable boilerplate: the type carries two parameters `{T,K}` while the inner
# constructor is `{T}`-only, so this forwarder is what lets callers write
# `FixedBwDiffusionMap(X, λ, …)` without spelling out `K`.
function FixedBwDiffusionMap(
        X::Matrix{T}, λ::Vector{T}, Ψ::Matrix{T}, q_α::Vector{T},
        n_neighbors::Int, epsilon::T, alpha::T, t::Int, tree = KDTree(X)
) where {T <: AbstractFloat}
    return FixedBwDiffusionMap{T}(X, λ, Ψ, q_α, n_neighbors, epsilon, alpha, t, tree)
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
  `(1/n)Σᵢ Ψⱼ(xᵢ)²·wᵢ = 1` where `w ∝ q(xᵢ)^(c₁-1)`, rescaled to unit mean (`VBDM.m:134`).
  This is the `q^(c₁-1)`-weighted L² norm of Berry, Giannakis & Harlim 2015, Appendix A;
  the identity holds exactly as written, i.e. only up to the `mean(q^(c₁-1))` factor that
  the rescaling absorbs — the absolute scale of `q` is arbitrary anyway, since it is an
  unnormalized kernel density estimate. At the default `alpha=-d/4` (`c₁=1`) the weight is
  uniform to `O(epsilon)` and the normalization reduces to plain L²; for other `alpha` (e.g. the
  Laplace-Beltrami choice `alpha=1/2-d/4`, `c₁=0`) the weighting is required for `Ψ` to be
  orthonormal with respect to the sampling/invariant measure. Caveat at `c₁=0`: the weight
  is then `q⁻¹`, so on a non-compact manifold the per-column normalizing constant is
  dominated by the most sparsely sampled points and is a high-variance quantity. It is
  still only a per-column scalar, so the embedding's *shape* is unaffected.
- `ρ0`: pilot bandwidths `ρ₀(xᵢ)`. Stored for Nyström pilot density computation.
- `ρ`: normalized bandwidth function `ρ(xᵢ) = q₀(xᵢ)^beta / mean(q₀^beta)`.
- `q0`: pilot density `q₀(xᵢ)` at training points, including the calibrating
  `(2πϵ₀)^{-d/2}` prefactor. Retained for diagnostics; not read by `predict`, which
  recomputes an analogous quantity for new points from `ρ0`/`ϵ0`/`d`. The prefactor is
  applied only here, in `Float64`, because it cancels out of everything load-bearing and
  overflows `Float32` for small `ϵ₀` with moderate `d`.
- `q_α`: `q(xᵢ)^alpha` where `q(xᵢ) = Σⱼ K^S(xᵢ,xⱼ)/ρ(xᵢ)^d`. Cached for Nyström alpha-normalization.
- `ρ_mean`: `mean(q₀^beta)` before normalization, computed from the **un-prefactored** `q₀`
  (the prefactor cancels); used to normalize `ρ(x̃)` for new points, where `predict` omits
  the prefactor to match.
- `ϵ0`: pilot bandwidth (from pre-kernel BGH); used in Nyström pilot density computation.
- `d`: intrinsic dimension (estimated by BGH or user-supplied).
- `n_in`, `n_out`: ambient and embedding dimensions.
- `n_neighbors`: k-NN size for main kernel; reused in Nyström.
- `k0`: k-NN size for pilot bandwidth (default 8).
- `epsilon`: main kernel bandwidth.
- `alpha`: density normalization exponent.
- `beta`: density estimation exponent; `ρ(xᵢ) ∝ q₀(xᵢ)^beta`.
- `t`: number of steps of the discrete generator matrix `1 + εL`. Because `λ = 1 + εμ ≈ 1`,
  one step is diffusion time `ε` (typically `O(10⁻³)`), so `t` is near-inert unless it is
  `O(1/ε)`; use `λ^(τ/ε)` for diffusion time `τ`. `t::Int` also keeps `λ^t` real for the
  negative eigenvalues `L̂` admits.
- `tree`: `KDTree(X)`, precomputed for Nyström.
"""
struct VariableBwDiffusionMap{T <: AbstractFloat, K} <: DiffusionMap{T}
    X::Matrix{T}    # n_in × n
    λ::Vector{T}    # n_out
    Ψ::Matrix{T}    # n × n_out
    ρ0::Vector{T}    # n  — pilot bandwidths
    ρ::Vector{T}    # n  — normalized bandwidth function
    q0::Vector{T}    # n  — pilot density
    q_α::Vector{T}    # n  — main density q(xᵢ)^alpha
    ρ_mean::T            # mean(q0^beta) before normalization
    ϵ0::T            # pilot bandwidth (pre-kernel BGH)
    d::T
    n_in::Int
    n_out::Int
    n_neighbors::Int
    k0::Int
    epsilon::T
    alpha::T
    beta::T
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
            epsilon::T,
            alpha::T,
            beta::T,
            t::Int,
            tree = KDTree(X)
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
        epsilon > zero(T) || throw(ArgumentError("epsilon must be positive, got $epsilon"))
        # These bounds are duplicated in `fit`; the duplication is deliberate (this
        # constructor is a public entry point and must validate on its own). Keep in sync.
        t ≥ 0 || throw(ArgumentError("t must be nonneg, got $t"))

        return new{T, typeof(tree)}(
            X, λ, Ψ, ρ0, ρ, q0, q_α, ρ_mean, ϵ0, d,
            n_in, n_out, n_neighbors, k0, epsilon, alpha, beta, t, tree
        )
    end
end

# Not removable boilerplate — see the `FixedBwDiffusionMap` forwarder above.
function VariableBwDiffusionMap(
        X::Matrix{T}, λ::Vector{T}, Ψ::Matrix{T},
        ρ0::Vector{T}, ρ::Vector{T}, q0::Vector{T}, q_α::Vector{T},
        ρ_mean::T, ϵ0::T, d::T,
        n_neighbors::Int, k0::Int, epsilon::T, alpha::T, beta::T, t::Int,
        tree = KDTree(X)
) where {T <: AbstractFloat}
    return VariableBwDiffusionMap{T}(
        X, λ, Ψ, ρ0, ρ, q0, q_α, ρ_mean, ϵ0, d,
        n_neighbors, k0, epsilon, alpha, beta, t, tree)
end

## Query interface ##

indim(model::DiffusionMap) = model.n_in
outdim(model::DiffusionMap) = model.n_out
Base.eltype(::DiffusionMap{T}) where {T} = T
Base.size(model::DiffusionMap) = (model.n_in, model.n_out)
Base.size(model::DiffusionMap, i::Int) = size(model)[i]

function Base.show(io::IO, model::FixedBwDiffusionMap{T}) where {T}
    n = size(model.X, 2)
    print(
        io, "FixedBwDiffusionMap{$T} $(model.n_in) → $(model.n_out)  ",
        "(n=$n, epsilon=$(round(model.epsilon; sigdigits = 3)), alpha=$(model.alpha), t=$(model.t))"
    )
end

function Base.show(io::IO, model::VariableBwDiffusionMap{T}) where {T}
    n = size(model.X, 2)
    print(
        io, "VariableBwDiffusionMap{$T} $(model.n_in) → $(model.n_out)  ",
        "(n=$n, epsilon=$(round(model.epsilon; sigdigits = 3)), alpha=$(model.alpha), beta=$(model.beta), ",
        "d=$(round(model.d; sigdigits = 3)), t=$(model.t))"
    )
end
