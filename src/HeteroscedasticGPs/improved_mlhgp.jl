## Improved AbstractMLHGP ##

"""
    AbstractImprovedMLHGP{T<:AbstractFloat}

Abstract family type for improved most-likely-heteroscedastic-GP predictors
(Zhang & Ni 2020). Concrete subtypes: [`SOImprovedMLHGP`](@ref) (single-output)
and [`AbstractMOImprovedMLHGP`](@ref) (multi-output, abstract parent of
`IndependentImprovedMLHGP`, [`ResidualPCAImprovedMLHGP`](@ref), and
[`DualPCAImprovedMLHGP`](@ref)).

Use `fit(AbstractImprovedMLHGP, X, y)` for SO or `fit(AbstractImprovedMLHGP, X, Y)` for MO.
"""
abstract type AbstractImprovedMLHGP{T <: AbstractFloat} <: AbstractHeteroscedasticGP{T} end

"""
    AbstractMOImprovedMLHGP{T, P, D}

Abstract supertype for multi-output AbstractImprovedMLHGP predictors. `T` = float type,
`P` = input dimension, `D` = number of outputs.

Concrete subtypes: [`IndependentImprovedMLHGP`](@ref), [`ResidualPCAImprovedMLHGP`](@ref),
[`DualPCAImprovedMLHGP`](@ref).
"""
abstract type AbstractMOImprovedMLHGP{T <: AbstractFloat, P, D} <: AbstractImprovedMLHGP{T} end

indim(::AbstractMOImprovedMLHGP{T, P}) where {T, P} = P
outdim(::AbstractMOImprovedMLHGP{T, P, D}) where {T, P, D} = D

"""
    SOImprovedMLHGP{T, P}

Heteroscedastic GP fit via the improved most-likely-heteroscedastic-GP method
(Zhang & Ni 2020), a refinement of the original AbstractMLHGP (Kersting et al. 2007).

Two homoscedastic GPs are trained:
- `signal`: GP on `(X, y)` for the conditional mean
- `noise`: GP on `(X, |y - μ(X)|ᵛ)` for the conditional `v`-th absolute moment of
  the residuals. The noise std at any new query is recovered via the
  [`correction_factor`](@ref) of the absolute moment of a Gaussian.

# Fields
- `signal::SOHomoscedasticGP{T, P}`
- `noise::SOHomoscedasticGP{T, P}`
- `v::Int`: absolute-moment order (`v=1` absolute residual, default, most robust;
  `v=2` squared residual)

See also [`SOMLHGP`](@ref) for the original iterative algorithm.
"""
struct SOImprovedMLHGP{T <: AbstractFloat, P} <: AbstractImprovedMLHGP{T}
    signal::SOHomoscedasticGP{T, P}
    noise::SOHomoscedasticGP{T, P}
    v::Int

    function SOImprovedMLHGP(
            signal::SOHomoscedasticGP{T, P},
            noise::SOHomoscedasticGP{T, P},
            v::Int,
        ) where {T, P}
        v > 0 || throw(ArgumentError("absolute-moment order v must be positive, got $v"))
        return new{T, P}(signal, noise, v)
    end
end

indim(::SOImprovedMLHGP{T, P}) where {T, P} = P
outdim(::SOImprovedMLHGP) = 1


## Callable (JuliaGPs style) ##

"""
    (gp::SOImprovedMLHGP)(X::AbstractVector{<:AbstractVector}) -> FiniteGP

Evaluate the predictive distribution at `X` (e.g. `ColVecs(X_mat)` or `RowVecs(X_mat)`).
The het noise `ϵ²` at each query point is predicted by the noise GP using the
[`correction_factor`](@ref), then used as diagonal noise for the signal posterior.
"""
function (gp::SOImprovedMLHGP)(X::AbstractVector{<:AbstractVector})
    s_v = eltype(gp)(correction_factor(gp.v))
    # Re-evaluating a kernel at new query points re-runs `kappa`, which for some kernels
    # (e.g. Matern32Kernel's bare `sqrt(3)`) doesn't preserve the input eltype — cast back
    # to the GP's own precision rather than trust whatever the kernel happened to return.
    ϵ² = eltype(gp).(moment_to_noise_var(mean(gp.noise.ρ(X)), gp.v, s_v))
    return gp.signal.ρ(X, Diagonal(ϵ²))
end


## Training ##

"""
    fit(::Type{AbstractImprovedMLHGP}, X, y; v=1, θ_init=NamedTuple(), kernel=SEKernel(),
        δ=1e-12, δ_max=1e-3, kwargs...)

Train an improved-AbstractMLHGP heteroscedastic GP (Zhang & Ni 2020) on inputs `X` and
targets `y` (`n`). Returns a [`SOImprovedMLHGP`](@ref).

`X` can be `ColVecs(M)`, `RowVecs(M)`, or a plain `AbstractMatrix` (column-major
assumed, with an ambiguity warning).

Algorithm:
1. Fit a signal GP `gp_1` on `(X, y)` (homoscedastic).
2. Form pseudo-targets `zᵢ = |yᵢ − μ_1(xᵢ)|ᵛ`.
3. Fit a noise GP `gp_2` on `(X, z)` (homoscedastic, models the absolute `v`-th moment).
4. Recover per-point noise stds `ϵᵢ = (max(0, μ_2(xᵢ)) · s_v)^(1/v)`.
5. Refit the signal GP with the recovered diagonal noise to get the final posterior.
"""
function fit(
        ::Type{AbstractImprovedMLHGP},
        X_raw::_GPInput,
        y::AbstractVector{<:Real};
        v::Int = 1,
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = SEKernel(),
        δ::Real = 1.0e-12,
        δ_max::Real = 1.0e-3,
        kwargs...,
    )
    X_mat = _to_colmajor(X_raw)
    X = ColVecs(X_mat)   # wrap once; never re-wrapped inside primitives
    T = promote_type(eltype(X_mat), eltype(y))
    δ_max = T(δ_max)
    s_v = T(correction_factor(v))

    # ── Step 1: GP1 — standard homoscedastic fit on signal ────────────────────
    gp_1 = fit(AbstractHomoscedasticGP, X, y; θ_init = θ_init, kernel = kernel, δ = δ, δ_max = δ_max, kwargs...)

    # ── Step 2: pseudo-targets  zᵢ ≔ |rᵢ|ᵛ ────────────────────────────────────
    # `T.(...)`: gp_1's kernel may not preserve T when re-evaluated at these query points
    # (e.g. Matern32Kernel's bare `sqrt(3)` always evaluates in Float64) — without this,
    # z could silently become Float64 and gp_2 below would be fit at the wrong precision,
    # breaking the `SOImprovedMLHGP(::SOHomoscedasticGP{T,P}, ::SOHomoscedasticGP{T,P})`
    # same-T requirement.
    μ_y = T.(mean(gp_1.ρ(X)))
    r = y .- μ_y
    z = abs.(r) .^ v

    # ── Step 3: GP2 — standard homoscedastic fit on pseudo-targets ────────────
    gp_2 = fit(AbstractHomoscedasticGP, X, z; θ_init = θ_init, kernel = kernel, δ = δ, δ_max = δ_max, kwargs...)

    # ── Step 4: heteroscedastic noise at training points ──────────────────────
    μ_z = T.(mean(gp_2.ρ(X)))
    ϵ = sqrt.(moment_to_noise_var(μ_z, v, s_v))

    # ── Step 5: refit signal with diagonal het noise ──────────────────────────
    θ_f = (gp_1.θ..., ϵ = ϵ)
    # Try δ=0 first; only absorb jitter into ϵ if Cholesky required it.
    ρ_f, δ_used = _fit_with_jitter(zero(T), δ_max) do δ_curr
        build_het_post(kernel, θ_f, X, y, δ_curr)
    end
    if δ_used > 0
        θ_f = (θ_f..., ϵ = sqrt.(θ_f.ϵ .^ 2 .+ δ_used))
    end
    lml_f = -het_loss(kernel, θ_f, X, y, 0)

    P = size(X_mat, 1)
    Xt = Matrix{T}(X_mat)
    yt = Vector{T}(y)
    signal = SOHomoscedasticGP{T, P}(ρ_f, θ_f, T(lml_f), kernel, Xt, yt)

    return SOImprovedMLHGP(signal, gp_2, v)
end


## SO union alias ##

"""
    SOGaussianProcess

Union of all single-output (SO) GP concrete types: [`SOHomoscedasticGP`](@ref),
[`SOMLHGP`](@ref), and [`SOImprovedMLHGP`](@ref).

Useful for dispatch and `isa` checks across all SO GPs:

```julia
gp isa SOGaussianProcess   # true for any SO GP
```
"""
const SOGaussianProcess = Union{SOHomoscedasticGP, SOMLHGP, SOImprovedMLHGP}
