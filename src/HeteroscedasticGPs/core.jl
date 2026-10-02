## GP type hierarchy ##

"""
    GaussianProcess{T<:AbstractFloat}

Unified abstract root for all GP predictors — both single-output (SO) and
multi-output (MO). `T` is the floating-point precision.
"""
abstract type GaussianProcess{T <: AbstractFloat} end

Base.eltype(::GaussianProcess{T}) where {T} = T

"""
    AbstractHomoscedasticGP{T<:AbstractFloat}

Abstract family type for all homoscedastic GPs. These are GPs with constant noise that
does not depend on the input. Concrete subtypes are [`SOHomoscedasticGP`](@ref)
(single-output) and [`AbstractMOHomoscedasticGP`](@ref) (multi-output, abstract parent
of `IndependentHomoscedasticGP`). This type lives here, not in `single/`, alongside [`AbstractHeteroscedasticGP`](@ref) — both share
the same MO-and-SO shape.

Use `fit(AbstractHomoscedasticGP, X, y)` for SO. Use `fit(AbstractHomoscedasticGP, X, Y)` for MO.
"""
abstract type AbstractHomoscedasticGP{T <: AbstractFloat} <: GaussianProcess{T} end

## Input type alias ##

"""
    _GPInput

Accepted input forms for X and Y in GP fit functions. Covers raw matrices (with
ambiguity warning), ColVecs/RowVecs wrappers, plain vectors (treated as P=1 or D=1),
and Vector{Vector}.
"""
const _GPInput = Union{AbstractMatrix{<:Real}, AbstractVector}

## Input normalization helper ##
#
# All `fit` methods call `_to_colmajor` at entry so that:
#   - raw AbstractMatrix  → @warn + use as-is (column-major assumed)
#   - ColVecs(X)          → extract underlying P×n matrix, no warning
#   - RowVecs(X)          → transpose to P×n, no warning
#   - generic Vector{Vector} → hcat to P×n, no warning

function _to_colmajor(X::AbstractMatrix{<:Real})
    @warn "Passing a raw `AbstractMatrix` for X is ambiguous. " *
          "Use `ColVecs(X)` for column-major or `RowVecs(X)` for row-major inputs " *
          "to suppress this warning."
    return X
end
_to_colmajor(v::ColVecs) = v.X                      # P×n — already column-major
_to_colmajor(v::RowVecs) = permutedims(v.X)         # n×P → P×n
_to_colmajor(v::AbstractVector{<:AbstractVector}) = reduce(hcat, v)
_to_colmajor(v::AbstractVector{<:Real}) = reshape(v, 1, length(v))   # P=1 scalar input

## Y-target normalisation (same convention as _to_colmajor but with Y label in warning) ##

function _to_colmajor_y(Y::AbstractMatrix{<:Real})
    @warn "Passing a raw `AbstractMatrix` for Y is ambiguous. " *
          "Use `ColVecs(Y)` for column-major or `RowVecs(Y)` for row-major targets " *
          "to suppress this warning."
    return Y
end
_to_colmajor_y(v::ColVecs) = v.X
_to_colmajor_y(v::RowVecs) = permutedims(v.X)
_to_colmajor_y(v::AbstractVector{<:AbstractVector}) = reduce(hcat, v)
_to_colmajor_y(v::AbstractVector{<:Real}) = reshape(v, 1, length(v))

## GP-building primitives ##

build_prior(k::Kernel, θ::NamedTuple) = GP(θ.m, θ.σ^2 * with_lengthscale(k, θ.l))

function build_post(
        k::Kernel, θ::NamedTuple, X::ColVecs, y::AbstractVector{<:Real}, δ::Real)
    ρ_prior = build_prior(k, θ)
    posterior(ρ_prior(X, θ.ϵ^2 + δ), y)
end

function loss(k::Kernel, θ::NamedTuple, X::ColVecs, y::AbstractVector{<:Real}, δ::Real)
    ρ_prior = build_prior(k, θ)
    -logpdf(ρ_prior(X, θ.ϵ^2 + δ), y)    # negative log marginal likelihood
end

## Hyperparameter optimization ##

const default_optimizer = LBFGS(;
    alphaguess = Optim.LineSearches.InitialStatic(; scaled = true),
    linesearch = Optim.LineSearches.BackTracking()
)
const default_options = (iterations = 1_000, g_tol = 1.0e-6, show_trace = false)

"""
    default_g_tol(n::Integer) -> Float64

LBFGS gradient tolerance for a GP marginal-likelihood fit on `n` training points:
`min(4e-5·√n, 1e-2)`.

Optimize only to the precision of the statistical error (Bottou & Bousquet 2008, "The
tradeoffs of large scale learning"). The error left at the stop is about `H⁻¹g`, and the
NLL curvature `H` grows like `n` while the hyperparameters' standard errors shrink like
`1/√n`. A tolerance `∝ √n` therefore keeps the optimization error a fixed small fraction of
one standard error at every `n`. On Lorenz test fits (`n` = 150–1200) the remaining error
was at most 0.09 standard errors (median about 0.001), with 1.5–2.5× fewer iterations. The
cap guards large `n`, where some GP hyperparameter directions do not gain curvature
(fixed-domain asymptotics; Zhang 2004, JASA 99:250–261).
"""
default_g_tol(n::Integer) = min(4.0e-5 * sqrt(n), 1.0e-2)

# This must stay reverse-mode (Zygote). Do not use forward-mode (ForwardDiff).
# `loss` goes through `logpdf`, then `cholesky`, on the n×n covariance matrix.
# LAPACK/BLAS supports only Float64/Float32/Complex, not `ForwardDiff.Dual`.
# Under `AutoForwardDiff()`, `cholesky` silently falls back to a generic,
# unvectorized, non-BLAS Julia implementation for *every* gradient evaluation.
# This is catastrophically slower. Measured effect: single Propagator() calls
# went from seconds to 100+s, using 90+ GiB. Some runs did not converge at all
# within 1000 LBFGS iterations.
# Zygote differentiates `cholesky` differently: via a ChainRules adjoint that
# factorizes the plain Float64 matrix (LAPACK) and computes the gradient
# analytically. It never hits the Dual-typed fallback. We confirmed this by
# catching a hung fit mid-run: the live backtrace sat inside `_chol!`, reached
# through ForwardDiff's `vector_mode_gradient!` — see git history around
# 2026-07-03 for the incident.
# Other reverse-mode backends work through the `backend` keyword, e.g. `using Mooncake`
# then `backend = AutoMooncake(; config = nothing)`. Mooncake fits ran 1.3× faster once
# compiled but compile per new argument-type signature (~10 s each), so it is not the
# default.
const default_backend = AutoZygote()

function optimize_loss(
        loss,
        θ_init;
        optimizer = default_optimizer,
        backend = default_backend,
        iterations = default_options.iterations,
        g_tol = default_options.g_tol,
        show_trace = default_options.show_trace
)
    options = Optim.Options(; iterations = iterations, g_tol = g_tol, show_trace = show_trace)

    θ_flat_init, unflatten = ParameterHandling.value_flatten(θ_init)
    loss_packed = loss ∘ unflatten

    extras = DifferentiationInterface.prepare_gradient(loss_packed, backend, θ_flat_init)

    function fg!(F, G, x)
        if G !== nothing
            val, grad = DifferentiationInterface.value_and_gradient(loss_packed, extras, backend, x)
            G .= grad
            return F !== nothing ? val : nothing
        elseif F !== nothing
            # Value-only query. This is exactly the path LineSearches.jl's BackTracking
            # uses for its trial steps (`make_ϕ_dϕ`'s `ϕ(α)` → `NLSolversBase.value!` →
            # `only_fg!`'s `make_f`). It never runs Zygote/AD — AD only runs in the
            # G!==nothing branch above, at the initial point and at line-search-accepted
            # iterates.
            # A transient ill-conditioned trial point here is expected and routine during
            # backtracking. It is not a reason to abort the whole optimization. Catching
            # it here and returning Inf lets BackTracking shrink the step and keep
            # searching. Otherwise the exception would propagate out to
            # `_fit_with_jitter` and force a full restart from θ_init at coarser jitter.
            # It is safe to catch inside this closure, unlike the G!==nothing branch,
            # because no AD runs on this path.
            return try
                loss_packed(x)
            catch e
                e isa LinearAlgebra.PosDefException || rethrow(e)
                eltype(x)(Inf)
            end
        end
    end

    result = optimize(Optim.only_fg!(fg!), θ_flat_init, optimizer, options; inplace = false)
    return unflatten(result.minimizer), result
end

## Jitter retry helper ##

"""
    _fit_with_jitter(builder, δ_start, δ_max) -> (result, δ_used)

Call `builder(δ)` with increasing jitter until it succeeds (Cholesky does not
throw `PosDefException`) or the jitter exceeds `δ_max`. Non-Cholesky exceptions
are re-thrown immediately.

This was originally written for retrying a Cholesky-dependent GP *fit*. `builder`
is generic: its try/catch wraps the entire call, not just a posterior construction.
This lets it also retry a Cholesky-dependent posterior *sample* —
`builder(δ) = rand(rng, gp(X, δ))`. See `_indep_rand` in `multi/predict.jl` and
`_dec_gp_rand` in `decoding/predict.jl`.
"""
function _fit_with_jitter(builder, δ_start::Real, δ_max::Real)
    # Use `oftype(δ_max, ...)`, not `float(...)` or a bare `1.0e-9` literal. If the
    # caller already narrowed δ_max to the working precision (e.g. Float32), δ stays
    # in that precision. Otherwise it silently promotes to Float64.
    δ = oftype(δ_max, δ_start)
    while δ ≤ δ_max
        try
            return builder(δ), δ
        catch e
            e isa LinearAlgebra.PosDefException || rethrow(e)
            # Multiply by 10 each retry. Treat exact zero as unset and use 1e-9 instead.
            # This matches the `δ_start` default below and AbstractGPs.jl's own
            # convention for a jitter value chosen "to avoid numerical issues" (e.g.
            # `SamplePlot`'s `gp(x, 1e-9)`).
            δ = δ > 0 ? δ * 10 : oftype(δ_max, 1.0e-9)
        end
    end
    error("Cholesky decomposition failed at all jitter levels up to δ_max=$δ_max. " *
          "δ_max is a user-configurable keyword on `fit`/`Propagator`/`PhaseValuePropagator`/" *
          "`JointPhasePropagator` (default 1e-3) — consider passing a larger δ_max if this persists.")
end

"""
    default_sample_δmax

Maximum jitter when retrying a Cholesky-dependent GP *sample* (as opposed to a *fit*)
that throws `PosDefException`. This can happen when a heteroscedastic GP is queried
outside its training manifold: the predicted noise variance clamps to exactly zero
(see [`moment_to_noise_var`](@ref)), while the posterior covariance is a hair negative
from floating-point roundoff.

This reuses the fit-time `δ_max` default (`1e-3`). Both bound the same kind of additive
diagonal loading needed to recover positive-definiteness, on the same standardized-target
scale established at fit time. This applies the same way whether the query is a single
point (N=1, the common autoregressive-rollout case) or a larger N-point batch (e.g.
`Decoder`/PCA-family batch sampling) — the loading magnitude is what matters, not the
matrix size.
"""
const default_sample_δmax = 1.0e-3

"""
    default_epistemic_δmax

Smaller jitter ceiling for retrying *pure-epistemic* (deliberately near-zero-noise)
signal draws. See `_signal_draws_and_scale` in `multi/predict.jl`, which samples each
signal posterior at `X` with a baseline `jitter=1e-10`. This baseline
avoids injecting aleatoric noise into what is documented as a noise-free draw.

Contamination in the drawn sample scales as `sqrt(jitter)`, not `jitter`. So this
ceiling (`1e-6`) bounds worst-case injected noise *std* to `~1e-3`, versus `~0.032` if
[`default_sample_δmax`](@ref) were reused — about a 31x reduction, not the "orders of
magnitude" the raw variance numbers might suggest.

Tradeoff: for large, ill-conditioned N-point batches, this ceiling may be exhausted
(and `_fit_with_jitter` will `error(...)`) where the general ceiling would have
succeeded. We accept this: a loud error is a better failure mode than silently
contaminating an epistemic-only draw.
"""
const default_epistemic_δmax = 1.0e-6

## Leave-one-out residual correction (single- and multi-output noise/signal fitting) ##

"""
    _hat_diag(ρ::AbstractGPs.PosteriorGP, ϵ²::Union{Real,AbstractVector{<:Real}}) -> Vector

Diagonal of the GP "hat matrix" `H = K(K+D)⁻¹` (`D = ϵ²·I` for scalar `ϵ²`, `D =
Diagonal(ϵ²)` for a per-point noise vector) at the training points, i.e. how much each
training point's own target leaks into its own posterior mean. Reuses `ρ`'s already-
computed Cholesky factor of `K+D` (`ρ.data.C`, from `posterior(fx, y)` in AbstractGPs)
via the identity `H_ii = 1 - ϵ²ᵢ·[C⁻¹]_ii` — no new factorization is needed. The vector
form of `ϵ²` is for `AbstractMLHGP`'s EM loop (`single/fit.jl`), whose signal GP carries
per-point noise from its second iteration onward.
"""
function _hat_diag(ρ::AbstractGPs.PosteriorGP, ϵ²::Union{Real, AbstractVector{<:Real}})
    return 1 .- ϵ² .* _inv_diag(ρ)
end

# Diagonal of (K + D)⁻¹ at the training points, from the posterior's stored Cholesky factor
_inv_diag(ρ::AbstractGPs.PosteriorGP) = diag(inv(ρ.data.C))

# One-step log predictive densities log p(yᵢ | y₁…yᵢ₋₁) of the training targets in column
# order, from the posterior's stored Cholesky factor; they sum to the log marginal likelihood
function _prequential_terms(ρ::AbstractGPs.PosteriorGP, y::AbstractVector, m::Real)
    L = ρ.data.C.L
    v = L \ (y .- m)
    return @. -v^2 / 2 - log($(diag(L))) - log(2π) / 2
end

# Kernel evaluations can return Float64 for a Float32 GP: KernelFunctions' Matern32/52
# `kappa` uses a bare `sqrt(3)`/`sqrt(5)` (upstream issue reported by the maintainer of this
# package). The kernel matrices, and with them the fit-time Cholesky and gradients, then run
# in Float64. Until that is fixed upstream, cast results that feed a dependent fit or a
# typed container back to the GP's precision. Do not use this to hide Float64 outputs.
_as_eltype(::Type{T}, x) where {T} = T.(x)

"""
    default_loo_hat_max

Clamp on the hat-matrix diagonal `H_ii` used by [`_loo_correct_residual`](@ref) and
[`_studentize_residual`](@ref). A point whose signal GP nearly interpolates it
(`H_ii → 1`, e.g. from a very small optimized noise `ϵ` or near-duplicate inputs) makes
the factor `1/(1-H_ii)` blow up, amplifying floating-point noise in an already-tiny
residual into a large, spurious value. Clamping `H_ii` at 0.9 caps that blow-up factor
at 10× (`1/(1-H_ii)`) or about 3.2× (`1/√(1-H_ii)`).
"""
const default_loo_hat_max = 0.9

"""
    _loo_correct_residual(R, hat; hat_max=default_loo_hat_max) -> Matrix

Rescale each column of residual `R` (D×N or K×N) by `1/(1-hat[i,j])`. This gives the
exact leave-one-out (LOO) residual of a linear smoother, `Rᵢ/(1-Hᵢᵢ) = αᵢ/[C⁻¹]ᵢᵢ`
(Rasmussen & Williams §5.4.2). Its variance under the model is the LOO predictive
variance `1/[C⁻¹]ᵢᵢ = ϵ²ᵢ + σ²_{f,-i}(xᵢ)`, not the noise variance, so it over-corrects
a noise estimate. Use [`_studentize_residual`](@ref) for that. `hat` is clamped at
`hat_max` first — see [`default_loo_hat_max`](@ref).
"""
function _loo_correct_residual(
        R::AbstractMatrix{T}, hat::AbstractMatrix{T};
        hat_max::T = T(default_loo_hat_max)
) where {T}
    h = min.(hat, hat_max)
    return R ./ (1 .- h)
end

"""
    _studentize_residual(R, hat; hat_max=default_loo_hat_max) -> Matrix

Rescale each column of residual `R` (D×N or K×N) by `1/√(1-hat[i,j])`, the studentized
residual. With `C = K + D`, `I - H = D C⁻¹`, so `Rᵢ = Dᵢᵢ αᵢ` and `1 - Hᵢᵢ = Dᵢᵢ[C⁻¹]ᵢᵢ`.
Under the model, `Var(αᵢ) = [C⁻¹]ᵢᵢ`, so `Var(Rᵢ) = Dᵢᵢ(1-Hᵢᵢ)` and the studentized
residual has variance `Dᵢᵢ` exactly. It is also Gaussian, so the absolute-moment
constant [`correction_factor`](@ref) applies to it for any `v`. See
`docs/src/coupled_noise.md` §4 for the limits. `hat` is clamped at `hat_max` first —
see [`default_loo_hat_max`](@ref).
"""
function _studentize_residual(
        R::AbstractMatrix{T}, hat::AbstractMatrix{T};
        hat_max::T = T(default_loo_hat_max)
) where {T}
    h = min.(hat, hat_max)
    return R ./ sqrt.(1 .- h)
end
