## GP type root ##

"""
    AbstractPredictiveGP{T<:AbstractFloat}

Supertype of every fitted GP predictor in this module, single- and multi-output. `T` is the
floating-point precision. Not a subtype of `AbstractGPs.AbstractGP`; [`latent`](@ref)
returns the AbstractGPs posterior of a single-output model.
"""
abstract type AbstractPredictiveGP{T <: AbstractFloat} end

Base.eltype(::AbstractPredictiveGP{T}) where {T} = T

## Input type alias ##

"""
    _GPInput

Accepted input forms for X and Y in GP fit functions. Covers raw matrices (with
ambiguity warning), ColVecs/RowVecs wrappers, plain vectors (treated as P=1 or D=1),
and Vector{Vector}.
"""
const _GPInput = Union{AbstractMatrix{<:Real}, AbstractVector}

## Input normalization helper ##
# Return the P×n column-major matrix of X; a raw matrix is taken as column-major, with a warning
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

# BRANCH-LOCAL (investigate/linear-mean), not for merge: an optional linear term
# σ_b² xᵀx′ (RW 2006 eq. 2.40, b = 0, B = σ_b²I) outside σ² and the lengthscales
function build_prior(k::Kernel, θ::NamedTuple{N}) where {N}
    :b in N || return GP(θ.m, θ.σ^2 * with_lengthscale(k, θ.l))
    GP(θ.m, θ.σ^2 * with_lengthscale(k, θ.l) + θ.b^2 * LinearKernel())
end

function build_post(
        k::Kernel, θ::NamedTuple, X::ColVecs, y::AbstractVector{<:Real}, jitter::Real)
    ρ_prior = build_prior(k, θ)
    posterior(ρ_prior(X, θ.ϵ^2 + jitter), y)
end

function loss(k::Kernel, θ::NamedTuple, X::ColVecs, y::AbstractVector{<:Real}, jitter::Real)
    ρ_prior = build_prior(k, θ)
    -logpdf(ρ_prior(X, θ.ϵ^2 + jitter), y)    # negative log marginal likelihood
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

# Reverse mode only: under ForwardDiff, `cholesky` takes the generic non-BLAS path for
# `Dual`s (100+ s, 90+ GiB per Propagator fit, 2026-07-03). Other reverse-mode backends
# (e.g. `AutoMooncake(; config = nothing)`) work through the `autodiff` keyword.
const default_autodiff = AutoZygote()

function optimize_loss(
        loss,
        init_params;
        optimizer = default_optimizer,
        autodiff = default_autodiff,
        iterations = default_options.iterations,
        g_tol = default_options.g_tol,
        show_trace = default_options.show_trace
)
    options = Optim.Options(; iterations = iterations, g_tol = g_tol, show_trace = show_trace)

    θ_flat_init, unflatten = ParameterHandling.value_flatten(init_params)
    loss_packed = loss ∘ unflatten

    extras = DifferentiationInterface.prepare_gradient(loss_packed, autodiff, θ_flat_init)

    function fg!(F, G, x)
        if G !== nothing
            val, grad = DifferentiationInterface.value_and_gradient(loss_packed, extras, autodiff, x)
            G .= grad
            return F !== nothing ? val : nothing
        elseif F !== nothing
            # Line-search trial value: no AD runs here, so a PosDefException can return Inf
            # and BackTracking shrinks the step instead of `_fit_with_jitter` restarting.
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
    _fit_with_jitter(builder, δ_start, max_jitter) -> (result, δ_used)

Call `builder(jitter)` with increasing jitter until it succeeds (Cholesky does not
throw `PosDefException`) or the jitter exceeds `max_jitter`. Non-Cholesky exceptions
are re-thrown immediately.

This was originally written for retrying a Cholesky-dependent GP *fit*. `builder`
is generic: its try/catch wraps the entire call, not just a posterior construction.
This lets it also retry a Cholesky-dependent posterior *sample* —
`builder(jitter) = rand(rng, gp(X, jitter))`. See `_indep_rand` in `multi/predict.jl` and
`_dec_gp_rand` in `decoding/predict.jl`.
"""
function _fit_with_jitter(builder, δ_start::Real, max_jitter::Real)
    jitter = oftype(max_jitter, δ_start)
    while jitter ≤ max_jitter
        try
            return builder(jitter), jitter
        catch e
            e isa LinearAlgebra.PosDefException || rethrow(e)
            # ×10 per retry; from zero, start at AbstractGPs' customary 1e-9
            jitter = jitter > 0 ? jitter * 10 : oftype(max_jitter, 1.0e-9)
        end
    end
    error("Cholesky decomposition failed at all jitter levels up to max_jitter=$max_jitter. " *
          "max_jitter is a keyword on `fit`, `Propagator`, `Decoder` and `Dynamics` (default " *
          "1e-3); consider passing a larger max_jitter if this persists.")
end

"""
    default_sample_δmax

Maximum jitter when retrying a Cholesky-dependent GP *sample* (as opposed to a *fit*)
that throws `PosDefException`. This can happen when a heteroscedastic GP is queried
outside its training manifold: the predicted noise variance clamps to exactly zero
(see [`moment_to_noise_var`](@ref)), while the posterior covariance is a hair negative
from floating-point roundoff.

This reuses the fit-time `max_jitter` default (`1e-3`). Both bound the same kind of additive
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
form of `ϵ²` is for the `MLHGP` EM loop (`single/fit.jl`), whose signal GP carries
per-point noise from its second iteration onward.
"""
function _hat_diag(ρ::AbstractGPs.PosteriorGP, ϵ²::Union{Real, AbstractVector{<:Real}})
    return 1 .- ϵ² .* _inv_diag(ρ)
end

# Diagonal of (K + D)⁻¹ at the training points, from the posterior's stored Cholesky factor
_inv_diag(ρ::AbstractGPs.PosteriorGP) = diag(inv(ρ.data.C))

# A kernel with wider parameters (e.g. `MaternKernel()`'s Float64 `ν`) would promote a
# T-typed fit; reject it here rather than let the GP leak a wider type.
function _check_kernel_eltype(kernel, X::AbstractVector, ::Type{T}) where {T}
    S = typeof(kernel(first(X), first(X)))
    promote_type(S, T) == T || throw(ArgumentError(
        "the kernel returns $S for $T data; give its parameters as $T " *
        "(e.g. MaternKernel(; ν = $T(1.5)))"))
    return nothing
end

"""
    default_loo_hat_max

Clamp on the hat-matrix diagonal `H_ii` used by [`_studentize_residual`](@ref). A point
whose signal GP nearly interpolates it (`H_ii → 1`, e.g. from a very small optimized noise
`ϵ` or near-duplicate inputs) makes the factor `1/√(1-H_ii)` blow up, amplifying
floating-point noise in an already-tiny residual into a large, spurious value. Clamping
`H_ii` at 0.9 caps that blow-up factor at about 3.2×.
"""
const default_loo_hat_max = 0.9

"""
    _log_target_offset(h) -> Float64

Jensen offset `κ(h) = E[log g²] − log E[g²]` of the MLHGP noise target at a training point
with hat-matrix diagonal `h`. With the raw residual, `g² = ½[r² + σ²_f + D]` is distributed
as `D·½[(1−h)X + 1 + h]` with `X ~ χ²₁` (`σ²_f = h·D` at a training point), so
`κ(h) = E log(½[(1−h)U² + 1 + h])` for `U ~ N(0, 1)`. Subtracting it from `log g²` makes the
target unbiased for `log D`. `κ(0) ≈ -0.1597`; `κ(1) = 0`.
"""
function _log_target_offset(h::Real)
    a = (1 - clamp(h, 0, 1)) / 2
    b = 1 - a
    I, _ = quadgk(u -> log(a * u^2 + b) * exp(-u^2 / 2), 0, Inf)
    return 2I / sqrt(2π)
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
