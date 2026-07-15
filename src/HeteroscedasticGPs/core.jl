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

Abstract family type for all homoscedastic GPs — those with constant (non-input-
dependent) noise. Concrete subtypes are [`SOHomoscedasticGP`](@ref) (single-output),
[`AbstractMOHomoscedasticGP`](@ref) (multi-output, abstract parent of
`IndependentHomoscedasticGP`), and the correlated-but-constant-noise
`ResidualPCAHomoscedasticGP`/`DualPCAHomoscedasticGP` — hence this type lives here
rather than in `single/`, alongside [`AbstractHeteroscedasticGP`](@ref) which has the
same shared-by-MO-and-SO shape.

Use `fit(AbstractHomoscedasticGP, X, y)` for SO or `fit(AbstractHomoscedasticGP, X, Y)` for MO.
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

# Must stay reverse-mode (Zygote), NOT forward-mode (ForwardDiff): `loss` goes
# through `logpdf` → `cholesky` on the n×n covariance matrix, and LAPACK/BLAS only
# supports Float64/Float32/Complex, not `ForwardDiff.Dual`. Under `AutoForwardDiff()`,
# `cholesky` silently falls back to a generic, unvectorized, non-BLAS Julia
# implementation for *every* gradient evaluation, which is catastrophically slower
# (measured: single Propagator() calls going from seconds to 100+s and 90+ GiB
# allocated, sometimes not converging at all within 1000 LBFGS iterations).
# Zygote instead differentiates `cholesky` via a ChainRules adjoint that factorizes
# the plain Float64 matrix (LAPACK) and computes the gradient analytically, so it
# never hits the Dual-typed fallback. Confirmed by catching a hung fit mid-run with
# a live backtrace sitting inside `_chol!` reached via ForwardDiff's
# `vector_mode_gradient!` — see git history around 2026-07-03 for the incident.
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
            # Value-only query — this is exactly the path LineSearches.jl's BackTracking
            # uses for its trial steps (`make_ϕ_dϕ`'s `ϕ(α)` → `NLSolversBase.value!` →
            # `only_fg!`'s `make_f`), never Zygote/AD (that only runs in the G!==nothing
            # branch above, at the initial point and at line-search-accepted iterates).
            # A transient ill-conditioned trial point here is expected/routine during
            # backtracking, not a reason to abort the whole optimization — catching it
            # here and returning Inf lets BackTracking simply shrink the step and keep
            # searching, instead of the exception propagating out to `_fit_with_jitter`
            # and forcing a full restart from θ_init at coarser jitter. Safe to catch
            # inside this closure (unlike the G!==nothing branch) precisely because no
            # AD runs on this path.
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

Call `builder(δ)` with increasing jitter until it succeeds (Cholesky doesn't
throw `PosDefException`) or the jitter exceeds `δ_max`. Non-Cholesky exceptions
are re-thrown immediately.

Originally written for retrying a Cholesky-dependent GP *fit*; `builder` is generic (its
try/catch wraps the entire call, not just a posterior construction), so it is equally used
to retry a Cholesky-dependent posterior *sample* — `builder(δ) = rand(rng, gp(X, δ))` — see
`_indep_rand` in `multi/predict.jl` and `_dec_gp_rand` in `decoding/predict.jl`.
"""
function _fit_with_jitter(builder, δ_start::Real, δ_max::Real)
    # `oftype(δ_max, ...)` (not `float(...)`/a bare `1.0e-9` literal) so that when the
    # caller has already narrowed δ_max to the working precision (e.g. Float32), δ stays
    # in that precision throughout instead of silently promoting to Float64.
    δ = oftype(δ_max, δ_start)
    while δ ≤ δ_max
        try
            return builder(δ), δ
        catch e
            e isa LinearAlgebra.PosDefException || rethrow(e)
            # Multiply by 10 each retry; treat exact zero as unset → 1e-9 (matches the
            # `δ_start` default below and AbstractGPs.jl's own convention for a jitter
            # value chosen "to avoid numerical issues", e.g. `SamplePlot`'s `gp(x, 1e-9)`).
            δ = δ > 0 ? δ * 10 : oftype(δ_max, 1.0e-9)
        end
    end
    error("Cholesky decomposition failed at all jitter levels up to δ_max=$δ_max. " *
          "δ_max is a user-configurable keyword on `fit`/`Propagator`/`PhaseValuePropagator`/" *
          "`JointPhasePropagator` (default 1e-3) — consider passing a larger δ_max if this persists.")
end

"""
    default_sample_δmax

Maximum jitter when retrying a Cholesky-dependent GP *sample* (as opposed to a *fit*) that
throws `PosDefException` — e.g. a heteroscedastic GP queried outside its training manifold,
where predicted noise variance clamps to exactly zero (see [`moment_to_noise_var`](@ref))
while the posterior covariance is a hair negative from floating-point roundoff. Reuses the
fit-time `δ_max` default (`1e-3`): both bound the same kind of additive diagonal loading
needed to recover positive-definiteness, on the same standardized-target scale established
at fit time — this applies uniformly whether the query is a single point (N=1, the common
autoregressive-rollout case) or a larger N-point batch (e.g. `Decoder`/PCA-family batch
sampling), since it is the loading magnitude that matters, not the matrix size.
"""
const default_sample_δmax = 1.0e-3

"""
    default_epistemic_δmax

Smaller jitter ceiling for retrying *pure-epistemic* (deliberately near-zero-noise) signal
draws — see the `ResidualPCA*`/`DualPCA*` `rand` methods in `multi/predict.jl`, which sample
`gp.signal[d].ρ(X, jitter)` with a baseline `jitter=1e-10` specifically to avoid injecting
aleatoric noise into what's documented as a noise-free draw. Contamination in the drawn
sample scales as `sqrt(jitter)`, not `jitter`, so this ceiling (`1e-6`) bounds worst-case
injected noise *std* to `~1e-3`, versus `~0.032` if [`default_sample_δmax`](@ref) were reused
— about a 31x reduction, not the "orders of magnitude" the raw variance numbers might
suggest. Tradeoff: for large, ill-conditioned N-point batches this ceiling may be exhausted
(and `_fit_with_jitter` will `error(...)`) where the general ceiling would have succeeded;
this is accepted as the better failure mode (a loud error) versus silently contaminating an
epistemic-only draw.
"""
const default_epistemic_δmax = 1.0e-6
