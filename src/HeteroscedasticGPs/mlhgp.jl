## AbstractMLHGP ##

"""
    AbstractMLHGP{T<:AbstractFloat}

Abstract family type for most-likely-heteroscedastic-GP predictors (Kersting et al.
2007). Concrete subtypes: [`SOMLHGP`](@ref) (single-output) and [`AbstractMOMLHGP`](@ref)
(multi-output, abstract parent of `IndependentMLHGP` and `ResidualPCAMLHGP`).

Use `fit(AbstractMLHGP, X, y)` for SO or `fit(AbstractMLHGP, X, Y)` for MO.
"""
abstract type AbstractMLHGP{T <: AbstractFloat} <: AbstractHeteroscedasticGP{T} end

"""
    AbstractMOMLHGP{T, P, D}

Abstract supertype for multi-output AbstractMLHGP predictors. `T` = float type,
`P` = input dimension, `D` = number of outputs.

Concrete subtypes: [`IndependentMLHGP`](@ref), [`ResidualPCAMLHGP`](@ref).
"""
abstract type AbstractMOMLHGP{T <: AbstractFloat, P, D} <: AbstractMLHGP{T} end

indim(::AbstractMOMLHGP{T, P}) where {T, P} = P
outdim(::AbstractMOMLHGP{T, P, D}) where {T, P, D} = D

"""
    SOMLHGP{T, P}

Heteroscedastic GP fit via the most-likely-heteroscedastic-GP algorithm
(Kersting et al. 2007, Algorithm 1). Uses an EM-like loop that iteratively
estimates per-point noise variances from Bayesian residuals.

Two homoscedastic GPs are trained:
- `signal`: final heteroscedastic signal GP (G3 in the paper), with per-point
  diagonal noise `Diagonal(g̃²)`
- `noise`: GP on `(X, log(g²))` from the last EM iteration, for predicting
  log noise variances at new inputs

# Fields
- `signal::SOHomoscedasticGP{T, P}`
- `noise::SOHomoscedasticGP{T, P}`

See also [`SOImprovedMLHGP`](@ref) for a non-iterative, approximately unbiased
alternative (Zhang & Ni 2020).
"""
struct SOMLHGP{T <: AbstractFloat, P} <: AbstractMLHGP{T}
    signal::SOHomoscedasticGP{T, P}
    noise::SOHomoscedasticGP{T, P}
end

indim(::SOMLHGP{T, P}) where {T, P} = P
outdim(::SOMLHGP) = 1


## Callable (JuliaGPs style) ##

"""
    (gp::SOMLHGP)(X::AbstractVector{<:AbstractVector}) -> FiniteGP

Evaluate the predictive distribution at `X` (e.g. `ColVecs(X_mat)` or `RowVecs(X_mat)`).
The het noise `ϵ²` at each query point is `exp(μ_log_noise(x))` predicted by the
noise GP, used as diagonal noise for the signal posterior.
"""
function (gp::SOMLHGP)(X::AbstractVector{<:AbstractVector})
    # Re-evaluating a kernel at new query points re-runs `kappa`, which for some kernels
    # (e.g. Matern32Kernel's bare `sqrt(3)`) doesn't preserve the input eltype — cast back
    # to the GP's own precision rather than trust whatever the kernel happened to return.
    ϵ² = eltype(gp).(max.(0, exp.(mean(gp.noise.ρ(X)))))
    return gp.signal.ρ(X, Diagonal(ϵ²))
end


## Training ##

"""
    fit(::Type{AbstractMLHGP}, X, y; max_iter=20, tol=1e-4, θ_init=NamedTuple(),
        kernel=SEKernel(), δ=1e-12, δ_max=1e-3, kwargs...)

Train a AbstractMLHGP (Kersting et al. 2007) via the EM-like loop in Algorithm 1.
Returns a [`SOMLHGP`](@ref).

`X` can be `ColVecs(M)`, `RowVecs(M)`, or a plain `AbstractMatrix` (column-major
assumed, with an ambiguity warning).

Algorithm per iteration:
1. Get posterior mean `μ_y` and latent variance `σ²_f` from the current signal GP.
2. Form `g²ᵢ = ½[(yᵢ − μ_yᵢ)² + σ²_fi + ϵ²_i]` (predictive variance at
   training points), then `zᵢ = log(max(g²ᵢ, ϵ))`.
3. Fit a noise GP on `(X, z)`.
4. Predict `g̃²ᵢ = max(0, exp(μ_z(xᵢ)))` at training points.
5. Refit the signal GP with diagonal noise `Diagonal(g̃²)`.
6. Convergence: `‖log.(g̃²_new) − log.(g̃²_prev)‖ / (‖log.(g̃²_prev)‖ + ϵ) < tol`.

Stops after `max_iter` iterations regardless of convergence.
"""
function fit(
        ::Type{AbstractMLHGP},
        X_raw::_GPInput,
        y::AbstractVector{<:Real};
        max_iter::Int = 20,
        tol::Real = 1.0e-4,
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = SEKernel(),
        δ::Real = 1.0e-12,
        δ_max::Real = 1.0e-3,
        kwargs...,
    )
    max_iter ≥ 1 ||
        throw(ArgumentError("MLHGP requires max_iter ≥ 1 (got $max_iter); the EM loop must run at least once to fit the noise GP"))
    X_mat = _to_colmajor(X_raw)
    X = ColVecs(X_mat)   # wrap once; never re-wrapped inside primitives
    n = length(y)
    T = promote_type(eltype(X_mat), eltype(y))
    δ_max = T(δ_max)
    P = size(X_mat, 1)

    # ── Iteration 0: initial homoscedastic signal GP ──────────────────────────
    gp_1 = fit(AbstractHomoscedasticGP, X, y; θ_init = θ_init, kernel = kernel, δ = δ, δ_max = δ_max, kwargs...)
    θ_f = gp_1.θ
    # Per-point noise for iteration 0: scalar ϵ broadcast to vector
    ϵ² = fill(θ_f.ϵ^2, n)

    gp_2 = gp_1   # placeholder; will be overwritten after first noise-GP fit
    g̃² = ϵ²

    for _ in 1:max_iter
        g̃²_prev = g̃²

        # ── Step 1–2: predictive variance at training points ────────────────
        # Use AbstractGPs directly for latent-only σ²_f; then add per-point ϵ²
        # explicitly so the formula is correct regardless of θ_f.ϵ being scalar
        # or vector. Explicit T-typed jitter — AbstractGPs' bare `gp_1.ρ(X)` defaults to
        # a hardcoded `Float64` `1e-18`, which would silently promote σ²_f (and everything
        # downstream) to Float64 even when fitting in Float32. That guards against
        # AbstractGPs' own default, but re-evaluating the KERNEL itself at these query
        # points can independently leak Float64 too (e.g. Matern32Kernel's bare `sqrt(3)`
        # doesn't preserve input eltype) — so μ_y/σ²_f are force-cast back to T as well,
        # otherwise `z` below would silently go Float64 and the gp_2 fit two lines down
        # would break the `SOMLHGP(::SOHomoscedasticGP{T,P}, ::SOHomoscedasticGP{T,P})`
        # same-T requirement.
        μ_y, σ²_f = AbstractGPs.mean_and_var(gp_1.ρ(X, T(1.0e-18)))
        μ_y = T.(μ_y)
        σ²_f = T.(σ²_f)
        σ²_y = σ²_f .+ ϵ²
        g² = @. (abs2(y - μ_y) + σ²_y) / 2
        z = log.(max.(g², eps(eltype(g²))))

        # ── Step 3: noise GP on log noise variances ──────────────────────────
        gp_2 = fit(AbstractHomoscedasticGP, X, z; θ_init = θ_init, kernel = kernel, δ = δ, δ_max = δ_max, kwargs...)

        # ── Step 4: most likely noise at training points ─────────────────────
        g̃² = T.(max.(0, exp.(mean(gp_2.ρ(X)))))

        # ── Step 5: refit signal with diagonal het noise ──────────────────────
        θ_f = (gp_1.θ..., ϵ = g̃²)
        # Try δ=0 first; only absorb jitter into ϵ if Cholesky required it.
        ρ_f, δ_used = _fit_with_jitter(zero(T), δ_max) do δ_curr
            build_het_post(kernel, θ_f, X, y, δ_curr)
        end
        if δ_used > 0
            θ_f = (θ_f..., ϵ = sqrt.(θ_f.ϵ .^ 2 .+ δ_used))
            g̃² = θ_f.ϵ .^ 2
        end
        lml_f = -het_loss(kernel, θ_f, X, y, 0)

        gp_1 = SOHomoscedasticGP{T, P}(ρ_f, θ_f, T(lml_f), kernel, Matrix{T}(X_mat), Vector{T}(y))
        ϵ² = g̃²

        # ── Step 6: convergence check in log-space ───────────────────────────
        T_elem = eltype(g̃²)
        rel_change = norm(log.(g̃²) .- log.(g̃²_prev)) /
            (norm(log.(g̃²_prev)) + eps(T_elem))
        rel_change < tol && break
    end

    return SOMLHGP(gp_1, gp_2)
end
