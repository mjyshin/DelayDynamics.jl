#======================#
#= MLHGP              =#
#======================#

"""
    MLHGP{T, P}

Heteroscedastic GP fit via the most-likely-heteroscedastic-GP algorithm
(Kersting et al. 2007, Algorithm 1). Uses an EM-like loop that iteratively
estimates per-point noise variances from Bayesian residuals.

Two homoscedastic GPs are trained:
- `trend`: final heteroscedastic trend GP (G3 in the paper), with per-point
  diagonal noise `Diagonal(g̃²)`
- `noise`: GP on `(X, log(g²))` from the last EM iteration, for predicting
  log noise variances at new inputs

# Fields
- `trend::HomoscedasticGP{T, P}`
- `noise::HomoscedasticGP{T, P}`

See also [`ImprovedMLHGP`](@ref) for a non-iterative, approximately unbiased
alternative (Zhang & Ni 2020).
"""
struct MLHGP{T<:AbstractFloat, P} <: HeteroscedasticGP{T, P}
    trend::HomoscedasticGP{T, P}
    noise::HomoscedasticGP{T, P}
end


#====================#
#= Training         =#
#====================#

"""
    fit(::Type{MLHGP}, X, y; max_iter=20, tol=1e-4, θ_init=NamedTuple(),
        kernel=SEKernel(), δ=1e-12, δ_max=1e-3, kwargs...)

Train a MLHGP (Kersting et al. 2007) via the EM-like loop in Algorithm 1.

Algorithm per iteration:
1. Get posterior mean `μ_y` and latent variance `σ²_f` from the current trend GP.
2. Form `g²ᵢ = ½[(yᵢ − μ_yᵢ)² + σ²_fi + ϵ²_i]` (predictive variance at
   training points), then `zᵢ = log(max(g²ᵢ, ϵ))`.
3. Fit a noise GP on `(X, z)`.
4. Predict `g̃²ᵢ = max(0, exp(μ_z(xᵢ)))` at training points.
5. Refit the trend GP with diagonal noise `Diagonal(g̃²)`.
6. Convergence: `‖log.(g̃²_new) − log.(g̃²_prev)‖ / (‖log.(g̃²_prev)‖ + ϵ) < tol`.

Stops after `max_iter` iterations regardless of convergence.
"""
function fit(
    ::Type{MLHGP},
    X::AbstractMatrix{<:Real},
    y::AbstractVector{<:Real};
    max_iter::Int=20,
    tol::Real=1e-4,
    θ_init::NamedTuple=NamedTuple(),
    kernel::Kernel=SEKernel(),
    δ::Real=1e-12,
    δ_max::Real=1e-3,
    progress::Bool=false,
    kwargs...,
)
    n = length(y)

    # ── Iteration 0: initial homoscedastic trend GP ──────────────────────────
    gp_1 = fit(HomoscedasticGP, X, y; θ_init=θ_init, kernel=kernel, δ=δ, δ_max=δ_max, kwargs...)
    θ_f  = gp_1.θ
    # Per-point noise for iteration 0: scalar ϵ broadcast to vector
    ϵ² = fill(θ_f.ϵ^2, n)

    gp_2 = gp_1   # placeholder; will be overwritten after first noise-GP fit
    g̃²   = ϵ²

    for _ in 1:max_iter
        g̃²_prev = g̃²

        # ── Step 1–2: predictive variance at training points ────────────────
        # Use AbstractGPs directly for latent-only σ²_f; then add per-point ϵ²
        # explicitly so the formula is correct regardless of θ_f.ϵ being scalar
        # or vector.
        μ_y, σ²_f = AbstractGPs.mean_and_var(gp_1.ρ(ColVecs(X)))
        σ²_y = σ²_f .+ ϵ²
        g²   = @. (abs2(y - μ_y) + σ²_y) / 2
        z    = log.(max.(g², eps(eltype(g²))))

        # ── Step 3: noise GP on log noise variances ──────────────────────────
        gp_2 = fit(HomoscedasticGP, X, z; θ_init=θ_init, kernel=kernel, δ=δ, δ_max=δ_max, kwargs...)

        # ── Step 4: most likely noise at training points ─────────────────────
        g̃² = max.(0, exp.(mean(gp_2, X)))

        # ── Step 5: refit trend with diagonal het noise ──────────────────────
        θ_f = (gp_1.θ..., ϵ=g̃²)
        # Try δ=0 first; only absorb jitter into ϵ if Cholesky required it.
        ρ_f, δ_used = _fit_with_jitter(0, δ_max) do δ_curr
            build_het_post(kernel, θ_f, X, y, δ_curr)
        end
        if δ_used > 0
            θ_f = (θ_f..., ϵ=sqrt.(θ_f.ϵ .^ 2 .+ δ_used))
            g̃²  = θ_f.ϵ .^ 2
        end
        lml_f = -het_loss(kernel, θ_f, X, y, 0)

        T = typeof(float(lml_f))
        P = size(X, 1)
        gp_1 = HomoscedasticGP{T, P}(ρ_f, θ_f, T(lml_f), kernel, Matrix{T}(X), Vector{T}(y))
        ϵ² = g̃²

        # ── Step 6: convergence check in log-space ───────────────────────────
        T_elem = eltype(g̃²)
        rel_change = norm(log.(g̃²) .- log.(g̃²_prev)) /
                     (norm(log.(g̃²_prev)) + eps(T_elem))
        rel_change < tol && break
    end

    return MLHGP(gp_1, gp_2)
end


#============================#
#= Statistics overrides     =#
#============================#
#
# The noise GP predicts log noise variances, so the predicted noise variance at
# x* is exp(μ_z(x*)). This differs from ImprovedMLHGP which uses the moment
# correction factor on |residuals|^v.

"""
    var(gp::MLHGP, X::AbstractMatrix)

Posterior predictive variance: latent variance plus `exp(μ_log_noise(x))`.
"""
function Statistics.var(gp::MLHGP, X::AbstractMatrix{<:Real})
    σ² = var(gp.trend.ρ(ColVecs(X)))              # latent only, no trend ϵ²
    ϵ² = max.(0, exp.(mean(gp.noise, X)))          # exp(μ_log_noise)
    return max.(zero(eltype(σ²)), σ² .+ ϵ²)
end
Statistics.var(gp::MLHGP, x::AbstractVector{<:Real}) =
    var(gp, reshape(x, :, 1))[1]

"""
    mean_and_var(gp::MLHGP, X::AbstractMatrix)

Joint posterior mean and predictive variance.
"""
function StatsBase.mean_and_var(gp::MLHGP, X::AbstractMatrix{<:Real})
    μ, σ² = mean_and_var(gp.trend.ρ(ColVecs(X)))
    ϵ²    = max.(0, exp.(mean(gp.noise, X)))
    return μ, max.(zero(eltype(σ²)), σ² .+ ϵ²)
end
StatsBase.mean_and_var(gp::MLHGP, x::AbstractVector{<:Real}) = begin
    μ, σ² = mean_and_var(gp, reshape(x, :, 1))
    return μ[1], σ²[1]
end
