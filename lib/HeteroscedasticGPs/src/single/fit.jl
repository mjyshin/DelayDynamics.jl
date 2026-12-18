## Public fit ##

"""
    fit(noise::AbstractNoiseModel, X, y) -> HomoscedasticGP | HeteroscedasticGP

Fit a single-output GP on inputs `X` and targets `y` (`n`) with the noise spec `noise`:
[`Homoscedastic`](@ref) gives a [`HomoscedasticGP`](@ref), [`MLHGP`](@ref) or
[`ImprovedMLHGP`](@ref) a [`HeteroscedasticGP`](@ref). The spec holds every fitting option.
Each GP maximizes its log marginal likelihood with the spec's optimizer.

`X` is a vector of points, as in AbstractGPs: `ColVecs(M)` (P×n), `RowVecs(M)` (n×P), a
vector of vectors, or a vector of reals for `P = 1`.

!!! warning
    If LBFGS stops before convergence (for example at the `iterations` limit), the fit
    returns the last iterate and logs one warning per session.
"""
function fit(noise::AbstractNoiseModel, X::AbstractVector, y::AbstractVector{<:Real})
    _fit(noise, X, y)
end

## Homoscedastic GP training ##

const θ_default = (σ = 1, l = 1, ϵ = 1.0e-1)

function _fit(spec::Homoscedastic, X_raw::AbstractVector, y::AbstractVector{<:Real})
    (; kernel, init_params, jitter, max_jitter, optimizer,
        autodiff, iterations, show_trace) = spec.options
    X_mat = _to_colmajor(X_raw)
    X = ColVecs(X_mat)   # wrap once; passed to all internal GP calls — never re-wrapped
    P = size(X_mat, 1)
    # Working precision T comes from the data; Float64 literal defaults are narrowed to T
    T = promote_type(eltype(X_mat), eltype(y))
    jitter = T(jitter)
    max_jitter = T(max_jitter)
    _check_kernel_eltype(kernel, X, T)
    init_params = (; θ_default..., init_params...)
    # `l` is one lengthscale for every input dimension, or a length-P vector (ARD)
    l_init = init_params.l isa Real ? fill(init_params.l, P) : collect(init_params.l)
    length(l_init) == P || throw(DimensionMismatch(
        "init_params.l has length $(length(l_init)); expected a scalar or length $P"))
    init_params = (
        σ = positive(T(init_params.σ)),
        l = positive(T.(l_init)),
        ϵ = positive(T(init_params.ϵ)),
        m = fixed(zero(T))
    )

    # Standardize targets; s_eff = 1 for constant targets avoids 0/0.
    g_tol = something(spec.options.g_tol, default_g_tol(length(y)))

    m_y = mean(y)
    s_y = std(y)
    s_eff = iszero(s_y) ? one(T) : s_y
    ỹ = (y .- m_y) ./ s_eff

    θ_opt = first(
        _fit_with_jitter(jitter, max_jitter) do δ_curr
        J = θ -> loss(kernel, θ, X, ỹ, δ_curr)
        θ, result = optimize_loss(
            J, init_params; optimizer, autodiff, iterations, g_tol, show_trace)
        # A line search that never found a finite point returns normally; escalate jitter
        isfinite(result.minimum) || throw(LinearAlgebra.PosDefException(0))
        Optim.converged(result) || @warn "GP hyperparameter optimization (LBFGS) " *
              "stopped after $(Optim.iterations(result)) " *
              "iterations without converging; raise " *
              "`iterations` or loosen `g_tol`." maxlog=1
        (θ..., ϵ = sqrt(θ.ϵ^2 + δ_curr))    # absorb jitter into noise
    end
    )

    θ_opt = (θ_opt..., σ = θ_opt.σ * s_eff, ϵ = θ_opt.ϵ * s_eff, m = m_y)

    ρ_post, δ_used = _fit_with_jitter(zero(T), max_jitter) do δ_curr
        build_post(kernel, θ_opt, X, y, δ_curr)
    end
    if δ_used > 0
        θ_opt = (θ_opt..., ϵ = sqrt(θ_opt.ϵ^2 + δ_used))
    end
    lml = -loss(kernel, θ_opt, X, y, 0)

    Xt = Matrix{T}(X_mat)
    yt = Vector{T}(y)
    return HomoscedasticGP{T, P}(ρ_post, θ_opt, T(lml), kernel, Xt, yt)
end

## MLHGP training ##

function _fit(spec::MLHGP, X_raw::AbstractVector, y::AbstractVector{<:Real})
    (; maxiter, tol, refit) = spec
    (; kernel, max_jitter) = spec.options
    inner = _homoscedastic(spec)
    X_mat = _to_colmajor(X_raw)
    X = ColVecs(X_mat)   # wrap once; never re-wrapped inside primitives
    n = length(y)
    T = promote_type(eltype(X_mat), eltype(y))
    max_jitter = T(max_jitter)
    P = size(X_mat, 1)

    gp_1 = _fit(inner, X, y)
    θ_f = gp_1.θ
    ϵ² = fill(θ_f.ϵ^2, n)

    gp_2 = gp_1   # placeholder; will be overwritten after first noise-GP fit
    g̃² = ϵ²

    converged = false
    for iter in 1:maxiter
        g̃²_prev = g̃²

        # Steps 1-2. A T-typed jitter: AbstractGPs' default `1e-18` is Float64.
        μ_y, σ²_f = AbstractGPs.mean_and_var(gp_1.ρ(X, T(1.0e-18)))
        hat = _hat_diag(gp_1.ρ, T.(gp_1.θ.ϵ) .^ 2)

        g² = @. (abs2(y - μ_y) + σ²_f + ϵ²) / 2
        z = @. T(log(max(g², eps(T))) - _log_target_offset(hat))

        # Step 3: noise GP on log noise variances
        if iter ≤ refit
            gp_2 = _fit(inner, X, z)
        else
            θ_z = (gp_2.θ..., m = mean(z))
            ρ_z, δ_z = _fit_with_jitter(zero(T), max_jitter) do δ_curr
                build_post(kernel, θ_z, X, z, δ_curr)
            end
            δ_z > 0 && (θ_z = (θ_z..., ϵ = sqrt(θ_z.ϵ^2 + δ_z)))
            lml_z = -loss(kernel, θ_z, X, z, 0)
            gp_2 = HomoscedasticGP{T, P}(ρ_z, θ_z, T(lml_z), kernel, Matrix{T}(X_mat), z)
        end

        # Step 4: most likely noise at training points
        g̃² = exp.(mean(gp_2.ρ(X)))

        # Step 5: refit signal with diagonal het noise; θ.ϵ is a std, g̃² a variance
        θ_f = (gp_1.θ..., ϵ = sqrt.(g̃²))
        ρ_f, δ_used = _fit_with_jitter(zero(T), max_jitter) do δ_curr
            build_het_post(kernel, θ_f, X, y, δ_curr)
        end
        if δ_used > 0
            θ_f = (θ_f..., ϵ = sqrt.(θ_f.ϵ .^ 2 .+ δ_used))
            g̃² = θ_f.ϵ .^ 2
        end
        lml_f = -het_loss(kernel, θ_f, X, y, 0)

        gp_1 = HomoscedasticGP{T, P}(
            ρ_f, θ_f, T(lml_f), kernel, Matrix{T}(X_mat), Vector{T}(y))
        ϵ² = g̃²

        # Step 6: convergence check in log-space
        rel_change = norm(log.(g̃²) .- log.(g̃²_prev)) / (norm(log.(g̃²_prev)) + eps(T))
        rel_change < tol && (converged = true; break)
    end
    converged || @warn "MLHGP EM loop reached maxiter = $maxiter without converging " *
          "(tol = $tol)." maxlog=1

    return HeteroscedasticGP(gp_1, gp_2, spec)
end

## ImprovedMLHGP training ##

function _fit(spec::ImprovedMLHGP, X_raw::AbstractVector, y::AbstractVector{<:Real})
    (; v, loo_correct) = spec
    (; kernel, max_jitter) = spec.options
    inner = _homoscedastic(spec)
    X_mat = _to_colmajor(X_raw)
    X = ColVecs(X_mat)   # wrap once; never re-wrapped inside primitives
    T = promote_type(eltype(X_mat), eltype(y))
    max_jitter = T(max_jitter)
    s_v = T(correction_factor(v))

    # Step 1: GP1 — standard homoscedastic fit on signal
    gp_1 = _fit(inner, X, y)

    # Step 2: pseudo-targets zᵢ ≔ |rᵢ|ᵛ
    μ_y = mean(gp_1.ρ(X))
    r = T.(y .- μ_y)
    if loo_correct
        hat = T.(_hat_diag(gp_1.ρ, T.(gp_1.θ.ϵ) .^ 2))
        r = vec(_studentize_residual(reshape(r, 1, :), reshape(hat, 1, :)))
    end
    z = abs.(r) .^ v

    # Step 3: GP2 — standard homoscedastic fit on pseudo-targets
    gp_2 = _fit(inner, X, z)

    # Step 4: heteroscedastic noise at training points
    μ_z = mean(gp_2.ρ(X))
    ϵ = sqrt.(moment_to_noise_var(μ_z, v, s_v))

    # Step 5: refit signal with diagonal het noise
    θ_f = (gp_1.θ..., ϵ = ϵ)
    ρ_f, δ_used = _fit_with_jitter(zero(T), max_jitter) do δ_curr
        build_het_post(kernel, θ_f, X, y, δ_curr)
    end
    if δ_used > 0
        θ_f = (θ_f..., ϵ = sqrt.(θ_f.ϵ .^ 2 .+ δ_used))
    end
    lml_f = -het_loss(kernel, θ_f, X, y, 0)

    P = size(X_mat, 1)
    Xt = Matrix{T}(X_mat)
    yt = Vector{T}(y)
    signal = HomoscedasticGP{T, P}(ρ_f, θ_f, T(lml_f), kernel, Xt, yt)

    return HeteroscedasticGP(signal, gp_2, spec)
end
