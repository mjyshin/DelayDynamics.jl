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
    _fit(noise, ColVecs(_to_colmajor(X)), y)
end

## Homoscedastic GP training ##

const θ_default = (σ = 1, l = 1, ϵ = 1.0e-1)

# Per-input std of the training inputs (`P × n`); 1 for a constant input
function _input_scale(X::AbstractMatrix)
    s = vec(Statistics.std(X; dims = 2))
    return map(x -> iszero(x) || !isfinite(x) ? one(x) : x, s)
end

# Lengthscale parameter: free and positive, or bounded below per input by `l_floor`
# (ParameterHandling's `positive(val, exp, ϵ)` has the value `exp(u) + ϵ`). The start is
# moved above the floor (at least 1.5 × floor) so the inverse transform is defined.
_lengthscale_param(l0, ::Nothing) = positive(l0)
function _lengthscale_param(l0, l_floor)
    fl = convert.(eltype(l0), l_floor)
    return [positive(max(l0[d], 3fl[d] / 2), exp, fl[d]) for d in eachindex(l0)]
end

# Median of `|x_id − x_jd|` over pairs of training inputs, per input `d` (`X` is `P × n`),
# from at most 400 evenly spaced points, so the cost stays below 80 000 pairs
function _median_spacing(X::AbstractMatrix)
    n = size(X, 2)
    idx = n > 400 ? round.(Int, range(1, n; length = 400)) : (1:n)
    return [Statistics.median(abs(X[d, i] - X[d, j]) for i in idx for j in idx if i < j)
            for d in axes(X, 1)]
end

# Lower bound on the noise-GP lengthscales of an ImprovedMLHGP spec (`nothing` when off)
function _noise_l_floor(spec::ImprovedMLHGP, X::AbstractMatrix{T}) where {T}
    # float(T): integer inputs (e.g. a time index) must not round the bound
    iszero(spec.l_min) ? nothing : float(T)(spec.l_min) .* _median_spacing(X)
end

# Each `_fit` takes the inputs as `ColVecs`, wrapped once by `fit`. `l_floor` bounds the
# lengthscales below (the noise GP of an ImprovedMLHGP).
function _fit(spec::Homoscedastic, X::ColVecs, y::AbstractVector{<:Real};
        l_floor::Union{Nothing, AbstractVector{<:Real}} = nothing)
    (; kernel, init_params, jitter, max_jitter, optimizer,
        autodiff, iterations, show_trace) = spec.options
    X_mat = X.X
    P = size(X_mat, 1)
    # Working precision T comes from the data; Float64 literal defaults are narrowed to T
    T = promote_type(eltype(X_mat), eltype(y))
    jitter = T(jitter)
    max_jitter = T(max_jitter)
    _check_kernel_eltype(kernel, X, T)
    # Without a user `l`, each lengthscale starts at its input's std: for a stationary kernel
    # this equals standardizing the inputs, so the start does not depend on input units
    l_user = haskey(init_params, :l)
    init_params = (; θ_default..., init_params...)
    # `l` is one lengthscale for every input dimension, or a length-P vector (ARD)
    l_init = !l_user ? _input_scale(X_mat) :
             init_params.l isa Real ? fill(init_params.l, P) : collect(init_params.l)
    length(l_init) == P || throw(DimensionMismatch(
        "init_params.l has length $(length(l_init)); expected a scalar or length $P"))
    init_params = (
        σ = positive(T(init_params.σ)),
        l = _lengthscale_param(T.(l_init), l_floor),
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
        _retry_with_jitter(jitter, max_jitter) do δ_curr
        J = θ -> _nlml(kernel, θ, X, ỹ, δ_curr)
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

    ρ_post, θ_opt, lml, _ = _condition(kernel, θ_opt, X, y, max_jitter)

    Xt = Matrix{T}(X_mat)
    yt = Vector{T}(y)
    return HomoscedasticGP{T, P}(ρ_post, θ_opt, T(lml), kernel, Xt, yt)
end

## MLHGP training ##

function _fit(spec::MLHGP, X::ColVecs, y::AbstractVector{<:Real})
    (; maxiter, tol, refit) = spec
    (; kernel, max_jitter) = spec.options
    inner = _homoscedastic(spec)
    X_mat = X.X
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
            ρ_z, θ_z, lml_z, _ = _condition(
                kernel, (gp_2.θ..., m = mean(z)), X, z, max_jitter)
            gp_2 = HomoscedasticGP{T, P}(ρ_z, θ_z, T(lml_z), kernel, Matrix{T}(X_mat), z)
        end

        # Step 4: most likely noise at training points
        g̃² = exp.(mean(gp_2.ρ(X)))

        # Step 5: refit signal with diagonal het noise; θ.ϵ is a std, g̃² a variance
        ρ_f, θ_f, lml_f, δ_used = _condition(
            kernel, (gp_1.θ..., ϵ = sqrt.(g̃²)), X, y, max_jitter)
        δ_used > 0 && (g̃² = θ_f.ϵ .^ 2)

        gp_1 = _SignalPosterior(ρ_f, θ_f, T(lml_f), kernel, Matrix{T}(X_mat), Vector{T}(y))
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

function _fit(spec::ImprovedMLHGP, X::ColVecs, y::AbstractVector{<:Real})
    (; v, loo_correct) = spec
    (; kernel, max_jitter) = spec.options
    inner = _homoscedastic(spec)
    X_mat = X.X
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
    gp_2 = _fit(inner, X, z; l_floor = _noise_l_floor(spec, X_mat))

    # Step 4: heteroscedastic noise at training points, at least the noise minimum
    μ_z = mean(gp_2.ρ(X))
    ϵ = sqrt.(max.(moment_to_noise_var(μ_z, v, s_v), _noise_var_min(gp_2, v, s_v)))

    # Step 5: refit signal with diagonal het noise
    ρ_f, θ_f, lml_f, _ = _condition(kernel, (gp_1.θ..., ϵ = ϵ), X, y, max_jitter)
    signal = _SignalPosterior(ρ_f, θ_f, T(lml_f), kernel, Matrix{T}(X_mat), Vector{T}(y))

    return HeteroscedasticGP(signal, gp_2, spec)
end
