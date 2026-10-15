## Homoscedastic GP training ##

const θ_default = (σ = 1, l = 1, ϵ = 1.0e-1)

"""
    fit(::Type{AbstractHomoscedasticGP}, X, y; init_params=NamedTuple(), kernel=SEKernel(), jitter=1e-9, max_jitter=1e-3, kwargs...)

Train a single-output homoscedastic GP on inputs `X` and targets `y` (`n`).
Returns a [`SOHomoscedasticGP`](@ref).

`init_params` sets starting values for `σ`, `l` and `ϵ` (defaults `1`, `1`, `0.1`). `l` is a
scalar (the same lengthscale for each input dimension) or a length-`P` vector.

`X` can be `ColVecs(M)` (column-major, P×n), `RowVecs(M)` (row-major, n×P), or a plain
`AbstractMatrix` (column-major assumed, with an ambiguity warning).

`jitter` is the initial jitter added to the diagonal of the kernel matrix. If Cholesky
factorization fails, the jitter increases by 10× each retry, until it succeeds or
`jitter > max_jitter`.

`kwargs` go to the LBFGS hyperparameter optimizer (`iterations`, `g_tol`, `show_trace`,
`autodiff`, …). `autodiff` is the reverse-mode AD autodiff, `AutoZygote()` by default; any
other DifferentiationInterface reverse-mode autodiff works once its package is loaded.
`g_tol` defaults to [`default_g_tol`](@ref)`(n)`, a gradient tolerance that grows like `√n`
with the number of training points `n`; pass a number to fix it.

!!! warning
    If LBFGS stops before convergence (for example at the `iterations` limit), the fit
    returns the last iterate and logs one warning per session.

Note: this low-level entry point defaults to `SEKernel()`. The higher-level
`Propagator`/`Decoder`/`Dynamics` constructors default to `Matern52Kernel()` instead.
This better reflects that real dynamics are only finitely differentiable. Pass
`kernel=` explicitly here if you want that default too.
"""
function fit(
        ::Type{AbstractHomoscedasticGP},
        X_raw::_GPInput,
        y::AbstractVector{<:Real};
        init_params::NamedTuple = NamedTuple(),
        kernel::Kernel = SEKernel(),
        jitter::Real = 1.0e-9,
        max_jitter::Real = 1.0e-3,
        kwargs...
)
    X_mat = _to_colmajor(X_raw)
    X = ColVecs(X_mat)   # wrap once; passed to all internal GP calls — never re-wrapped
    P = size(X_mat, 1)
    # Working precision is driven by the DATA, not by the (possibly Float64) literal
    # defaults on init_params/jitter/max_jitter below — every one of those gets narrowed to T here. With
    # a Matern kernel, a Float32 fit still computes its kernel matrices in Float64 (see
    # `_as_eltype`).
    T = promote_type(eltype(X_mat), eltype(y))
    jitter = T(jitter)
    max_jitter = T(max_jitter)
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

    # Standardize targets for stable optimization.
    # s_eff = 1 when std(y) = 0 exactly (constant targets) to avoid 0/0;
    # for any std(y) > 0, σ/ϵ ratio is preserved after de-standardization so
    # covariance condition number is unaffected by how small s_y is.
    # `g_tol = nothing` (the default everywhere upstream) means `default_g_tol(n)`
    g_tol = something(get(kwargs, :g_tol, nothing), default_g_tol(length(y)))
    kwargs = Base.structdiff(values(kwargs), NamedTuple{(:g_tol,)})

    m_y = mean(y)
    s_y = std(y)
    s_eff = iszero(s_y) ? one(T) : s_y
    ỹ = (y .- m_y) ./ s_eff

    θ_opt = first(
        _fit_with_jitter(jitter, max_jitter) do δ_curr
        J = θ -> loss(kernel, θ, X, ỹ, δ_curr)
        θ, result = optimize_loss(J, init_params; kwargs..., g_tol)
        # `optimize_loss`'s inner `fg!` now absorbs transient Cholesky failures at
        # line-search trial points (returns Inf instead of throwing — see core.jl), so
        # `Optim.optimize` can return normally even when it never found a usable point:
        # e.g. every step direction from init_params leads only into infeasible territory, so
        # `LineSearches.LineSearchException` fires, `Optim.jl` catches it internally, and
        # LBFGS just stops. Without this check that non-finite/failed result would be
        # accepted silently as if it were a good fit. Route it into the same jitter-escalation
        # path as an explicit Cholesky failure instead.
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
    return SOHomoscedasticGP{T, P}(ρ_post, θ_opt, T(lml), kernel, Xt, yt)
end

## AbstractMLHGP training ##

"""
    fit(::Type{AbstractMLHGP}, X, y; max_iter=20, tol=1e-4, refit=2, init_params=NamedTuple(),
        kernel=SEKernel(), jitter=1e-9, max_jitter=1e-3, kwargs...)

Train an AbstractMLHGP (Kersting et al. 2007) using the EM-like loop in Algorithm 1.
Returns a [`SOMLHGP`](@ref).

`X` can be `ColVecs(M)`, `RowVecs(M)`, or a plain `AbstractMatrix` (column-major
assumed, with an ambiguity warning).

Algorithm per iteration:
1. Get posterior mean `μ_y`, latent variance `σ²_f` and hat diagonal `H` from the current
   signal GP with per-point noise `D`.
2. Form `g²ᵢ = ½[rᵢ² + σ²_fi + Dᵢ]` from the raw residual `r = y − μ_y`, then
   `zᵢ = log(g²ᵢ) − κ(Hᵢ)` with the Jensen offset [`_log_target_offset`](@ref).
3. Fit a noise GP on `(X, z)`. Iterations after the first `refit` keep its hyperparameters
   and only update its posterior.
4. Predict `g̃²ᵢ = exp(μ_z(xᵢ))` at training points.
5. Refit the signal GP with diagonal noise `Diagonal(g̃²)`.
6. Convergence: `‖log.(g̃²_new) − log.(g̃²_prev)‖ / (‖log.(g̃²_prev)‖ + ϵ) < tol`.

Stops after `max_iter` iterations, with a warning (once per session) if step 6 has not
converged.

At a training point `σ²_fi = Hᵢ·Dᵢ`, so `E[g²ᵢ] = Dᵢ` with the raw residual. The noise GP
is fit to `log g²`, whose expectation is lower by `κ(Hᵢ)`; step 2 removes that offset. See
`docs/src/coupled_noise.md` §4.

Defaults to `SEKernel()`, like [`fit(::Type{AbstractHomoscedasticGP})`](@ref) — see
that docstring for why the higher-level constructors default to `Matern52Kernel()` instead.
"""
function fit(
        ::Type{AbstractMLHGP},
        X_raw::_GPInput,
        y::AbstractVector{<:Real};
        max_iter::Int = 20,
        tol::Real = 1.0e-4,
        refit::Int = 2,
        init_params::NamedTuple = NamedTuple(),
        kernel::Kernel = SEKernel(),
        jitter::Real = 1.0e-9,
        max_jitter::Real = 1.0e-3,
        kwargs...
)
    max_iter ≥ 1 ||
        throw(ArgumentError("MLHGP requires max_iter ≥ 1 (got $max_iter); the EM loop must run at least once to fit the noise GP"))
    refit ≥ 1 ||
        throw(ArgumentError("MLHGP requires refit ≥ 1 (got $refit); the first iteration must fit the noise GP"))
    X_mat = _to_colmajor(X_raw)
    X = ColVecs(X_mat)   # wrap once; never re-wrapped inside primitives
    n = length(y)
    T = promote_type(eltype(X_mat), eltype(y))
    max_jitter = T(max_jitter)
    P = size(X_mat, 1)

    # Iteration 0: initial homoscedastic signal GP
    gp_1 = fit(AbstractHomoscedasticGP, X, y; init_params = init_params,
        kernel = kernel, jitter = jitter, max_jitter = max_jitter, kwargs...)
    θ_f = gp_1.θ
    # Per-point noise for iteration 0: scalar ϵ broadcast to vector
    ϵ² = fill(θ_f.ϵ^2, n)

    gp_2 = gp_1   # placeholder; will be overwritten after first noise-GP fit
    g̃² = ϵ²

    converged = false
    for iter in 1:max_iter
        g̃²_prev = g̃²

        # Step 1-2: latent variance at training points, plus per-point ϵ² explicitly.
        # Use an explicit T-typed jitter. AbstractGPs' bare `gp_1.ρ(X)` defaults to a
        # hardcoded `Float64` `1e-18`, which would silently promote σ²_f (and everything
        # downstream) to Float64, even when fitting in Float32. The kernel itself can leak
        # Float64 too (see `_as_eltype`), so μ_y/σ²_f are cast back to T; otherwise the
        # gp_2 fit below would break `SOMLHGP`'s same-T requirement.
        μ_y, σ²_f = AbstractGPs.mean_and_var(gp_1.ρ(X, T(1.0e-18)))
        μ_y = _as_eltype(T, μ_y)
        σ²_f = _as_eltype(T, σ²_f)
        hat = _hat_diag(gp_1.ρ, T.(gp_1.θ.ϵ) .^ 2)

        g² = @. (abs2(y - μ_y) + σ²_f + ϵ²) / 2
        z = @. T(log(max(g², eps(T))) - _log_target_offset(hat))

        # Step 3: noise GP on log noise variances
        if iter ≤ refit
            gp_2 = fit(AbstractHomoscedasticGP, X, z; init_params = init_params,
                kernel = kernel, jitter = jitter, max_jitter = max_jitter, kwargs...)
        else
            θ_z = (gp_2.θ..., m = mean(z))
            ρ_z, δ_z = _fit_with_jitter(zero(T), max_jitter) do δ_curr
                build_post(kernel, θ_z, X, z, δ_curr)
            end
            δ_z > 0 && (θ_z = (θ_z..., ϵ = sqrt(θ_z.ϵ^2 + δ_z)))
            lml_z = -loss(kernel, θ_z, X, z, 0)
            gp_2 = SOHomoscedasticGP{T, P}(ρ_z, θ_z, T(lml_z), kernel, Matrix{T}(X_mat), z)
        end

        # Step 4: most likely noise at training points
        g̃² = _as_eltype(T, exp.(mean(gp_2.ρ(X))))

        # Step 5: refit signal with diagonal het noise. θ.ϵ is a STD everywhere else in
        # this module (`build_het_post` squares it), and g̃² is a variance.
        θ_f = (gp_1.θ..., ϵ = sqrt.(g̃²))
        # Try jitter=0 first. Only absorb jitter into ϵ if Cholesky required it.
        ρ_f, δ_used = _fit_with_jitter(zero(T), max_jitter) do δ_curr
            build_het_post(kernel, θ_f, X, y, δ_curr)
        end
        if δ_used > 0
            θ_f = (θ_f..., ϵ = sqrt.(θ_f.ϵ .^ 2 .+ δ_used))
            g̃² = θ_f.ϵ .^ 2
        end
        lml_f = -het_loss(kernel, θ_f, X, y, 0)

        gp_1 = SOHomoscedasticGP{T, P}(
            ρ_f, θ_f, T(lml_f), kernel, Matrix{T}(X_mat), Vector{T}(y))
        ϵ² = g̃²

        # Step 6: convergence check in log-space
        rel_change = norm(log.(g̃²) .- log.(g̃²_prev)) / (norm(log.(g̃²_prev)) + eps(T))
        rel_change < tol && (converged = true; break)
    end
    converged || @warn "MLHGP EM loop reached max_iter = $max_iter without converging " *
          "(tol = $tol)." maxlog=1

    return SOMLHGP(gp_1, gp_2)
end

## Improved AbstractMLHGP training ##

"""
    fit(::Type{AbstractImprovedMLHGP}, X, y; v=1, loo_correct=true, init_params=NamedTuple(),
        kernel=SEKernel(), jitter=1e-9, max_jitter=1e-3, kwargs...)

Train an improved-AbstractMLHGP heteroscedastic GP (Zhang & Ni 2020) on inputs `X` and
targets `y` (`n`). Returns a [`SOImprovedMLHGP`](@ref).

`X` can be `ColVecs(M)`, `RowVecs(M)`, or a plain `AbstractMatrix` (column-major
assumed, with an ambiguity warning).

Algorithm:
1. Fit a signal GP `gp_1` on `(X, y)` (homoscedastic).
2. Form pseudo-targets `zᵢ = |rᵢ|ᵛ` from the residual `rᵢ = yᵢ − μ_1(xᵢ)`. If
   `loo_correct=true` (default), `r` is first studentized, `rᵢ/√(1−Hᵢᵢ)` (see
   [`_hat_diag`](@ref)/[`_studentize_residual`](@ref)).
3. Fit a noise GP `gp_2` on `(X, z)` (homoscedastic, models the absolute `v`-th moment).
4. Recover per-point noise stds `ϵᵢ = (max(0, μ_2(xᵢ)) · s_v)^(1/v)`.
5. Refit the signal GP with the recovered diagonal noise to get the final posterior.

`loo_correct`: `μ_1(xᵢ)` is `gp_1`'s own posterior mean at its own training points, so
the raw `rᵢ` has variance `ϵ²(1−Hᵢᵢ)`, not `ϵ²`. The studentized residual has variance
`ϵ²` exactly under `gp_1`'s model and stays Gaussian, so `s_v` applies to it unchanged.
Zhang & Ni (2020) do not correct for this. On synthetic data with `N=100` it moves 90%
held-out coverage from 0.888 to 0.900. Pass `loo_correct=false` for the paper's raw
residual. See `docs/src/coupled_noise.md` §4 for the derivation and its limits.

Defaults to `SEKernel()`, like [`fit(::Type{AbstractHomoscedasticGP})`](@ref) — see
that docstring for why the higher-level constructors default to `Matern52Kernel()` instead.
"""
function fit(
        ::Type{AbstractImprovedMLHGP},
        X_raw::_GPInput,
        y::AbstractVector{<:Real};
        v::Int = 1,
        loo_correct::Bool = true,
        init_params::NamedTuple = NamedTuple(),
        kernel::Kernel = SEKernel(),
        jitter::Real = 1.0e-9,
        max_jitter::Real = 1.0e-3,
        kwargs...
)
    X_mat = _to_colmajor(X_raw)
    X = ColVecs(X_mat)   # wrap once; never re-wrapped inside primitives
    T = promote_type(eltype(X_mat), eltype(y))
    max_jitter = T(max_jitter)
    s_v = T(correction_factor(v))

    # Step 1: GP1 — standard homoscedastic fit on signal
    gp_1 = fit(AbstractHomoscedasticGP, X, y; init_params = init_params,
        kernel = kernel, jitter = jitter, max_jitter = max_jitter, kwargs...)

    # Step 2: pseudo-targets zᵢ ≔ |rᵢ|ᵛ
    # gp_1's kernel may return Float64 at these points (see `_as_eltype`); without the
    # cast, gp_2 would be fit at the wrong precision, breaking `SOImprovedMLHGP`'s same-T
    # requirement.
    μ_y = _as_eltype(T, mean(gp_1.ρ(X)))
    r = T.(y .- μ_y)
    if loo_correct
        hat = T.(_hat_diag(gp_1.ρ, T.(gp_1.θ.ϵ) .^ 2))
        r = vec(_studentize_residual(reshape(r, 1, :), reshape(hat, 1, :)))
    end
    z = abs.(r) .^ v

    # Step 3: GP2 — standard homoscedastic fit on pseudo-targets
    gp_2 = fit(AbstractHomoscedasticGP, X, z; init_params = init_params,
        kernel = kernel, jitter = jitter, max_jitter = max_jitter, kwargs...)

    # Step 4: heteroscedastic noise at training points
    μ_z = _as_eltype(T, mean(gp_2.ρ(X)))
    ϵ = sqrt.(moment_to_noise_var(μ_z, v, s_v))

    # Step 5: refit signal with diagonal het noise
    θ_f = (gp_1.θ..., ϵ = ϵ)
    # Try jitter=0 first. Only absorb jitter into ϵ if Cholesky required it.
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
    signal = SOHomoscedasticGP{T, P}(ρ_f, θ_f, T(lml_f), kernel, Xt, yt)

    return SOImprovedMLHGP(signal, gp_2, v)
end

## SO noise-spec dispatcher ##

function _fit_so(::Homoscedastic, X::_GPInput, y::AbstractVector{<:Real}; kwargs...)
    fit(AbstractHomoscedasticGP, X, y; kwargs...)
end
function _fit_so(s::MLHGP, X::_GPInput, y::AbstractVector{<:Real}; kwargs...)
    fit(AbstractMLHGP, X, y; max_iter = s.max_iter, tol = s.tol, refit = s.refit, kwargs...)
end
function _fit_so(s::ImprovedMLHGP, X::_GPInput, y::AbstractVector{<:Real}; kwargs...)
    fit(AbstractImprovedMLHGP, X, y; v = s.v, loo_correct = s.loo_correct, kwargs...)
end
