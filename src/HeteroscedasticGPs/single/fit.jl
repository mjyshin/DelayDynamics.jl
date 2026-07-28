## Homoscedastic GP training ##

const θ_default = (σ = 1, l = 1, ϵ = 1.0e-1)

"""
    fit(::Type{AbstractHomoscedasticGP}, X, y; θ_init=NamedTuple(), kernel=SEKernel(), δ=1e-9, δ_max=1e-3, kwargs...)

Train a single-output homoscedastic GP on inputs `X` and targets `y` (`n`).
Returns a [`SOHomoscedasticGP`](@ref).

`X` can be `ColVecs(M)` (column-major, P×n), `RowVecs(M)` (row-major, n×P), or a plain
`AbstractMatrix` (column-major assumed, with an ambiguity warning).

`δ` is the initial jitter added to the diagonal of the kernel matrix. If Cholesky
factorization fails, the jitter increases by 10× each retry, until it succeeds or
`δ > δ_max`.

Note: this low-level entry point defaults to `SEKernel()`. The higher-level
`Propagator`/`Decoder`/`Dynamics` constructors default to `Matern52Kernel()` instead.
This better reflects that real dynamics are only finitely differentiable. Pass
`kernel=` explicitly here if you want that default too.
"""
function fit(
        ::Type{AbstractHomoscedasticGP},
        X_raw::_GPInput,
        y::AbstractVector{<:Real};
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = SEKernel(),
        δ::Real = 1.0e-9,
        δ_max::Real = 1.0e-3,
        kwargs...
)
    X_mat = _to_colmajor(X_raw)
    X = ColVecs(X_mat)   # wrap once; passed to all internal GP calls — never re-wrapped
    P = size(X_mat, 1)
    # Working precision is driven by the DATA, not by the (possibly Float64) literal
    # defaults on θ_init/δ/δ_max below — every one of those gets narrowed to T here so a
    # Float32 X/y fits and predicts entirely in Float32 (no silent Float64 promotion).
    T = promote_type(eltype(X_mat), eltype(y))
    δ = T(δ)
    δ_max = T(δ_max)
    θ_init = (; θ_default..., θ_init...)
    θ_init = (
        σ = positive(T(θ_init.σ)),
        l = positive(T.(fill(θ_init.l, P))),
        ϵ = positive(T(θ_init.ϵ)),
        m = fixed(zero(T))
    )

    # Standardize targets for stable optimization.
    # s_eff = 1 when std(y) = 0 exactly (constant targets) to avoid 0/0;
    # for any std(y) > 0, σ/ϵ ratio is preserved after de-standardization so
    # covariance condition number is unaffected by how small s_y is.
    m_y = mean(y)
    s_y = std(y)
    s_eff = iszero(s_y) ? one(T) : s_y
    ỹ = (y .- m_y) ./ s_eff

    θ_opt = first(
        _fit_with_jitter(δ, δ_max) do δ_curr
        J = θ -> loss(kernel, θ, X, ỹ, δ_curr)
        θ, result = optimize_loss(J, θ_init; kwargs...)
        # `optimize_loss`'s inner `fg!` now absorbs transient Cholesky failures at
        # line-search trial points (returns Inf instead of throwing — see core.jl), so
        # `Optim.optimize` can return normally even when it never found a usable point:
        # e.g. every step direction from θ_init leads only into infeasible territory, so
        # `LineSearches.LineSearchException` fires, `Optim.jl` catches it internally, and
        # LBFGS just stops. Without this check that non-finite/failed result would be
        # accepted silently as if it were a good fit. Route it into the same jitter-escalation
        # path as an explicit Cholesky failure instead.
        isfinite(result.minimum) || throw(LinearAlgebra.PosDefException(0))
        (θ..., ϵ = sqrt(θ.ϵ^2 + δ_curr))    # absorb jitter into noise
    end
    )

    θ_opt = (θ_opt..., σ = θ_opt.σ * s_eff, ϵ = θ_opt.ϵ * s_eff, m = m_y)

    ρ_post, δ_used = _fit_with_jitter(zero(T), δ_max) do δ_curr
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
    fit(::Type{AbstractMLHGP}, X, y; max_iter=20, tol=1e-4, θ_init=NamedTuple(),
        kernel=SEKernel(), δ=1e-9, δ_max=1e-3, kwargs...)

Train an AbstractMLHGP (Kersting et al. 2007) using the EM-like loop in Algorithm 1.
Returns a [`SOMLHGP`](@ref).

`X` can be `ColVecs(M)`, `RowVecs(M)`, or a plain `AbstractMatrix` (column-major
assumed, with an ambiguity warning).

Algorithm per iteration:
1. Get posterior mean `μ_y` and latent variance `σ²_f` from the current signal GP.
2. LOO-correct the residual `r = y − μ_y` (see [`_hat_diag`](@ref)/
   [`_loo_correct_residual`](@ref)): `μ_y` is the signal GP's own posterior mean at its
   own training points, so `r` is attenuated by each point's hat-matrix leverage `H_ii`
   before this correction. Form `g²ᵢ = ½[rᵢ² + σ²_fi + ϵ²_i]` from the corrected `r`, then
   `zᵢ = log(max(g²ᵢ, ϵ))`.
3. Fit a noise GP on `(X, z)`.
4. Predict `g̃²ᵢ = max(0, exp(μ_z(xᵢ)))` at training points.
5. Refit the signal GP with diagonal noise `Diagonal(g̃²)`.
6. Convergence: `‖log.(g̃²_new) − log.(g̃²_prev)‖ / (‖log.(g̃²_prev)‖ + ϵ) < tol`.

Stops after `max_iter` iterations regardless of convergence.

Step 2's LOO correction is not in Kersting et al. (2007) — see
`docs/src/correlated_heteroscedastic_derivation.md` §5 for why it's needed anyway (the
paper's own `σ²_fi+ϵ²_i` term happens to *partly* offset the same bias, by an unrelated
argument, but not fully), the empirical evidence for applying it here, and this fix's
known limits.

Note: this low-level entry point defaults to `SEKernel()`. The higher-level
`Propagator`/`Decoder`/`Dynamics` constructors default to `Matern52Kernel()` instead.
This better reflects that real dynamics are only finitely differentiable. Pass
`kernel=` explicitly here if you want that default too.
"""
function fit(
        ::Type{AbstractMLHGP},
        X_raw::_GPInput,
        y::AbstractVector{<:Real};
        max_iter::Int = 20,
        tol::Real = 1.0e-4,
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = SEKernel(),
        δ::Real = 1.0e-9,
        δ_max::Real = 1.0e-3,
        kwargs...
)
    max_iter ≥ 1 ||
        throw(ArgumentError("MLHGP requires max_iter ≥ 1 (got $max_iter); the EM loop must run at least once to fit the noise GP"))
    X_mat = _to_colmajor(X_raw)
    X = ColVecs(X_mat)   # wrap once; never re-wrapped inside primitives
    n = length(y)
    T = promote_type(eltype(X_mat), eltype(y))
    δ_max = T(δ_max)
    P = size(X_mat, 1)

    # Iteration 0: initial homoscedastic signal GP
    gp_1 = fit(AbstractHomoscedasticGP, X, y; θ_init = θ_init,
        kernel = kernel, δ = δ, δ_max = δ_max, kwargs...)
    θ_f = gp_1.θ
    # Per-point noise for iteration 0: scalar ϵ broadcast to vector
    ϵ² = fill(θ_f.ϵ^2, n)

    gp_2 = gp_1   # placeholder; will be overwritten after first noise-GP fit
    g̃² = ϵ²

    for _ in 1:max_iter
        g̃²_prev = g̃²

        # Step 1-2: predictive variance at training points
        # Use AbstractGPs directly for latent-only σ²_f. Then add per-point ϵ² explicitly
        # so the formula is correct regardless of θ_f.ϵ being scalar or vector.
        # Use an explicit T-typed jitter. AbstractGPs' bare `gp_1.ρ(X)` defaults to a
        # hardcoded `Float64` `1e-18`, which would silently promote σ²_f (and everything
        # downstream) to Float64, even when fitting in Float32. That guards against
        # AbstractGPs' own default. But re-evaluating the KERNEL itself at these query
        # points can independently leak Float64 too (e.g. Matern32Kernel's bare `sqrt(3)`
        # does not preserve input eltype). So μ_y/σ²_f are force-cast back to T as well.
        # Otherwise `z` below would silently go Float64, and the gp_2 fit two lines down
        # would break the `SOMLHGP(::SOHomoscedasticGP{T,P}, ::SOHomoscedasticGP{T,P})`
        # same-T requirement.
        μ_y, σ²_f = AbstractGPs.mean_and_var(gp_1.ρ(X, T(1.0e-18)))
        μ_y = T.(μ_y)
        σ²_f = T.(σ²_f)
        σ²_y = σ²_f .+ ϵ²

        # LOO-correct the residual before squaring it into g² (see this function's
        # docstring §2, and correlated_heteroscedastic_derivation.md §5): μ_y is gp_1's
        # own posterior mean at its own training points, so `y - μ_y` is attenuated by
        # each point's hat-matrix leverage before this correction.
        r = T.(y .- μ_y)
        hat = T.(_hat_diag(gp_1.ρ, T.(gp_1.θ.ϵ) .^ 2))
        r = vec(_loo_correct_residual(reshape(r, 1, :), reshape(hat, 1, :)))

        g² = @. (abs2(r) + σ²_y) / 2
        z = log.(max.(g², eps(eltype(g²))))

        # Step 3: noise GP on log noise variances
        gp_2 = fit(AbstractHomoscedasticGP, X, z; θ_init = θ_init,
            kernel = kernel, δ = δ, δ_max = δ_max, kwargs...)

        # Step 4: most likely noise at training points
        g̃² = T.(max.(0, exp.(mean(gp_2.ρ(X)))))

        # Step 5: refit signal with diagonal het noise. θ.ϵ is a STD everywhere else in
        # this module (single/types.jl:7, build_het_post's θ.ϵ.^2) — g̃² is a variance,
        # so it must be square-rooted here. (Pre-existing bug, found while validating the
        # LOO correction above: this line previously assigned the raw variance `g̃²`
        # directly to `ϵ`, so `build_het_post`'s `Diagonal(θ.ϵ.^2 .+ δ)` squared it a
        # second time — every EM iteration after the first was fit against `g̃²²`.)
        θ_f = (gp_1.θ..., ϵ = sqrt.(g̃²))
        # Try δ=0 first. Only absorb jitter into ϵ if Cholesky required it.
        ρ_f, δ_used = _fit_with_jitter(zero(T), δ_max) do δ_curr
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
        T_elem = eltype(g̃²)
        rel_change = norm(log.(g̃²) .- log.(g̃²_prev)) /
                     (norm(log.(g̃²_prev)) + eps(T_elem))
        rel_change < tol && break
    end

    return SOMLHGP(gp_1, gp_2)
end

## Improved AbstractMLHGP training ##

"""
    fit(::Type{AbstractImprovedMLHGP}, X, y; v=1, loo_correct=false, θ_init=NamedTuple(),
        kernel=SEKernel(), δ=1e-9, δ_max=1e-3, kwargs...)

Train an improved-AbstractMLHGP heteroscedastic GP (Zhang & Ni 2020) on inputs `X` and
targets `y` (`n`). Returns a [`SOImprovedMLHGP`](@ref).

`X` can be `ColVecs(M)`, `RowVecs(M)`, or a plain `AbstractMatrix` (column-major
assumed, with an ambiguity warning).

Algorithm:
1. Fit a signal GP `gp_1` on `(X, y)` (homoscedastic).
2. Form pseudo-targets `zᵢ = |rᵢ|ᵛ` from the residual `rᵢ = yᵢ − μ_1(xᵢ)`. If
   `loo_correct=true`, `r` is first rescaled by the exact leave-one-out correction (see
   [`_hat_diag`](@ref)/[`_loo_correct_residual`](@ref)) before the `v`-th power. Off by
   default — see below.
3. Fit a noise GP `gp_2` on `(X, z)` (homoscedastic, models the absolute `v`-th moment).
4. Recover per-point noise stds `ϵᵢ = (max(0, μ_2(xᵢ)) · s_v)^(1/v)`.
5. Refit the signal GP with the recovered diagonal noise to get the final posterior.

`loo_correct`: `μ_1(xᵢ)` is `gp_1`'s own posterior mean at its own training points, so
`rᵢ` is attenuated by that point's hat-matrix leverage — the same mechanism documented
for [`fit(::Type{AbstractMLHGP})`](@ref)'s `g²` and for the multi-output residual-PCA
noise model (`docs/src/correlated_heteroscedastic_derivation.md` §1.5). Unlike those two,
correcting for it here does **not** reliably help: it clearly reduces bias when the true
noise is close to constant, but in the one heteroscedastic-ground-truth regime tested so
far, it made the recovered noise *function* worse (higher RMSE against the true `σ(x)`)
even though it improved the bias in the highest-noise region. Off by default until that's
better understood — see §5 of the derivation doc for the numbers and what a resolved
version would need. Pass `loo_correct=true` to opt in.

Note: this low-level entry point defaults to `SEKernel()`. The higher-level
`Propagator`/`Decoder`/`Dynamics` constructors default to `Matern52Kernel()` instead.
This better reflects that real dynamics are only finitely differentiable. Pass
`kernel=` explicitly here if you want that default too.
"""
function fit(
        ::Type{AbstractImprovedMLHGP},
        X_raw::_GPInput,
        y::AbstractVector{<:Real};
        v::Int = 1,
        loo_correct::Bool = false,
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = SEKernel(),
        δ::Real = 1.0e-9,
        δ_max::Real = 1.0e-3,
        kwargs...
)
    X_mat = _to_colmajor(X_raw)
    X = ColVecs(X_mat)   # wrap once; never re-wrapped inside primitives
    T = promote_type(eltype(X_mat), eltype(y))
    δ_max = T(δ_max)
    s_v = T(correction_factor(v))

    # Step 1: GP1 — standard homoscedastic fit on signal
    gp_1 = fit(AbstractHomoscedasticGP, X, y; θ_init = θ_init,
        kernel = kernel, δ = δ, δ_max = δ_max, kwargs...)

    # Step 2: pseudo-targets zᵢ ≔ |rᵢ|ᵛ
    # `T.(...)`: gp_1's kernel may not preserve T when re-evaluated at these query points
    # (e.g. Matern32Kernel's bare `sqrt(3)` always evaluates in Float64). Without this
    # cast, z could silently become Float64, and gp_2 below would be fit at the wrong
    # precision. That would break the
    # `SOImprovedMLHGP(::SOHomoscedasticGP{T,P}, ::SOHomoscedasticGP{T,P})` same-T
    # requirement.
    μ_y = T.(mean(gp_1.ρ(X)))
    r = T.(y .- μ_y)
    if loo_correct
        hat = T.(_hat_diag(gp_1.ρ, T.(gp_1.θ.ϵ) .^ 2))
        r = vec(_loo_correct_residual(reshape(r, 1, :), reshape(hat, 1, :)))
    end
    z = abs.(r) .^ v

    # Step 3: GP2 — standard homoscedastic fit on pseudo-targets
    gp_2 = fit(AbstractHomoscedasticGP, X, z; θ_init = θ_init,
        kernel = kernel, δ = δ, δ_max = δ_max, kwargs...)

    # Step 4: heteroscedastic noise at training points
    μ_z = T.(mean(gp_2.ρ(X)))
    ϵ = sqrt.(moment_to_noise_var(μ_z, v, s_v))

    # Step 5: refit signal with diagonal het noise
    θ_f = (gp_1.θ..., ϵ = ϵ)
    # Try δ=0 first. Only absorb jitter into ϵ if Cholesky required it.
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

## SO noise-spec dispatcher ##

function _fit_so(::Homoscedastic, X::_GPInput, y::AbstractVector{<:Real}; kwargs...)
    fit(AbstractHomoscedasticGP, X, y; kwargs...)
end
function _fit_so(s::MLHGP, X::_GPInput, y::AbstractVector{<:Real}; kwargs...)
    fit(AbstractMLHGP, X, y; max_iter = s.max_iter, tol = s.tol, kwargs...)
end
function _fit_so(s::ImprovedMLHGP, X::_GPInput, y::AbstractVector{<:Real}; kwargs...)
    fit(AbstractImprovedMLHGP, X, y; v = s.v, loo_correct = s.loo_correct, kwargs...)
end
