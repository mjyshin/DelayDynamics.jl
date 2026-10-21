## Public fit targets ##

"""
    fit(HomoscedasticGP, X, y; kwargs...) -> HomoscedasticGP

Fit a single-output homoscedastic GP on inputs `X` and targets `y` (`n`) by maximizing
the log marginal likelihood with LBFGS.

```julia
fit(HomoscedasticGP, X, y; init_params = NamedTuple(), kernel = SEKernel(), jitter = 1e-9,
    max_jitter = 1e-3, optimizer = default_optimizer, autodiff = AutoZygote(),
    iterations = 1_000, g_tol = nothing, show_trace = false)
```

`X` is `ColVecs(M)` (P×n), `RowVecs(M)` (n×P), a vector of points, or a plain matrix
(column-major assumed, with an ambiguity warning).

- `init_params`: starting `σ`, `l`, `ϵ` (defaults `1`, `1`, `0.1`); `l` is a scalar or a length-`P` vector.
- `kernel`: the KernelFunctions.jl base kernel, scaled by `σ²` and lengthscale `l`.
- `jitter`: initial diagonal jitter; it rises 10× per Cholesky failure up to `max_jitter`.
- `optimizer`: the Optim.jl optimizer.
- `autodiff`: a reverse-mode DifferentiationInterface backend; others work once their package is loaded.
- `iterations`, `show_trace`: passed to `Optim.Options`.
- `g_tol`: LBFGS gradient tolerance; `nothing` means [`default_g_tol`](@ref)`(n)`.

!!! warning
    If LBFGS stops before convergence (for example at the `iterations` limit), the fit
    returns the last iterate and logs one warning per session.

The `Propagator`/`Decoder` constructors default to `Matern52Kernel()` instead of `SEKernel()`.
"""
function fit(::Type{HomoscedasticGP}, X::_GPInput, y::AbstractVector{<:Real}; kwargs...)
    _fit(Homoscedastic(), X, y; kwargs...)
end

"""
    fit(HeteroscedasticGP, X, y; noise = ImprovedMLHGP(), kwargs...) -> HeteroscedasticGP

Fit a single-output heteroscedastic GP with the algorithm `noise`, an [`MLHGP`](@ref) or an
[`ImprovedMLHGP`](@ref). `X`, `y` and the other keywords are as for
`fit(HomoscedasticGP, …)`; they configure every component GP fit.
"""
function fit(::Type{HeteroscedasticGP}, X::_GPInput, y::AbstractVector{<:Real};
        noise::AbstractNoiseModel = ImprovedMLHGP(), kwargs...)
    _fit(_check_het_noise(noise), X, y; kwargs...)
end

_check_het_noise(noise::Union{MLHGP, ImprovedMLHGP}) = noise
function _check_het_noise(::Homoscedastic)
    throw(ArgumentError("`fit(HeteroscedasticGP, …)` needs `noise = MLHGP()` or " *
                        "`ImprovedMLHGP()`; use `fit(HomoscedasticGP, …)` for constant noise"))
end

## Homoscedastic GP training ##

const θ_default = (σ = 1, l = 1, ϵ = 1.0e-1)

# Per-input std of the training inputs (`P × n`); 1 for a constant input
function _input_scale(X::AbstractMatrix)
    s = vec(Statistics.std(X; dims = 2))
    return map(x -> iszero(x) || !isfinite(x) ? one(x) : x, s)
end

# Lengthscale parameter: free and positive, or bounded below per input by `l_floor`
# (ParameterHandling's `positive(val, exp, ε)` has the value `exp(u) + ε`). The start is
# moved above the floor (at least 1.5 × floor) so the inverse transform is defined.
_lengthscale_param(l0, ::Nothing) = positive(l0)
function _lengthscale_param(l0, l_floor)
    fl = convert.(eltype(l0), l_floor)
    return [positive(max(l0[d], 3fl[d] / 2), exp, fl[d]) for d in eachindex(l0)]
end

"""
    _median_spacing(X) -> Vector

Median of `|x_id − x_jd|` over pairs of training inputs, per input `d` (`X` is `P × n`).
Uses at most 400 evenly spaced points, so the cost stays below 80 000 pairs.
"""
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

function _fit(
        ::Homoscedastic,
        X_raw::_GPInput,
        y::AbstractVector{<:Real};
        init_params::NamedTuple = NamedTuple(),
        kernel::Kernel = SEKernel(),
        jitter::Real = 1.0e-9,
        max_jitter::Real = 1.0e-3,
        l_floor::Union{Nothing, AbstractVector{<:Real}} = nothing,
        kwargs...
)
    X_mat = _to_colmajor(X_raw)
    X = ColVecs(X_mat)   # wrap once; passed to all internal GP calls — never re-wrapped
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

function _fit(
        spec::MLHGP,
        X_raw::_GPInput,
        y::AbstractVector{<:Real};
        init_params::NamedTuple = NamedTuple(),
        kernel::Kernel = SEKernel(),
        jitter::Real = 1.0e-9,
        max_jitter::Real = 1.0e-3,
        kwargs...
)
    (; maxiter, tol, refit) = spec
    maxiter ≥ 1 ||
        throw(ArgumentError("MLHGP requires maxiter ≥ 1 (got $maxiter); the EM loop must run at least once to fit the noise GP"))
    refit ≥ 1 ||
        throw(ArgumentError("MLHGP requires refit ≥ 1 (got $refit); the first iteration must fit the noise GP"))
    X_mat = _to_colmajor(X_raw)
    X = ColVecs(X_mat)   # wrap once; never re-wrapped inside primitives
    n = length(y)
    T = promote_type(eltype(X_mat), eltype(y))
    max_jitter = T(max_jitter)
    P = size(X_mat, 1)

    gp_1 = _fit(Homoscedastic(), X, y; init_params = init_params,
        kernel = kernel, jitter = jitter, max_jitter = max_jitter, kwargs...)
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
            gp_2 = _fit(Homoscedastic(), X, z; init_params = init_params,
                kernel = kernel, jitter = jitter, max_jitter = max_jitter, kwargs...)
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

function _fit(
        spec::ImprovedMLHGP,
        X_raw::_GPInput,
        y::AbstractVector{<:Real};
        init_params::NamedTuple = NamedTuple(),
        kernel::Kernel = SEKernel(),
        jitter::Real = 1.0e-9,
        max_jitter::Real = 1.0e-3,
        kwargs...
)
    (; v, loo_correct) = spec
    X_mat = _to_colmajor(X_raw)
    X = ColVecs(X_mat)   # wrap once; never re-wrapped inside primitives
    T = promote_type(eltype(X_mat), eltype(y))
    max_jitter = T(max_jitter)
    s_v = T(correction_factor(v))

    # Step 1: GP1 — standard homoscedastic fit on signal
    gp_1 = _fit(Homoscedastic(), X, y; init_params = init_params,
        kernel = kernel, jitter = jitter, max_jitter = max_jitter, kwargs...)

    # Step 2: pseudo-targets zᵢ ≔ |rᵢ|ᵛ
    μ_y = mean(gp_1.ρ(X))
    r = T.(y .- μ_y)
    if loo_correct
        hat = T.(_hat_diag(gp_1.ρ, T.(gp_1.θ.ϵ) .^ 2))
        r = vec(_studentize_residual(reshape(r, 1, :), reshape(hat, 1, :)))
    end
    z = abs.(r) .^ v

    # Step 3: GP2 — standard homoscedastic fit on pseudo-targets
    gp_2 = _fit(Homoscedastic(), X, z; init_params = init_params,
        kernel = kernel, jitter = jitter, max_jitter = max_jitter,
        l_floor = _noise_l_floor(spec, X_mat), kwargs...)

    # Step 4: heteroscedastic noise at training points
    μ_z = mean(gp_2.ρ(X))
    ϵ = sqrt.(max.(moment_to_noise_var(μ_z, v, s_v), _noise_var_min(gp_2, v, s_v)))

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
