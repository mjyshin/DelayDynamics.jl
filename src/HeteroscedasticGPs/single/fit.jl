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

# BRANCH-LOCAL (investigate/lengthscale-prior), not for merge: an optional Gaussian prior on
# log lᵢ, centre 0, scale `s`, added to the optimized loss only (stored `lml` stays the data
# term). `_LPRIOR_S[] = nothing` turns it off; `_LPRIOR_NOISE[] = false` drops it from the
# noise-GP fits (signal-only arm).
const _LPRIOR_S = Ref{Union{Nothing, Float64}}(nothing)
const _LPRIOR_NOISE = Ref(true)
# BRANCH-LOCAL (investigate/linear-mean): `_LINMEAN[] = true` adds a linear term with
# scale `b` (start 0.5) to the signal GPs; the noise-GP fits never get it.
const _LINMEAN = Ref(false)
# BRANCH-LOCAL (investigate/local-optima): noise-GP lengthscale mode for ImprovedMLHGP's GP2:
# :free (current), :tie (GP1's l, fixed), :floor (l ≥ 0.5 · median pairwise |Δx_d|).
const _NOISE_L = Ref(:free)
const _FIX_L = Ref{Any}(nothing)
const _FLOOR_L = Ref{Any}(nothing)
const _FLOOR_C = Ref(0.5)               # floor constant c; also the IG mode factor
const _IG_B = Ref{Any}(nothing)         # IG(1, β_d) prior on noise-GP lengthscales (:ig)
_igpen(θ, ::Nothing) = zero(eltype(θ.l))
_igpen(θ, β) = sum(log.(θ.l) .+ β ./ θ.l)
# BRANCH-LOCAL: ImprovedMLHGP best-of-K (Zhang & Ni 2020 multi-start): GP1 and GP2 each fit
# from every start in `_STARTS[]` (init_params NamedTuples) and keep the largest own lml.
const _STARTS = Ref{Any}(nothing)
# BRANCH-LOCAL: noise-variance minimum for ImprovedMLHGP, replacing the bare max(0, ·):
# predicted noise sd ≥ 0.01 × the noise GP's global level (s_v · mean(|r|ᵛ))^(1/v).
const _CLIPFIX = Ref(false)
function _noise_min_var(noise_gp, v, s_v)
    _CLIPFIX[] || return zero(s_v)
    lvl = max(noise_gp.θ.m * s_v, zero(s_v))^(1 / v)
    return (oftype(s_v, 0.01) * lvl)^2
end
function _best_start(f, init_params)
    _STARTS[] === nothing && return f(init_params)
    fits = [f(s) for s in _STARTS[]]
    return fits[argmax([g.lml for g in fits])]
end
# BRANCH-LOCAL: k-NN floor radius r_k · sd_d (inputs standardized for the distance only)
const _KNN_K = Ref(15)
function _knn_floor(X::AbstractMatrix)
    sd = vec(Statistics.std(X; dims = 2))
    Z = X ./ sd
    k = min(_KNN_K[], size(X, 2) - 1)
    _, d = NearestNeighbors.knn(NearestNeighbors.KDTree(Z), Z, k + 1, true)
    return Statistics.median(last.(d)) .* sd
end
function _median_spacing(X::AbstractMatrix)
    n = size(X, 2)
    idx = n > 400 ? round.(Int, range(1, n; length = 400)) : (1:n)
    return [Statistics.median(abs(X[d, i] - X[d, j]) for i in idx for j in idx if i < j)
            for d in axes(X, 1)]
end
_lprior(θ, ::Nothing) = zero(eltype(θ.l))
_lprior(θ, s::Real) = sum(abs2, log.(θ.l)) / (2 * eltype(θ.l)(s)^2)

function _fit(
        ::Homoscedastic,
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
    _LINMEAN[] && (init_params = (init_params..., b = positive(T(0.5))))
    if _FIX_L[] !== nothing
        init_params = (init_params..., l = fixed(T.(_FIX_L[])))
    elseif _FLOOR_L[] !== nothing
        fl = T.(_FLOOR_L[])
        init_params = (init_params...,
            l = deferred(x -> fl .+ x, positive(max.(T.(l_init) .- fl, fl ./ 2))))
    end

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
        s_prior = _LPRIOR_S[]
        β_ig = _IG_B[]
        J = θ -> loss(kernel, θ, X, ỹ, δ_curr) + _lprior(θ, s_prior) + _igpen(θ, β_ig)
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
    :b in keys(θ_opt) && (θ_opt = (θ_opt..., b = θ_opt.b * s_eff))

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
    gp_1 = _best_start(init_params) do ip
        _fit(Homoscedastic(), X, y; init_params = ip,
            kernel = kernel, jitter = jitter, max_jitter = max_jitter, kwargs...)
    end

    # Step 2: pseudo-targets zᵢ ≔ |rᵢ|ᵛ
    μ_y = mean(gp_1.ρ(X))
    r = T.(y .- μ_y)
    if loo_correct
        hat = T.(_hat_diag(gp_1.ρ, T.(gp_1.θ.ϵ) .^ 2))
        r = vec(_studentize_residual(reshape(r, 1, :), reshape(hat, 1, :)))
    end
    z = abs.(r) .^ v

    # Step 3: GP2 — standard homoscedastic fit on pseudo-targets
    s_signal, lin_signal = _LPRIOR_S[], _LINMEAN[]
    _LPRIOR_NOISE[] || (_LPRIOR_S[] = nothing)
    _LINMEAN[] = false
    _NOISE_L[] === :tie && (_FIX_L[] = gp_1.θ.l)
    _NOISE_L[] === :floor && (_FLOOR_L[] = T(_FLOOR_C[]) .* _median_spacing(X_mat))
    _NOISE_L[] === :knn && (_FLOOR_L[] = T.(_knn_floor(X_mat)))
    _NOISE_L[] === :ig && (_IG_B[] = T(_FLOOR_C[]) .* _median_spacing(X_mat))
    gp_2 = try
        _best_start(init_params) do ip
            _fit(Homoscedastic(), X, z; init_params = ip,
                kernel = kernel, jitter = jitter, max_jitter = max_jitter, kwargs...)
        end
    finally
        _LPRIOR_S[], _LINMEAN[] = s_signal, lin_signal
        _FIX_L[], _FLOOR_L[], _IG_B[] = nothing, nothing, nothing
    end

    # Step 4: heteroscedastic noise at training points
    μ_z = mean(gp_2.ρ(X))
    ϵ = sqrt.(max.(moment_to_noise_var(μ_z, v, s_v), _noise_min_var(gp_2, v, s_v)))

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
