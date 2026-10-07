# A scalar GP f observed only through its gradient (along a subset `dims` of the inputs).
#
# Why script-local: no maintained Julia package supports derivative observations
# (notes/quasipotential_log.md, 2026-10-07). The interface follows KernelFunctions.jl draft
# PR #508: a point `DiffPt(x, a)` stands for ∂ₐf(x) (`a = 0` for f(x) itself), and the
# covariance of two such points is `kcov(k, p, q) = ∂ₐ∂′_b k(x, y)`. If the PR merges, its
# version replaces `kcov`.
#
# Two implementations of `kcov`:
#   - generic: any KernelFunctions kernel, derivatives by ForwardDiff on the kernel evaluation;
#   - closed form for σ²·SE with ARD lengthscales l (the fast path used in fitting):
#       k = σ² exp(−½ Σ (xₐ − yₐ)²/lₐ²),   rₐ = (xₐ − yₐ)/lₐ²
#       Cov(f(x), ∂_b f(y))      = k r_b
#       Cov(∂ₐf(x), ∂_b f(y))   = k (δₐ_b/lₐ² − rₐ r_b)
# `check_kcov` tests one against the other.
#
# Hyperparameters (log σ, log l, log noise) are fitted by Nelder–Mead on the log marginal
# likelihood: only m + 2 numbers, and no AD through `cholesky`.

using KernelFunctions, ForwardDiff, Optim, LinearAlgebra, Statistics, Random
BLAS.set_num_threads(1)

struct DiffPt{V <: AbstractVector}
    x::V
    partial::Int        # 0: f(x); a > 0: ∂ₐf(x)
end

# Generic covariance by AD on the base kernel
function kcov(k::Kernel, p::DiffPt, q::DiffPt)
    e(n, a, T) = [T(i == a) for i in 1:n]
    n = length(p.x)
    if p.partial == 0 && q.partial == 0
        return k(p.x, q.x)
    elseif p.partial == 0
        return ForwardDiff.derivative(s -> k(p.x, q.x + s * e(n, q.partial, typeof(s))), 0.0)
    elseif q.partial == 0
        return ForwardDiff.derivative(t -> k(p.x + t * e(n, p.partial, typeof(t)), q.x), 0.0)
    else
        return ForwardDiff.derivative(
            t -> ForwardDiff.derivative(
                s -> k(p.x + t * e(n, p.partial, typeof(t)), q.x + s * e(n, q.partial, typeof(s))),
                0.0),
            0.0)
    end
end

se_kernel(σ, l) = σ^2 * (SqExponentialKernel() ∘ ARDTransform(1 ./ l))

# Closed form for σ²·SE-ARD, same convention as `kcov`
function kcov_se(σ, l, p::DiffPt, q::DiffPt)
    r = (p.x .- q.x) ./ l .^ 2
    kxy = σ^2 * exp(-0.5 * sum(abs2, (p.x .- q.x) ./ l))
    a, b = p.partial, q.partial
    a == 0 && b == 0 && return kxy
    a == 0 && return kxy * r[b]
    b == 0 && return -kxy * r[a]
    return kxy * ((a == b) / l[a]^2 - r[a] * r[b])
end

function check_kcov(; m = 3, trials = 20, rng = Xoshiro(1))
    worst = 0.0
    for _ in 1:trials
        σ, l = 0.5 + rand(rng), 0.3 .+ rand(rng, m)
        x, y = randn(rng, m), randn(rng, m)
        for a in 0:m, b in 0:m
            p, q = DiffPt(x, a), DiffPt(y, b)
            worst = max(worst, abs(kcov(se_kernel(σ, l), p, q) - kcov_se(σ, l, p, q)))
        end
    end
    return worst
end

## The model ##

struct GradGP
    σ::Float64
    l::Vector{Float64}
    noise::Float64
    X::Matrix{Float64}        # P × N inputs
    dims::Vector{Int}         # input coordinates the gradient is observed along
    α::Vector{Float64}        # (K + noise²I)⁻¹ g
    lml::Float64
end

obs_points(X, dims) = [DiffPt(X[:, i], a) for i in axes(X, 2) for a in dims]

function gram(σ, l, pts)
    N = length(pts)
    K = Matrix{Float64}(undef, N, N)
    @inbounds for j in 1:N, i in 1:j
        K[i, j] = kcov_se(σ, l, pts[i], pts[j])
    end
    return Symmetric(K, :U)
end

# `scale`: per-observation multiplier of the noise variance (all ones = homoscedastic)
function gradgp_lml(θ, pts, g, scale = ones(length(g)))
    m = length(θ) - 2
    σ, l, noise = exp(θ[1]), exp.(θ[2:(m + 1)]), exp(θ[end])
    C = cholesky(gram(σ, l, pts) + Diagonal(noise^2 .* scale .+ 1e-8); check = false)
    issuccess(C) || return -Inf
    α = C \ g
    return -0.5 * dot(g, α) - sum(log, diag(C.U)) - 0.5 * length(g) * log(2π)
end

"""
    fit_gradgp(X, G; dims = axes(X, 1), noise_floor = 1e-3, noise_scale = nothing,
               fixed_l = nothing, l_range = (0.05, 50), starts = (0.5, 1.0, 2.0)) -> GradGP

`X` (P × N) inputs; `G` (length(dims) × N) observed gradients of f along `dims`.
`noise_scale` (length N): per-point multiplier of the observation-noise variance, for
gradients that are not equally reliable everywhere. Lengthscales are kept within `l_range`
times each input's standard deviation (a degenerate optimum otherwise sends one to ~0 or
~∞), and Nelder–Mead restarts from lengthscales `starts` × that standard deviation; the best
marginal likelihood wins.
"""
function fit_gradgp(X, G; dims = collect(axes(X, 1)), noise_floor = 1e-3, iterations = 400,
        fixed_l = nothing, noise_scale = nothing, l_range = (0.05, 50), starts = (0.5, 1.0, 2.0))
    pts = obs_points(X, dims)
    g = vec(G)                                   # ordered (point, dim), matching `pts`
    scale = noise_scale === nothing ? ones(length(g)) : repeat(float.(noise_scale); inner = length(dims))
    m = size(X, 1)
    sd = vec(std(X; dims = 2))
    lo, hi = log.(l_range[1] .* sd), log.(l_range[2] .* sd)
    # With `fixed_l`, only log σ and log noise are optimized
    full(θ) = fixed_l === nothing ? vcat(θ[1], clamp.(θ[2:(m + 1)], lo, hi), θ[end]) :
              vcat(θ[1], log.(fixed_l), θ[2])
    best = nothing
    for c in (fixed_l === nothing ? starts : (1.0,))
        l0 = fixed_l === nothing ? c .* sd : collect(float.(fixed_l))
        σ0 = std(g) * mean(l0[dims])
        θ0 = fixed_l === nothing ? vcat(log(σ0), log.(l0), log(0.3std(g))) : [log(σ0), log(0.3std(g))]
        res = optimize(θ -> -gradgp_lml(full(θ), pts, g, scale), θ0, NelderMead(),
            Optim.Options(; iterations, g_tol = 1e-6))
        (best === nothing || Optim.minimum(res) < Optim.minimum(best)) && (best = res)
    end
    θ = full(Optim.minimizer(best))
    σ, l, noise = exp(θ[1]), exp.(θ[2:(m + 1)]), max(exp(θ[end]), noise_floor * std(g))
    α = cholesky(gram(σ, l, pts) + Diagonal(noise^2 .* scale .+ 1e-8)) \ g
    return GradGP(σ, l, noise, Matrix{Float64}(X), collect(dims), α, -Optim.minimum(best))
end

# Posterior mean of f (a = 0) or ∂ₐf at x
function gp_predict(gp::GradGP, x::AbstractVector, a::Int = 0)
    p = DiffPt(collect(float.(x)), a)
    s = 0.0
    k = 0
    for i in axes(gp.X, 2), b in gp.dims
        k += 1
        s += kcov_se(gp.σ, gp.l, p, DiffPt(gp.X[:, i], b)) * gp.α[k]
    end
    return s
end
gp_predict_grad(gp::GradGP, x) = [gp_predict(gp, x, a) for a in gp.dims]

# Relative error up to an additive constant (only differences of a potential mean anything).
# With `groups`, one constant per group (e.g. per week: U(z̃ | w) is fixed only up to c(w)).
function relerr_upto_const(est, tru; groups = fill(1, length(est)))
    e, t = float.(collect(est)), float.(collect(tru))
    for g in unique(groups)
        k = groups .== g
        e[k] .-= mean(e[k])
        t[k] .-= mean(t[k])
    end
    return sqrt(sum(abs2, e - t) / sum(abs2, t))
end

if abspath(PROGRAM_FILE) == @__FILE__
    println("max |AD − closed form| over kernel derivatives: ", check_kcov())
    # Synthetic check: f(x) = sin(x₁) + 0.5x₂², noisy gradients at 300 points
    rng = Xoshiro(2)
    X = randn(rng, 2, 300)
    f(x) = sin(x[1]) + 0.5x[2]^2
    G = reduce(hcat, [[cos(x[1]), x[2]] .+ 0.05 .* randn(rng, 2) for x in eachcol(X)])
    gp = fit_gradgp(X, G)
    Xt = randn(rng, 2, 300)
    println("synthetic f: relative error up to a constant = ",
        round(relerr_upto_const([gp_predict(gp, x) for x in eachcol(Xt)], [f(x) for x in eachcol(Xt)]); digits = 4),
        "  (σ = $(round(gp.σ; digits = 2)), l = $(round.(gp.l; digits = 2)), noise = $(round(gp.noise; digits = 3)))")
end
