# Shared code for the time-indexed signal-deviation experiment (notes/season_gp_review.md §E).
#
#   model  Δu_{i+1} = u_{i+1} − u_i = f(x_i) + g(x_i, t_i) + ϵ ξ,   u = log y
#          x_i = [u_i; z_i], z_i = PCA(90%) of the delay window of u, plus the raw season week
#          (package Embedding, as the notebook pipeline); t_i = the spliced week index
#   arms   M0  k = k_f                          (package behaviour: marginal draw per step)
#          M1  k = k_f + σ_g² k_t                (l_g → ∞: f + η(t))
#          M2  k = k_f + σ_g² k_g k_t,  l_g = l_f (§3a)
#   fit    MAP: log marginal likelihood + log-normal prior on σ_g; l_t ∈ [2, 520] weeks
#   rollout f at its component posterior (mean + marginal epistemic sd per step); g drawn
#          per trajectory by sequential conditioning on the last m residuals and on the
#          trajectory's earlier draws (review §D)
#
# Delta mode only (the package default is JointMode, a delta/value mixture); homoscedastic
# noise in every arm.

using DelayDynamics, AbstractGPs, KernelFunctions, ParameterHandling, Optim, Zygote
using CSV, DataFrames, Distributions, LinearAlgebra, Random, Statistics
BLAS.set_num_threads(1)

const HGP = DelayDynamics.HeteroscedasticGPs
const RESULTS = joinpath(@__DIR__, "results")

## Data ##

const FLU_DIR = "/Users/mjyshin/Projects/pasteur/datasets/influenza/2025"
const COVID = ["2019-2020", "2020-2021", "2021-2022"]

# National, all ages; COVID seasons dropped and the rest spliced (t re-indexed contiguously)
function flu_data()
    df = CSV.read(joinpath(FLU_DIR, "Oscour_data_fixed.csv"), DataFrame; missingstring = ["NA"])
    df = df[(df.age .== "all") .& (df.region .== "National") .& .!(in.(df.season, Ref(COVID))), :]
    sort!(df, :date)
    epi = CSV.read(joinpath(FLU_DIR, "epiperiods_national_fixed.csv"), DataFrame)
    y = Float64.(df.incidence)
    all(>(0), y) || error("zero incidence: replace_zeros! is needed")
    return (; y, u = log.(y), w = Int.(df.season_week), season = String.(df.season), epi)
end

# Forecast origins: last observed index k with week in (start − 1):(end − 1), as the notebook
function flu_origins(data, s; H = 4)
    row = data.epi[data.epi.season .== s, :]
    ws = (row.season_week_start[1] - 1):(row.season_week_end[1] - 1)
    return [k for k in eachindex(data.u) if data.season[k] == s && data.w[k] in ws &&
                k + H ≤ length(data.u)]
end

## Inputs ##

# Fit the package embedding on the training rows and encode the full series with it
# (z at index i uses data ≤ i only). Returns the encoder, the inputs and the scaling.
struct Inputs
    enc::Any
    d::Int
    week::Symbol               # season-week covariate: :raw (w), :none, :cos (cos, sin of 2πw/52)
    Xraw::Matrix{Float64}      # (1 + dim z) × n, column i ↔ index i (NaN before d)
    μx::Vector{Float64}
    sx::Vector{Float64}
end

# Encoder input rows [u; covariate rows] at indices `idx`, as an n × rows matrix
function enc_rows(u, w, week)
    week == :raw && return hcat(u, Float64.(w))
    week == :none && return reshape(collect(u), :, 1)
    week == :cos && return hcat(u, cos.(2π .* w ./ 52), sin.(2π .* w ./ 52))
    throw(ArgumentError("week = $week"))
end

function make_inputs(data, n_tr, d; week = :raw)
    Ytr = StateSpaceSet(enc_rows(data.u[1:n_tr], data.w[1:n_tr], week))
    emb = Embedding(Ytr, d; delay = 1, reduce_delay = PCAReducer(pratio = 0.9))
    enc = emb.encoder
    Z = Matrix(predict(enc, StateSpaceSet(enc_rows(data.u, data.w, week))))'   # P_z × (n − d + 1)
    n = length(data.u)
    Xraw = fill(NaN, 1 + size(Z, 1), n)
    Xraw[1, d:n] .= data.u[d:n]
    Xraw[2:end, d:n] .= Z
    tr = d:(n_tr - 1)
    μx = vec(mean(Xraw[:, tr]; dims = 2))
    sx = vec(std(Xraw[:, tr]; dims = 2))
    return Inputs(enc, d, week, Xraw, μx, sx)
end

nphase(inp::Inputs) = size(inp.Xraw, 1)

# Standardized GP input at index i, with the time row appended
gp_input(inp::Inputs, i) = vcat((inp.Xraw[:, i] .- inp.μx) ./ inp.sx, Float64(i))

# Raw input for a trajectory window `uwin` (length d) ending at index i
function window_input(inp::Inputs, data, uwin, i)
    W = enc_rows(uwin, data.w[(i - inp.d + 1):i], inp.week)            # d × rows
    z = Matrix(predict(inp.enc, StateSpaceSet(W)))[end, :]
    return vcat((vcat(uwin[end], z) .- inp.μx) ./ inp.sx, Float64(i))
end

## Kernels ##

kz(θ, P) = Matern52Kernel() ∘ (ARDTransform(inv.(θ.l)) ∘ SelectTransform(1:P))
kt(θ, P) = Matern52Kernel() ∘ (ScaleTransform(inv(θ.l_t)) ∘ SelectTransform([P + 1]))

kf(θ, P) = θ.σ^2 * kz(θ, P)
kg(::Val{:M1}, θ, P) = θ.σ_g^2 * kt(θ, P)
kg(::Val{:M2}, θ, P) = θ.σ_g^2 * (kz(θ, P) * kt(θ, P))
kfull(::Val{:M0}, θ, P) = kf(θ, P)
kfull(::Val{:K1}, θ, P) = kf(θ, P) + θ.σ_lin^2 * (LinearKernel() ∘ SelectTransform(1:P))
kfull(::Val{:K2}, θ, P) = θ.σ^2 * (RationalQuadraticKernel(; α = θ.α) ∘ (ARDTransform(inv.(θ.l)) ∘ SelectTransform(1:P)))
kfull(arm::Val, θ, P) = kf(θ, P) + kg(arm, θ, P)
has_g(arm::Symbol) = arm in (:M1, :M2)

const PRIOR_σg = LogNormal(log(0.2), 1.0)      # on the standardized target scale
const LT_BOUNDS = (2.0, 520.0)                  # weeks

function θ_init(::Val{:M0}, P; θ0 = nothing)
    θ0 === nothing && return (σ = positive(1.0), l = positive(ones(P)), ϵ = positive(0.1))
    return (σ = positive(θ0.σ), l = positive(copy(θ0.l)), ϵ = positive(θ0.ϵ))
end
θ_init(::Val{:K1}, P; θ0 = nothing, kw...) = (θ_init(Val(:M0), P; θ0)..., σ_lin = positive(0.1))
θ_init(::Val{:K2}, P; θ0 = nothing, kw...) = (θ_init(Val(:M0), P; θ0)..., α = positive(1.0))
function θ_init(::Val, P; θ0 = nothing, σ_g = 0.2, l_t = 10.0)
    base = θ_init(Val(:M0), P; θ0)
    return (base..., σ_g = positive(σ_g), l_t = bounded(l_t, LT_BOUNDS...))
end

logprior(::Union{Val{:M0}, Val{:K1}, Val{:K2}}, θ) = 0.0
logprior(::Val, θ) = logpdf(PRIOR_σg, θ.σ_g)

## Fit ##

struct GPFit
    arm::Symbol
    θ::NamedTuple
    post::Any                  # AbstractGPs posterior of the full model (standardized target)
    postf::Any                 # component posterior of f
    X::Matrix{Float64}
    ỹ::Vector{Float64}
    mΔ::Float64
    sΔ::Float64
    P::Int
    nlp::Float64               # negative log posterior at the optimum
    iters::Int
end

# Training pairs: x_i ↦ Δu_{i+1} for i in rows
function training_set(inp::Inputs, data, rows)
    X = reduce(hcat, gp_input(inp, i) for i in rows)
    Δ = [data.u[i + 1] - data.u[i] for i in rows]
    return X, Δ
end

function fit_arm(arm::Symbol, X::Matrix{Float64}, Δ::Vector{Float64}; θ0 = nothing,
        σ_g = 0.2, l_t = 10.0, fixed_θ = nothing)
    P = size(X, 1) - 1
    A = Val(arm)
    mΔ, sΔ = mean(Δ), std(Δ)
    ỹ = (Δ .- mΔ) ./ sΔ
    x = ColVecs(X)
    nlp(θ, δ) = -logpdf(GP(kfull(A, θ, P))(x, θ.ϵ^2 + δ), ỹ) - logprior(A, θ)
    iters = 0
    if fixed_θ === nothing
        init = arm == :M0 ? θ_init(A, P; θ0) : θ_init(A, P; θ0, σ_g, l_t)
        θ, _ = HGP._fit_with_jitter(1.0e-9, 1.0e-3) do δ
            θ, res = HGP.optimize_loss(θ -> nlp(θ, δ), init; g_tol = HGP.default_g_tol(length(ỹ)))
            isfinite(res.minimum) || throw(LinearAlgebra.PosDefException(0))
            iters = Optim.iterations(res)
            (θ..., ϵ = sqrt(θ.ϵ^2 + δ))
        end
    else
        θ = fixed_θ
    end
    k = kfull(A, θ, P)
    post = posterior(GP(k)(x, θ.ϵ^2), ỹ)
    postf = AbstractGPs.PosteriorGP(GP(has_g(arm) ? kf(θ, P) : k), post.data)
    return GPFit(arm, θ, post, postf, X, ỹ, mΔ, sΔ, P, nlp(θ, 0.0), iters)
end

## Rollout ##

# Prior GP of g alone (nothing for M0)
gprior(f::GPFit) = has_g(f.arm) ? GP(kg(Val(f.arm), f.θ, f.P)) : nothing

# Truncation length: Matérn-5/2 k_t(r) < 1e-3 beyond r ≈ 5 l_t
mwindow(f::GPFit; cap = 156) = !has_g(f.arm) ? 0 : clamp(ceil(Int, 5 * f.θ.l_t), 8, cap)

# Posterior of g given the last m one-step residuals r_i = ỹ_i − μ_f(x_i), i + 1 ≤ k
function g_origin_posterior(f::GPFit, inp::Inputs, data, k)
    has_g(f.arm) || return nothing
    m = mwindow(f)
    rows = max(inp.d, k - m):(k - 1)
    X = reduce(hcat, gp_input(inp, i) for i in rows)
    ỹ = [((data.u[i + 1] - data.u[i]) - f.mΔ) / f.sΔ for i in rows]
    r = ỹ .- mean(f.postf, ColVecs(X))
    return posterior(gprior(f)(ColVecs(X), f.θ.ϵ^2), r)
end

# Draw g at one input and condition the trajectory's g posterior on that draw
function g_step(rng, gpost, x::AbstractVector)
    xn = ColVecs(reshape(x, :, 1))
    gn = rand(rng, gpost(xn, 1.0e-9))
    return gn[1], posterior(gpost(xn, 1.0e-9), gn)
end

"""
    rollout(f, inp, data, k, H, N; rng_ξ, rng_g) -> Matrix (H × N) of log y

Sample `N` trajectories of `H` steps from origin index `k` (last observed `u_k`). With
`ϕ ≠ 0` the unit-variance kicks are AR(1) per trajectory: `ξ_1 = ν_1`,
`ξ_j = ϕ ξ_{j−1} + √(1 − ϕ²) ν_j` (no kick memory before the origin). `ϵfun`, if given,
maps the standardized input matrix to per-point noise sd (standardized units) in place of
`θ.ϵ`; the signal posterior is unchanged. With `c` set, the f draw stays independent per
step and only the noise kick has memory: `s(x)(√c a_j + √(1 − c) w_j)`, `a` unit AR(1) with
`ϕ` (`a_1 ~ N(0, 1)`), `w` white.
"""
function rollout(f::GPFit, inp::Inputs, data, k, H, N; rng_ξ, rng_g, ϕ = 0.0, ϵfun = nothing, c = nothing,
        gpost0 = g_origin_posterior(f, inp, data, k))
    d = inp.d
    U = Matrix{Float64}(undef, d + H, N)
    U[1:d, :] .= data.u[(k - d + 1):k]
    ξ = zeros(N)
    gposts = fill(gpost0, N)
    for j in 1:H
        i = k + j - 1
        Xs = reduce(hcat, j == 1 ? gp_input(inp, k) : window_input(inp, data, view(U, j:(j + d - 1), n), i) for n in 1:N)
        xs = ColVecs(Xs)
        μ = mean(f.postf, xs)
        v = max.(var(f.postf, xs), 0.0)
        ν = randn(rng_ξ, N)
        ξ .= j == 1 ? ν : ϕ .* ξ .+ sqrt(1 - ϕ^2) .* ν
        ϵ² = ϵfun === nothing ? f.θ.ϵ^2 : ϵfun(Xs) .^ 2
        Δ̃ = if c === nothing
            μ .+ sqrt.(v .+ ϵ²) .* ξ
        else
            μ .+ sqrt.(v) .* randn(rng_ξ, N) .+ sqrt.(ϵ²) .* (sqrt(c) .* ξ .+ sqrt(1 - c) .* randn(rng_ξ, N))
        end
        if gpost0 !== nothing
            for n in 1:N
                gn, gposts[n] = g_step(rng_g, gposts[n], Xs[:, n])
                Δ̃[n] += gn
            end
        end
        U[d + j, :] .= U[d + j - 1, :] .+ f.mΔ .+ f.sΔ .* Δ̃
    end
    return U[(d + 1):end, :]
end

## Scores ##

const LEVELS = (0.5, 0.8, 0.9)

# One row per horizon: WIS (raw scale), coverage and log width at LEVELS, log error of the median
function score(Ulog::Matrix{Float64}, truth_u::Vector{Float64})
    H = size(Ulog, 1)
    Y = exp.(Ulog)
    ytrue = exp.(truth_u)
    w = DelayDynamics.wis(ytrue, Y)
    rows = NamedTuple[]
    for h in 1:H
        s = Ulog[h, :]
        cov = Float64[]
        wid = Float64[]
        for L in LEVELS
            lo, hi = quantile(s, ((1 - L) / 2, 1 - (1 - L) / 2))
            push!(cov, lo ≤ truth_u[h] ≤ hi)
            push!(wid, hi - lo)
        end
        push!(rows, (h = h, wis = w[h], cov50 = cov[1], cov80 = cov[2], cov90 = cov[3],
            wid50 = wid[1], wid80 = wid[2], wid90 = wid[3], logerr = median(s) - truth_u[h], sdlog = std(s)))
    end
    return rows
end

# Spread ratio: sd of the actual log errors over the mean forecast sd implied by the 80% width
spread_ratio(logerr, wid80) = std(logerr) / mean(wid80 ./ (2 * quantile(Normal(), 0.9)))
