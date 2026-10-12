# Shared code for the d-sensitivity experiments (notes/d_sensitivity_plan.md §3).
#
# Production config as in flu-fr_valid.ipynb cell 30 with the current package API:
# y = [log incidence; week], delay = 1 (only incidence is delayed), PCAReducer (pratio 0.9),
# DataSpace(propagate = 1, extend_phase = true), JointMode, ImprovedMLHGP, Matérn 5/2,
# Mixture aggregator, Float32, h = 4, one fit per season on all earlier seasons.
# `week = :raw` is the notebook (delay_week = false → identity); `:cos` is the old script.

using DelayDynamics, AbstractGPs, KernelFunctions, ParameterHandling, Optim
using CSV, DataFrames, LinearAlgebra, Random, Serialization, Statistics
BLAS.set_num_threads(1)

const HGP = DelayDynamics.HeteroscedasticGPs
const RESULTS = joinpath(@__DIR__, "results")
const FLU_DIR = "/Users/mjyshin/Projects/pasteur/datasets/influenza/2025"
const SAVED = expanduser("~/Projects/pasteur/phase-predict/output/flu-fr/valid/short/data/serial")
const COVID = ["2019-2020", "2020-2021", "2021-2022"]
const H = 4

## Data ##

function flu_data()
    df = CSV.read(joinpath(FLU_DIR, "Oscour_data_fixed.csv"), DataFrame; missingstring = ["NA"])
    df = df[(df.age .== "all") .& (df.region .== "National") .& .!(in.(df.season, Ref(COVID))), :]
    sort!(df, :date)
    epi = CSV.read(joinpath(FLU_DIR, "epiperiods_national_fixed.csv"), DataFrame)
    y = Float64.(coalesce.(df.incidence, 0.0))
    y[y .<= 0] .= minimum(y[y .> 0])                     # replace_zeros!
    return (; y, u = log.(y), w = Int.(df.season_week), season = String.(df.season), epi)
end

season_name(year) = "$year-$(year + 1)"
weekcov(w, week) = week === :cos ? cos(2π * w / (365.25 / 7)) : Float64(w)

function flu_origins(data, s)
    row = data.epi[data.epi.season .== s, :]
    ws = (row.season_week_start[1] - 1):(row.season_week_end[1] - 1)
    return [k for k in eachindex(data.u) if data.season[k] == s && data.w[k] in ws &&
                k + H ≤ length(data.u)]
end

Yrows(data, r, week) = Float32.(hcat(data.u[r], weekcov.(data.w[r], week)))

## Fit and forecast ##

function fit_dyn(data, year, d; week = :raw, kw...)
    n_tr = findfirst(==(season_name(year)), data.season) - 1
    return Dynamics(StateSpaceSet(Yrows(data, 1:n_tr, week)), d; delay = 1,
        reduce_delay = PCAReducer(pratio = 0.9),
        prop_space = DataSpace(propagate = 1, extend_phase = true), kw...)
end

# Log-scale samples (H × N) of the forecast from origin k
function forecast(dyn, data, k, N; week = :raw, steps = H, seed = hash(k))
    Yt = fill(Float32(NaN), steps, 2)
    Yt[:, 2] .= weekcov.(data.w[(k + 1):(k + steps)], week)
    sys = DynamicalSystem(dyn, StateSpaceSet(Yrows(data, 1:k, week)); yt = StateSpaceSet(Yt),
        aggregator = Mixture(), rng = Xoshiro(seed))
    sol = trajectory(sys, steps; trajectories = N)
    return Float64.(Array(sol.y)[1, 2:(steps + 1), :])
end

# Per-origin, per-horizon WIS on the absolute scale; samples kept for E5
function season_scores(dyn, data, year; N = 1000, week = :raw)
    rows = DataFrame()
    samples = Dict{Int, Matrix{Float64}}()
    for k in flu_origins(data, season_name(year))
        U = forecast(dyn, data, k, N; week)
        samples[k] = U
        w = DelayDynamics.wis(exp.(data.u[(k + 1):(k + H)]), exp.(U))
        for h in 1:H
            push!(rows, (week = data.w[k], k = k, h = h, wis = w[h]))
        end
    end
    return rows, samples
end

## Saved runs ##

function saved_L(red, year, d; dt = 1)
    f = joinpath(SAVED, "flu-fr_valid_short_data_serial_age-all_d-$(d)_dt-$(dt)_n_samp-10000_reduce_delay-$(red)_region-all.csv")
    df = CSV.read(f, DataFrame)
    df = df[df.year .== year, :]
    return mean(df.wis), df
end

## Hyperparameter extraction ##

# Leaf SO GPs of a propagator, labelled by path
function so_leaves(x, path = "", out = Pair{String, Any}[])
    if x isa HGP.SOImprovedMLHGP
        push!(out, "$path.signal" => x.signal, "$path.noise" => x.noise)
    elseif x isa HGP.SOHomoscedasticGP
        push!(out, path => x)
    elseif x isa AbstractVector
        for (i, e) in enumerate(x)
            so_leaves(e, "$path[$i]", out)
        end
    elseif parentmodule(typeof(x)) in (DelayDynamics, HGP) && isstructtype(typeof(x))
        for f in fieldnames(typeof(x))
            isdefined(x, f) && so_leaves(getfield(x, f), "$path.$f", out)
        end
    end
    return out
end

## Optimizer replay (internal: HGP.loss / HGP.optimize_loss) ##

# Re-run the homoscedastic hyperparameter fit of `fit(AbstractHomoscedasticGP)` on (X, y)
# from θ0 (standardized-target units, as θ_init) and return the optimizer's status, which
# the package does not store. Jitter δ is escalated ×10 on PosDefException, as the package.
function replay(X::AbstractMatrix{T}, y::AbstractVector; θ0 = (σ = 1, l = 1, ϵ = 0.1),
        kernel = Matern52Kernel(), iterations = 1000) where {T}
    P, n = size(X)
    Xc = ColVecs(X)
    m, s = mean(y), std(y)
    ỹ = (y .- m) ./ s
    l0 = θ0.l isa Real ? fill(T(θ0.l), P) : T.(θ0.l)
    θi = (σ = positive(T(θ0.σ)), l = positive(l0), ϵ = positive(T(θ0.ϵ)), m = fixed(zero(T)))
    δ = T(1.0e-9)
    while δ ≤ 1.0e-3
        try
            θ, res = HGP.optimize_loss(θ -> HGP.loss(kernel, θ, Xc, ỹ, δ), θi;
                iterations, g_tol = HGP.default_g_tol(n))
            isfinite(Optim.minimum(res)) || throw(PosDefException(0))
            return (σ = θ.σ * s, l = θ.l, ϵ = sqrt(θ.ϵ^2 + δ) * s, σs = θ.σ, ϵs = sqrt(θ.ϵ^2 + δ),
                lml = -Optim.minimum(res), iters = Optim.iterations(res),
                conv = Optim.converged(res), gres = Optim.g_residual(res), δ = δ)
        catch e
            e isa PosDefException || rethrow(e)
            δ *= 10
        end
    end
    error("jitter exhausted")
end

## Per-GP refit (internal: copy of fit(AbstractImprovedMLHGP) with separate starts) ##

# Same steps as `fit(::Type{AbstractImprovedMLHGP})` (v = 1, loo_correct = true), but the
# signal GP and the noise GP each take their own list of starts; for each, the start with
# the best marginal likelihood wins. `iterations = 0` freezes θ at the (single) start.
function best_homo(X, y, starts; iterations, kernel)
    best = nothing
    for θ0 in starts
        g = HGP.fit(HGP.AbstractHomoscedasticGP, ColVecs(X), y; θ_init = θ0, kernel, iterations)
        (best === nothing || g.lml > best.lml) && (best = g)
    end
    return best
end

function fit_imlhgp(X::AbstractMatrix{T}, y; starts1 = [NamedTuple()], starts2 = [NamedTuple()],
        iterations = 1000, iterations2 = iterations, kernel = Matern52Kernel()) where {T}
    Xc = ColVecs(X)
    gp_1 = best_homo(X, y, starts1; iterations, kernel)
    μ_y = HGP._as_eltype(T, mean(gp_1.ρ(Xc)))
    r = T.(y .- μ_y)
    hat = T.(HGP._hat_diag(gp_1.ρ, T.(gp_1.θ.ϵ) .^ 2))
    r = vec(HGP._studentize_residual(reshape(r, 1, :), reshape(hat, 1, :)))
    z = abs.(r)
    gp_2 = best_homo(X, z, starts2; iterations = iterations2, kernel)
    s_v = T(HGP.correction_factor(1))
    ϵ = sqrt.(HGP.moment_to_noise_var(HGP._as_eltype(T, mean(gp_2.ρ(Xc))), 1, s_v))
    θ_f = (gp_1.θ..., ϵ = ϵ)
    ρ_f, δ_used = HGP._fit_with_jitter(zero(T), T(1.0e-3)) do δ
        HGP.build_het_post(kernel, θ_f, Xc, y, δ)
    end
    δ_used > 0 && (θ_f = (θ_f..., ϵ = sqrt.(θ_f.ϵ .^ 2 .+ δ_used)))
    lml_f = -HGP.het_loss(kernel, θ_f, Xc, y, 0)
    P = size(X, 1)
    signal = HGP.SOHomoscedasticGP{T, P}(ρ_f, θ_f, T(lml_f), kernel, Matrix{T}(X), Vector{T}(y))
    return HGP.SOImprovedMLHGP(signal, gp_2, 1), gp_1
end

# Rebuild a JointMode extended dynamics with new GPs. `spec(part, role)` returns the starts
# for part ∈ (:delta, :value), role ∈ (:signal, :noise). `iterations` applies to the signal
# GP, `iterations2` to the noise GP.
function rebuild(dyn, spec; iterations = 1000, iterations2 = iterations)
    jp = dyn.propagator
    parts = map((:delta, :value)) do part
        ext = getfield(jp, part)
        raw = ext.propagator
        g = raw.gps_independent[1]
        new, _ = fit_imlhgp(g.signal.X, g.signal.y; starts1 = spec(part, :signal),
            starts2 = spec(part, :noise), iterations, iterations2)
        R = part === :delta ? DelayDynamics.DataDeltaPropagator : DelayDynamics.DataValuePropagator
        E = part === :delta ? DelayDynamics.ExtendedDataDeltaPropagator : DelayDynamics.ExtendedDataValuePropagator
        E(R([new], nothing, raw.vars_independent, raw.vars_correlated, raw.Δt), ext.std_extend, ext.vars_extended)
    end
    return Dynamics(dyn.embedding, DelayDynamics.JointExtendedDataPropagator(parts...))
end

# Starting point (standardized units) of a leaf, recovered by replay
θstd(g) = (r = replay(g.X, g.y); (σ = r.σs, l = collect(r.l), ϵ = r.ϵs))

random_starts(n; P = 4, seed = 1) = [begin
    rng = Xoshiro(seed + i)
    lu(a, b) = exp(log(a) + rand(rng) * (log(b) - log(a)))
    (σ = lu(0.5, 2), l = [lu(0.3, 3) for _ in 1:P], ϵ = lu(0.03, 0.3))
end for i in 1:n]
