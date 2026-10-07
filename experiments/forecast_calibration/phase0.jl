# Phase 0 (notes/forecast_calibration.md): do prediction intervals narrow while accuracy
# drops as d grows? The user's SIRS simulation, the draft paper's pipeline and protocol (§2.4).
#
#   data: user_sirs.jl (draft §2.5), 25 seasons, the first 10 discarded; measurement noise as in
#         the draft's Eq. (11): log y_obs = log y + N(0, 0.05²)
#   pipeline: y = [y, w]; log transform on y; only y delay-embedded (τ = 1), PCA to 90%; raw w
#             passes through into z and is fed in the future through `yt`; joint data
#             propagator (GMM); extend_phase on (default) or off; Matérn 5/2 (package default)
#   protocol: for each validation season s, train once on all earlier seasons; at each week of
#             the epidemic period, forecast 4 weeks ahead (N trajectories); WIS with the
#             default levels (10–90%, 95%, 98%) on the raw scale, coverage, and log-scale width
#   epidemic period: weeks where the noise-free incidence exceeds a threshold, set so that the
#             periods last 10 weeks on average (the real data's ~10 weeks)
#
# Run: julia --project=experiments/forecast_calibration experiments/forecast_calibration/phase0.jl [ext] [d ...]
#      ext = "on" (default) or "off"; d defaults to 2 3 4 6 8 12

include(joinpath(@__DIR__, "user_sirs.jl"))
using DelayDynamics, Statistics, Random, DelimitedFiles, LinearAlgebra
BLAS.set_num_threads(1)

const H = 4                  # forecast horizon (weeks)
const N_TRAJ = 1000          # trajectories per forecast (the draft uses 10,000)
const LEVELS = (0.5, 0.8, 0.95)
const PERIOD_WEEKS = 10      # target mean length of the epidemic period

# Simulated data with the draft's measurement noise (Eq. 11): sd 0.05 on log y
function paper_data(; n_seasons = 25, discard = 10, noise_sd = 0.05, seed = 42)
    sim = run_sim(get_model(; n_seasons))
    k = (52 * discard):length(sim.t)                       # as get_data: index 52·discard onward
    t = round.(Int, sim.t[k])
    w = round.(Int, sim.w[k])
    y_true = sim.y[k]
    Random.seed!(seed)
    y_obs = exp.(log.(y_true) .+ noise_sd .* randn(length(k)))
    return (; t, w, y_true, y_obs, season = fld.(t, 52))
end

# Threshold on the noise-free incidence giving PERIOD_WEEKS weeks per season on average
function epidemic_threshold(data, seasons)
    count_above(q) = mean(count(i -> data.season[i] == s && data.y_true[i] ≥ q, eachindex(data.t)) for s in seasons)
    lo, hi = minimum(data.y_true), maximum(data.y_true)
    for _ in 1:60
        q = sqrt(lo * hi)                                  # bisection on a log scale
        count_above(q) > PERIOD_WEEKS ? (lo = q) : (hi = q)
    end
    return sqrt(lo * hi)
end

function forecast_scores(dyn, data, k)
    Y0 = Float32.(hcat(data.y_obs[1:k], data.w[1:k]))
    Yt = fill(Float32(NaN), H, 2)
    Yt[:, 2] .= data.w[(k + 1):(k + H)]
    sys = DynamicalSystem(dyn, StateSpaceSet(Y0); yt = StateSpaceSet(Yt))
    sol = trajectory(sys, H; trajectories = N_TRAJ)
    A = Array(sol.y)                                       # 2 × (H + 1) × N, raw units
    F = A[1:1, 2:(H + 1), :]                               # y at horizons 1..H
    truth = data.y_obs[(k + 1):(k + H)]
    w = vec(Matrix(wis(StateSpaceSet(reshape(truth, :, 1)), F)))
    rows = []
    for h in 1:H
        s = F[1, h, :]
        cov = Float64[]
        width = Float64[]
        for L in LEVELS
            l, u = quantile(s, ((1 - L) / 2, 1 - (1 - L) / 2))
            push!(cov, l ≤ truth[h] ≤ u)
            push!(width, log(u) - log(l))
        end
        push!(rows, (h, w[h], cov..., width..., log(median(s)) - log(truth[h])))
    end
    return rows
end

function run_phase0(; ext = true, ds = (2, 3, 4, 6, 8, 12), n_valid = 10)
    data = paper_data()
    full = [s for s in unique(data.season) if count(==(s), data.season) == 52]
    valid = full[(end - n_valid + 1):end]
    q = epidemic_threshold(data, full)
    out = joinpath(@__DIR__, "results", "phase0_ext_$(ext ? "on" : "off").tsv")
    isfile(out) || open(out, "w") do io
        println(io, join(["d", "ext", "season", "t", "h", "wis", "cov50", "cov80", "cov95",
                "wlog50", "wlog80", "wlog95", "logerr", "t_fit"], '\t'))
    end
    println("threshold = $(round(q; sigdigits = 3)); validation seasons $(first(valid))–$(last(valid))")
    for d in ds, s in valid
        train = findall(<(s), data.season)
        Ytr = Float32.(hcat(data.y_obs[train], data.w[train]))
        t_fit = @elapsed dyn = Dynamics(StateSpaceSet(Ytr), d; delay = 1,
            reduce_delay = PCAReducer(pratio = 0.9), transform = 1 => log,
            prop_space = DataSpace(propagate = 1, extend_phase = ext ? nothing : false))
        origins = [i for i in eachindex(data.t)
                   if data.season[i] == s && data.y_true[i] ≥ q && i + H ≤ length(data.t)]
        res = []
        for k in origins, r in forecast_scores(dyn, data, k)
            push!(res, (d, ext, s, data.t[k], r..., t_fit))
        end
        open(out, "a") do io
            for r in res
                println(io, join(r, '\t'))
            end
        end
        wv = [r[6] for r in res]
        c80 = [r[8] for r in res]
        w80 = [r[11] for r in res]
        println("d = $d, season $s: $(length(origins)) origins, fit $(round(t_fit; digits = 1)) s, ",
            "WIS $(round(mean(wv); sigdigits = 3)), cov80 $(round(mean(c80); digits = 2)), ",
            "log-width80 $(round(mean(w80); digits = 2))")
        flush(stdout)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    ext = isempty(ARGS) || ARGS[1] != "off"
    ds = length(ARGS) > 1 ? Tuple(parse.(Int, ARGS[2:end])) : (2, 3, 4, 6, 8, 12)
    run_phase0(; ext, ds)
end
