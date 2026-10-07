# Phase 1 (notes/forecast_calibration.md): why does the forecast spread grow too slowly with the
# horizon at large d? Separate H1 (sampled noise averaged away) from H2 (residual memory).
#
# For each d and extend_phase setting: one fit on seasons before 20, then one-step forecasts
# at every week of seasons 20–24 (pipeline as phase0.jl).
#   H2, memory: one-step residuals r_t = log y_{t+1} − E[log ŷ_{t+1}]; lag-1 autocorrelation and
#       the variance ratio κ₄ = Var(r_{t+1} + … + r_{t+4}) / (4 Var(r))
#   H1, propagation: the feedback gain g_d = ∂E[log ŷ_{t+1}] / ∂log y_t, by a central difference
#       (latest observation × e^{±δ}, δ = 0.05) with common random numbers
#
# Run: julia --project=experiments/forecast_calibration experiments/forecast_calibration/phase1.jl

include(joinpath(@__DIR__, "phase0.jl"))

const N1 = 500
const DELTA = 0.05

function one_step_mean(dyn, data, k; nudge = 0.0, seed = 1)
    y = copy(data.y_obs[1:k])
    y[end] *= exp(nudge)
    Y0 = Float32.(hcat(y, data.w[1:k]))
    Yt = Float32[NaN data.w[k + 1]]
    sys = DynamicalSystem(dyn, StateSpaceSet(Y0); yt = StateSpaceSet(Yt), rng = Xoshiro(seed))
    sol = trajectory(sys, 1; trajectories = N1)
    return mean(log.(Array(sol.y)[1, 2, :]))
end

function run_phase1(; ds = (2, 3, 4, 6, 8, 12), first_eval = 20)
    data = paper_data()
    out = joinpath(@__DIR__, "results", "phase1.tsv")
    open(out, "w") do io
        println(io, join(["d", "ext", "acf1", "kappa4", "gain", "gain_sd", "resid_sd"], '\t'))
    end
    for ext in (true, false), d in ds
        train = findall(<(first_eval), data.season)
        Ytr = Float32.(hcat(data.y_obs[train], data.w[train]))
        dyn = Dynamics(StateSpaceSet(Ytr), d; delay = 1,
            reduce_delay = PCAReducer(pratio = 0.9), transform = 1 => log,
            prop_space = DataSpace(propagate = 1, extend_phase = ext ? nothing : false))
        ks = [i for i in eachindex(data.t) if data.season[i] ≥ first_eval && i < length(data.t)]
        r = Float64[]
        g = Float64[]
        for (j, k) in enumerate(ks)
            m0 = one_step_mean(dyn, data, k; seed = j)
            push!(r, log(data.y_obs[k + 1]) - m0)
            mp = one_step_mean(dyn, data, k; nudge = DELTA, seed = j)
            mm = one_step_mean(dyn, data, k; nudge = -DELTA, seed = j)
            push!(g, (mp - mm) / (2DELTA))
        end
        acf1 = cor(r[1:(end - 1)], r[2:end])
        R4 = [sum(r[i:(i + 3)]) for i in 1:(length(r) - 3)]
        κ4 = var(R4) / (4var(r))
        open(out, "a") do io
            println(io, join((d, ext, round(acf1; digits = 3), round(κ4; digits = 3),
                    round(mean(g); digits = 3), round(std(g); digits = 3), round(std(r); digits = 4)), '\t'))
        end
        println("d = $d, extend_phase = $ext: acf1 $(round(acf1; digits = 2)), κ₄ $(round(κ4; digits = 2)), ",
            "gain $(round(mean(g); digits = 2)) ± $(round(std(g); digits = 2)), residual sd $(round(std(r); digits = 3))")
        flush(stdout)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_phase1()
end
