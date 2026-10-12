# E3: recursive vs teacher-forced rollout on the E0 fits. Teacher-forced score at (k, h):
#     the one-step forecast from the true history up to k + h − 1, scored at k + h.
# E5: log-scale WIS and relative WIS (WIS / y) from the E0 samples. No new fits.
# Run: julia --project=experiments/d_sensitivity experiments/d_sensitivity/e3e5.jl YEAR d...

include(joinpath(@__DIR__, "common.jl"))

function main(year, ds; N = 1000)
    data = flu_data()
    out = DataFrame()
    for d in ds
        f = deserialize(joinpath(RESULTS, "e0_fit_$(year)_d$(d).jls"))
        for k in flu_origins(data, season_name(year))
            U = f.S[k]
            ytrue = exp.(data.u[(k + 1):(k + H)])
            rec = DelayDynamics.wis(ytrue, exp.(U))
            lg = DelayDynamics.wis(data.u[(k + 1):(k + H)], U)
            for h in 1:H
                U1 = forecast(f.dyn, data, k + h - 1, N; steps = 1, seed = hash((k, h)))
                tf = DelayDynamics.wis(ytrue[h:h], exp.(U1))[1]
                push!(out, (; year, d, k, h, wis = rec[h], wis_tf = tf, wis_log = lg[h],
                    wis_rel = rec[h] / ytrue[h]))
            end
        end
        println("d = $d done"); flush(stdout)
    end
    CSV.write(joinpath(RESULTS, "e3e5_$(year).csv"), out)
    g = combine(groupby(out, [:d, :h]), [:wis, :wis_tf, :wis_log, :wis_rel] .=> mean; renamecols = false)
    show(stdout, MIME("text/plain"), g; allrows = true); println()
    g = combine(groupby(out, :d), [:wis, :wis_tf, :wis_log, :wis_rel] .=> mean; renamecols = false)
    show(stdout, MIME("text/plain"), g; allrows = true); println()
end

main(parse(Int, ARGS[1]), parse.(Int, ARGS[2:end]))
