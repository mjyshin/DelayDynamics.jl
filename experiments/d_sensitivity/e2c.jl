# E2c: at frozen θ̂(d_ref) (DeltaMode + Homoscedastic, public θ_init + iterations = 0), switch
# off one PCA input by setting its lengthscale to 1e6, to see which input carries the d-step.
# Inputs: 1 = u (z-scored), 2 = PC1, 3 = PC2, 4 = week.
# Run: julia --project=experiments/d_sensitivity experiments/d_sensitivity/e2c.jl YEAR dref d...

include(joinpath(@__DIR__, "common.jl"))

function main(year, dr, ds; N = 1000)
    data = flu_data()
    homo = (; prop_mode = DeltaMode(), noise = Homoscedastic())
    θ = θstd(fit_dyn(data, year, dr; homo...).propagator.propagator.gps_independent[1])
    out = DataFrame()
    for (cfg, off) in (("frozen", 0), ("PC1_off", 2), ("PC2_off", 3), ("PC12_off", [2, 3])), d in ds
        l = copy(θ.l)
        off == 0 || (l[vcat(off)] .= 1.0e6)
        dyn = fit_dyn(data, year, d; homo..., θ_init = (θ..., l = l), iterations = 0)
        r, _ = season_scores(dyn, data, year; N)
        push!(out, (; year, dref = dr, cfg, d, L = mean(r.wis)))
    end
    CSV.write(joinpath(RESULTS, "e2c_$(year)_ref$(dr).csv"), out)
    show(stdout, MIME("text/plain"), unstack(out, :d, :cfg, :L); allrows = true)
end

main(parse(Int, ARGS[1]), parse(Int, ARGS[2]), parse.(Int, ARGS[3:end]))
