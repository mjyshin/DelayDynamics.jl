# E2b: which frozen block removes the jump? Production config; signal GPs frozen at θ̂(d_ref)
# with noise GPs free, and the reverse (internal `rebuild`).
# Run: julia --project=experiments/d_sensitivity experiments/d_sensitivity/e2b.jl YEAR dref d...

include(joinpath(@__DIR__, "common.jl"))

gpleaf(dyn, part, role) = getfield(getfield(dyn.propagator, part).propagator.gps_independent[1], role)

function main(year, dr, ds; N = 1000)
    data = flu_data()
    out = DataFrame()
    dyns = Dict(d => fit_dyn(data, year, d) for d in ds)
    θ = Dict((p, r) => θstd(gpleaf(dyns[dr], p, r)) for p in (:delta, :value), r in (:signal, :noise))
    for d in ds
        for (cfg, it1, it2) in (("signal_frozen", 0, 1000), ("noise_frozen", 1000, 0))
            spec = (p, r) -> (r === :signal ? it1 : it2) == 0 ? [θ[(p, r)]] : [NamedTuple()]
            dyn = rebuild(dyns[d], spec; iterations = it1, iterations2 = it2)
            r, _ = season_scores(dyn, data, year; N)
            push!(out, (; year, dref = dr, cfg, d, L = mean(r.wis)))
            println(out[end, :]); flush(stdout)
        end
    end
    CSV.write(joinpath(RESULTS, "e2b_$(year)_ref$(dr).csv"), out)
    show(stdout, MIME("text/plain"), unstack(out, :d, :cfg, :L); allrows = true)
end

main(parse(Int, ARGS[1]), parse(Int, ARGS[2]), parse.(Int, ARGS[3:end]))
