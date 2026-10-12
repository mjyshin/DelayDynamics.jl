# E2: hyperparameters frozen across d.
#   A (plan): DeltaMode + Homoscedastic, one GP. Free fit at each d; then θ_init = θ̂(d_ref),
#     iterations = 0 (public API).
#   B (production): JointMode + ImprovedMLHGP; every GP (signal and noise, delta and value)
#     frozen at its own θ̂(d_ref) via `rebuild(...; iterations = 0)` (internal).
# Run: julia --project=experiments/d_sensitivity experiments/d_sensitivity/e2.jl YEAR dref1,dref2 d...

include(joinpath(@__DIR__, "common.jl"))

gpleaf(dyn, part, role) = getfield(getfield(dyn.propagator, part).propagator.gps_independent[1], role)
fmt(v) = join(round.(v; sigdigits = 3), "/")

function main(year, drefs, ds; N = 1000)
    data = flu_data()
    out = DataFrame()
    rec!(arm, cfg, d, dyn, θ) = begin
        r, _ = season_scores(dyn, data, year; N)
        push!(out, (; year, arm, cfg, d, L = mean(r.wis),
            Lh = join(round.(1e4 .* [mean(r.wis[r.h .== h]) for h in 1:H]; digits = 1), "/"), θ))
        println(out[end, :]); flush(stdout)
    end
    homo = (; prop_mode = DeltaMode(), noise = Homoscedastic())
    # A: free fits, then frozen at each d_ref
    θA = Dict{Int, Any}()
    for d in ds
        dyn = fit_dyn(data, year, d; homo...)
        g = dyn.propagator.propagator.gps_independent[1]
        θA[d] = θstd(g)
        rec!("A", "free", d, dyn, "σ=$(round(g.θ.σ; sigdigits = 3)) l=$(fmt(g.θ.l)) ϵ=$(round(g.θ.ϵ; sigdigits = 3))")
    end
    for dr in drefs, d in ds
        dyn = fit_dyn(data, year, d; homo..., θ_init = θA[dr], iterations = 0)
        g = dyn.propagator.propagator.gps_independent[1]
        rec!("A", "frozen$dr", d, dyn, "σ=$(round(g.θ.σ; sigdigits = 3)) l=$(fmt(g.θ.l)) ϵ=$(round(g.θ.ϵ; sigdigits = 3))")
    end
    # B: production config
    dyns = Dict(d => fit_dyn(data, year, d) for d in ds)
    for d in ds
        rec!("B", "free", d, dyns[d], "")
    end
    for dr in drefs
        θB = Dict((p, r) => θstd(gpleaf(dyns[dr], p, r)) for p in (:delta, :value), r in (:signal, :noise))
        for d in ds
            dyn = rebuild(dyns[d], (p, r) -> [θB[(p, r)]]; iterations = 0)
            g = gpleaf(dyn, :delta, :signal)
            rec!("B", "frozen$dr", d, dyn, "delta.signal l=$(fmt(g.θ.l)) ϵ=$(fmt(collect(extrema(g.θ.ϵ))))")
        end
    end
    CSV.write(joinpath(RESULTS, "e2_$(year).csv"), out)
    show(stdout, MIME("text/plain"), out; allrows = true, allcols = true)
end

main(parse(Int, ARGS[1]), parse.(Int, split(ARGS[2], ",")), parse.(Int, ARGS[3:end]))
