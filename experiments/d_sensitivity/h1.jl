# H1: lossless vs lossy delay reduction. Production config with (a) no reducer
# (all d delay coordinates) and (b) PCA keeping all d components (a rotation of the window).
# Run: julia --project=experiments/d_sensitivity experiments/d_sensitivity/h1.jl YEAR d...

include(joinpath(@__DIR__, "common.jl"))

gpleaf(dyn, part, role) = getfield(getfield(dyn.propagator, part).propagator.gps_independent[1], role)
fmt(v) = join(round.(v; sigdigits = 3), "/")

function main(year, ds; N = 1000)
    data = flu_data()
    out = DataFrame()
    for (cfg, red) in (("none", d -> nothing), ("pca_full", d -> PCAReducer(n_components = d)))
        for d in ds
            t = @elapsed dyn = fit_dyn(data, year, d; reduce_delay = red(d))
            r, _ = season_scores(dyn, data, year; N)
            p = dyn.propagator
            sig(part) = getfield(hasproperty(p, :delta) && getfield(p, :delta) isa DelayDynamics.ExtendedDataDeltaPropagator ?
                getfield(p, part).propagator : getfield(p, part), :gps_independent)[1].signal
            push!(out, (; year, cfg, d, L = mean(r.wis),
                Lh = join(round.(1e4 .* [mean(r.wis[r.h .== h]) for h in 1:H]; digits = 1), "/"),
                P = size(sig(:delta).X, 1), l_delta = fmt(sig(:delta).θ.l), l_value = fmt(sig(:value).θ.l), t_fit = t))
            println(out[end, :]); flush(stdout)
        end
    end
    CSV.write(joinpath(RESULTS, "h1_$(year).csv"), out)
end

main(parse(Int, ARGS[1]), parse.(Int, ARGS[2:end]))
