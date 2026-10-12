# H3: near-tied optima. Per d: 9 starts (default + 8 log-uniform) for each of the 4 GPs on
# the production fit's data; distinct basins (lml rounded to 0.2); L with one GP pinned to
# each distinct non-default basin (the others at the default fit); continuation in d up
# (warm start from d − 1) and down (from d + 1). Production config; `rebuild` is internal.
# Run: julia --project=experiments/d_sensitivity experiments/d_sensitivity/h3.jl YEAR REDUCER d...
#      REDUCER = pca | dmaps

include(joinpath(@__DIR__, "common.jl"))

const ROLES = ((:delta, :signal), (:delta, :noise), (:value, :signal), (:value, :noise))
gpleaf(dyn, part, role) = getfield(getfield(dyn.propagator, part).propagator.gps_independent[1], role)
fmt(v) = join(round.(v; sigdigits = 3), "/")
reducer(s) = s == "pca" ? PCAReducer(pratio = 0.9) : DMapsReducer()

function main(year, red, ds; N = 1000)
    data = flu_data()
    starts = [(σ = 1, l = 1, ϵ = 0.1); random_starts(8)]
    Ls, basins = DataFrame(), DataFrame()
    Lof(dyn) = mean(season_scores(dyn, data, year; N)[1].wis)
    rec!(d, cfg, dyn) = begin
        push!(Ls, (; year, red, d, cfg, L = Lof(dyn),
            l = join([fmt(gpleaf(dyn, p, r).θ.l) for (p, r) in ROLES], " | "),
            lml = join([round(gpleaf(dyn, p, r).lml; digits = 1) for (p, r) in ROLES], "/")))
        println(Ls[end, :]); flush(stdout)
    end
    dyn0 = Dict(d => fit_dyn(data, year, d; reduce_delay = reducer(red)) for d in ds)
    for d in ds
        rec!(d, "default", dyn0[d])
        for (p, r) in ROLES
            g = gpleaf(dyn0[d], p, r)
            res = [replay(g.X, g.y; θ0) for θ0 in starts]
            for (i, x) in enumerate(res)
                push!(basins, (; year, red, d, gp = "$p.$r", start = i - 1, lml_std = x.lml, σs = x.σs,
                    l = fmt(x.l), ϵs = x.ϵs, iters = x.iters))
            end
            key(x) = round(x.lml / 0.2)
            seen = Set([key(res[1])])
            for (i, x) in sort(collect(enumerate(res)); by = e -> -e[2].lml)
                key(x) in seen && continue
                push!(seen, key(x))
                length(seen) > 4 && break
                dyn = rebuild(dyn0[d], (pp, rr) -> (pp, rr) == (p, r) ? [starts[i]] : [NamedTuple()])
                rec!(d, "pin $p.$r start$(i - 1) Δlml=$(round(x.lml - res[1].lml; digits = 2))", dyn)
            end
        end
    end
    for (dir, seq) in (("up", ds), ("down", reverse(ds)))
        prev = dyn0[seq[1]]
        for d in seq[2:end]
            P = size(gpleaf(dyn0[d], :delta, :signal).X, 1)
            if size(gpleaf(prev, :delta, :signal).X, 1) != P   # input dimension changed with d
                prev = dyn0[d]
                rec!(d, "warm_$dir (dim change, default)", prev)
                continue
            end
            prev = rebuild(dyn0[d], (p, r) -> [θstd(gpleaf(prev, p, r))])
            rec!(d, "warm_$dir", prev)
        end
    end
    CSV.write(joinpath(RESULTS, "h3_L_$(year)_$(red).csv"), Ls)
    CSV.write(joinpath(RESULTS, "h3_basins_$(year)_$(red).csv"), basins)
end

main(parse(Int, ARGS[1]), ARGS[2], parse.(Int, ARGS[3:end]))
