# E1: optimizer basins. Per d: the default fit, 8 shared random starts (public θ_init),
# the best-lml start per GP (rebuild), and a warm-start continuation in d (rebuild).
# Run: julia --project=experiments/d_sensitivity experiments/d_sensitivity/e1.jl YEAR d...

include(joinpath(@__DIR__, "common.jl"))

const ROLES = ((:delta, :signal), (:delta, :noise), (:value, :signal), (:value, :noise))
gpleaf(dyn, part, role) = getfield(getfield(dyn.propagator, part).propagator.gps_independent[1], role)

fmt(v) = join(round.(v; sigdigits = 3), "/")

function summarize(dyn; tag...)
    out = NamedTuple[]
    for (part, role) in ROLES
        g = gpleaf(dyn, part, role)
        push!(out, (; tag..., gp = "$part.$role", σ = g.θ.σ, l = fmt(g.θ.l),
            ϵ = fmt(collect(extrema(g.θ.ϵ))), lml = g.lml))
    end
    return out
end

function main(year, ds; N = 1000, nstart = 8)
    data = flu_data()
    starts = random_starts(nstart)
    Ls, hyp, basins = DataFrame(), DataFrame(), DataFrame()
    warm = nothing
    L!(cfg, d, dyn, t) = begin
        r, _ = season_scores(dyn, data, year; N)
        lmls = [gpleaf(dyn, p, ro).lml for (p, ro) in ROLES]
        push!(Ls, (; year, d, cfg, L = mean(r.wis), lml_ds = lmls[1], lml_dn = lmls[2],
            lml_vs = lmls[3], lml_vn = lmls[4], t_fit = t))
        append!(hyp, DataFrame(summarize(dyn; year, d, cfg)))
        println(Ls[end, :]); flush(stdout)
    end
    for d in ds
        t = @elapsed dyn0 = fit_dyn(data, year, d)
        L!("default", d, dyn0, t)
        # basin map of each sub-fit on the default fit's data
        for (part, role) in ROLES
            g = gpleaf(dyn0, part, role)
            for (i, θ0) in enumerate([(σ = 1, l = 1, ϵ = 0.1); starts])
                r = replay(g.X, g.y; θ0)
                push!(basins, (; year, d, gp = "$part.$role", start = i - 1, lml_std = r.lml,
                    σs = r.σs, l = fmt(r.l), ϵs = r.ϵs, iters = r.iters, conv = r.conv, δ = r.δ))
            end
        end
        for (i, θ0) in enumerate(starts)
            t = @elapsed dyn = fit_dyn(data, year, d; θ_init = θ0)
            L!("start$i", d, dyn, t)
        end
        all_starts = [NamedTuple(); starts]
        t = @elapsed dyn = rebuild(dyn0, (p, r) -> all_starts)
        L!("best", d, dyn, t)
        # continuation: start each GP at the warm path's θ̂ at d − 1 (first d: default fit)
        if warm === nothing
            warm = dyn0
        else
            prev = warm
            t = @elapsed warm = rebuild(dyn0, (p, r) -> [θstd(gpleaf(prev, p, r))])
            L!("warm", d, warm, t)
        end
        if d == ds[1]
            t = @elapsed dyn = rebuild(dyn0, (p, r) -> [NamedTuple()])
            L!("rebuild_default", d, dyn, t)          # sanity: must equal "default"
        end
    end
    CSV.write(joinpath(RESULTS, "e1_L_$(year).csv"), Ls)
    CSV.write(joinpath(RESULTS, "e1_hyper_$(year).csv"), hyp)
    CSV.write(joinpath(RESULTS, "e1_basins_$(year).csv"), basins)
end

main(parse(Int, ARGS[1]), parse.(Int, ARGS[2:end]))
