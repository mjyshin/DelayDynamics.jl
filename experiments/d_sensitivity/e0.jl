# E0: reproduce L(d) from the saved runs and log every fitted GP hyperparameter.
# Run: julia --project=experiments/d_sensitivity experiments/d_sensitivity/e0.jl YEAR d...

include(joinpath(@__DIR__, "common.jl"))

function hyper_rows(dyn; tag...)
    rows = DataFrame()
    for (path, g) in so_leaves(dyn.propagator)
        r = replay(g.X, g.y)
        ϵ = g.θ.ϵ
        push!(rows, (; tag..., gp = path, σ = g.θ.σ, l1 = g.θ.l[1], l2 = g.θ.l[2], l3 = g.θ.l[3],
            l4 = g.θ.l[4], ϵ_min = minimum(ϵ), ϵ_max = maximum(ϵ), lml = g.lml,
            rp_σ = r.σ, rp_l = join(round.(r.l; sigdigits = 4), "/"), rp_lml_std = r.lml,
            iters = r.iters, conv = r.conv, gres = r.gres, δ = r.δ))
    end
    return rows
end

function main(year, ds; N = 1000)
    data = flu_data()
    hyp, sc, L = DataFrame(), DataFrame(), DataFrame()
    for d in ds
        tf = @elapsed dyn = fit_dyn(data, year, d)
        append!(hyp, hyper_rows(dyn; year, d))
        tc = @elapsed r, S = season_scores(dyn, data, year; N)
        r.d .= d
        append!(sc, r)
        Ls, df = saved_L("PCAReducer", year, d)
        Lh = [mean(r.wis[r.h .== h]) for h in 1:H]
        Lsh = [mean(df.wis[df.horizon .== h]) for h in 1:H]
        push!(L, (year = year, d = d, L = mean(r.wis), L_saved = Ls, rel = mean(r.wis) / Ls - 1,
            Lh = join(round.(1e4 .* Lh; digits = 1), "/"), Lh_saved = join(round.(1e4 .* Lsh; digits = 1), "/"),
            ncomp = outdim(dyn.embedding), t_fit = tf, t_fc = tc))
        serialize(joinpath(RESULTS, "e0_fit_$(year)_d$(d).jls"), (; dyn, S))
        println(L[end, :]); flush(stdout)
    end
    CSV.write(joinpath(RESULTS, "e0_hyper_$(year).csv"), hyp)
    CSV.write(joinpath(RESULTS, "e0_scores_$(year).csv"), sc)
    CSV.write(joinpath(RESULTS, "e0_L_$(year).csv"), L)
    show(stdout, MIME("text/plain"), hyp; allrows = true, allcols = true); println()
    show(stdout, MIME("text/plain"), L; allrows = true, allcols = true); println()
end

main(parse(Int, ARGS[1]), parse.(Int, ARGS[2:end]))
