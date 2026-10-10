# Summaries of results/tscv.csv and results/tscv_fits.csv (2024-2025 reported separately).
#
#   by (d, arm, h): 50/90% coverage, spread ratio (season-bootstrap 90% CI at h = 4), WIS
#   L(d) per season and arm (mean WIS over origins and h = 1..4); spread of L across d
#   fitted σ_g, l_t, ϵ against the number of training seasons
#
# Run: julia --project=experiments/season_gp experiments/season_gp/summarize.jl

include(joinpath(@__DIR__, "common.jl"))
using CairoMakie

const EXCL = "2024-2025"
fmt(x; digits = 2) = isnan(x) ? "–" : string(round(x; digits))

function boot_spread(sub; B = 2000, rng = Xoshiro(1))
    seasons = unique(sub.season)
    groups = [sub[sub.season .== s, :] for s in seasons]
    vals = Float64[]
    for _ in 1:B
        g = reduce(vcat, groups[rand(rng, 1:length(groups), length(groups))])
        push!(vals, spread_ratio(g.logerr, g.wid80))
    end
    return quantile(vals, (0.05, 0.95))
end

function by_h(df)
    out = DataFrame()
    for g in groupby(df, [:d, :arm, :h])
        lo, hi = g.h[1] == 4 ? boot_spread(g) : (NaN, NaN)
        push!(out, (d = g.d[1], arm = g.arm[1], h = g.h[1], n = nrow(g), cov50 = mean(g.cov50),
            cov90 = mean(g.cov90), spread = spread_ratio(g.logerr, g.wid80), spread_lo = lo, spread_hi = hi,
            wis = mean(g.wis), wid80 = mean(g.wid80)))
    end
    return sort!(out, [:arm, :d, :h])
end

function main()
    df = CSV.read(joinpath(RESULTS, "tscv.csv"), DataFrame)
    fits = CSV.read(joinpath(RESULTS, "tscv_fits.csv"), DataFrame)
    io = open(joinpath(RESULTS, "summary.txt"), "w")
    say(x...) = (println(io, x...); println(x...))
    main_df = df[df.season .!= EXCL, :]
    ds = sort(unique(df.d))
    arms = sort(unique(df.arm))

    T = by_h(main_df)
    CSV.write(joinpath(RESULTS, "summary_by_h.csv"), T)
    say("## By d, arm, h (validation seasons except $EXCL; $(length(unique(main_df.season))) seasons, ",
        "$(length(unique(main_df.k))) origins)\n")
    say("| arm | d | spread h=1..4 | 90% CI spread h=4 | cov50 h=1..4 | cov90 h=1..4 | WIS×1e4 h=1..4 |")
    say("| --- | --- | --- | --- | --- | --- | --- |")
    for a in arms, d in ds
        s = T[(T.arm .== a) .& (T.d .== d), :]
        say("| $a | $d | ", join(fmt.(s.spread), ", "), " | (", fmt(s.spread_lo[4]), ", ", fmt(s.spread_hi[4]), ") | ",
            join(fmt.(s.cov50), ", "), " | ", join(fmt.(s.cov90), ", "), " | ", join(fmt.(1.0e4 .* s.wis), ", "), " |")
    end

    L = combine(groupby(df, [:season, :n_seasons, :d, :arm]), :wis => mean => :L)
    CSV.write(joinpath(RESULTS, "summary_L.csv"), L)
    say("\n## L(d) ×1e4 per season (mean WIS over origins and h = 1..4)\n")
    for a in arms
        say("$a:\n")
        say("| season | ", join(["d=$d" for d in ds], " | "), " | best d | (max−min)/mean |")
        say("| --- | ", join(fill("---", length(ds)), " | "), " | --- | --- |")
        for s in unique(L.season)
            v = [only(L.L[(L.season .== s) .& (L.d .== d) .& (L.arm .== a)]) for d in ds]
            say("| $s | ", join(fmt.(1.0e4 .* v), " | "), " | $(ds[argmin(v)]) | $(fmt((maximum(v) - minimum(v)) / mean(v))) |")
        end
        Lm = L[(L.arm .== a) .& (L.season .!= EXCL), :]
        M = [only(Lm.L[(Lm.season .== s) .& (Lm.d .== d)]) for s in unique(Lm.season), d in ds]
        rel = (maximum(M; dims = 2) .- minimum(M; dims = 2)) ./ mean(M; dims = 2)
        Δ = M[:, end] .- M[:, 1]
        say("\n$a, excluding $EXCL: mean (max−min)/mean across d = $(fmt(mean(rel))); ",
            "sd of log L between seasons (mean over d) = $(fmt(mean(std(log.(M); dims = 1)))); ",
            "between d (mean over seasons) = $(fmt(mean(std(log.(M); dims = 2)))); ",
            "ΔL(d=$(ds[end]) − d=$(ds[1])) ×1e4 = $(fmt(1.0e4 * mean(Δ))) ± $(fmt(1.0e4 * std(Δ) / sqrt(length(Δ)))) (SE)\n")
    end
    say("Ratio of L, arm / M0 (mean over seasons except $EXCL):\n")
    for a in arms, d in ds
        a == "M0" && continue
        r = [only(L.L[(L.season .== s) .& (L.d .== d) .& (L.arm .== a)]) / only(L.L[(L.season .== s) .& (L.d .== d) .& (L.arm .== "M0")])
             for s in unique(L.season) if s != EXCL]
        say("  $a, d = $d: $(fmt(mean(r); digits = 3)) (range $(fmt(minimum(r))) – $(fmt(maximum(r))))")
    end

    say("\n## $EXCL (reported separately)\n")
    X = by_h(df[df.season .== EXCL, :])
    for a in arms, d in ds
        s = X[(X.arm .== a) .& (X.d .== d), :]
        say("$a d=$d: spread h=4 $(fmt(s.spread[4])), cov90 h=4 $(fmt(s.cov90[4])), WIS×1e4 mean $(fmt(1.0e4 * mean(s.wis)))")
    end

    say("\n## Fitted parameters (σ_g, ϵ in Δlog y units; l_t in weeks) by training seasons\n")
    say("| arm | d | ", join(["$(n)" for n in sort(unique(fits.n_seasons))], " | "), " |")
    say("| --- | --- | ", join(fill("---", length(unique(fits.n_seasons))), " | "), " |")
    for a in ("M1", "M2"), d in ds
        s = sort(fits[(fits.arm .== a) .& (fits.d .== d), :], :n_seasons)
        say("| $a | $d | ", join(["$(fmt(r.σ_g; digits = 3)) / $(fmt(r.l_t; digits = 1)) / $(fmt(r.ϵ; digits = 3))" for r in eachrow(s)], " | "), " |")
    end
    for d in ds
        s = sort(fits[(fits.arm .== "M0") .& (fits.d .== d), :], :n_seasons)
        say("| M0 ϵ | $d | ", join([fmt(r.ϵ; digits = 3) for r in eachrow(s)], " | "), " |")
    end
    close(io)

    fig = Figure(size = (1100, 700))
    for (j, a) in enumerate(arms)
        ax = Axis(fig[1, j]; title = a, xlabel = "horizon h", ylabel = "spread ratio (actual / forecast)")
        hlines!(ax, [1.0]; color = :gray)
        for d in ds
            s = T[(T.arm .== a) .& (T.d .== d), :]
            scatterlines!(ax, s.h, s.spread; label = "d = $d")
        end
        j == 1 && axislegend(ax; position = :lt)
        ax2 = Axis(fig[2, j]; title = "$a: L(d) per season", xlabel = "d", ylabel = "L ×1e4 (log axis)", yscale = log10)
        for s in unique(L.season)
            s == EXCL && continue
            v = [only(L.L[(L.season .== s) .& (L.d .== d) .& (L.arm .== a)]) for d in ds]
            lines!(ax2, ds, 1.0e4 .* v; color = (:black, 0.4))
        end
    end
    ax3 = Axis(fig[1, 4]; title = "M2 σ_g (Δ log y)", xlabel = "training seasons")
    ax4 = Axis(fig[2, 4]; title = "M2 l_t (weeks)", xlabel = "training seasons", yscale = log10)
    for d in ds
        s = sort(fits[(fits.arm .== "M2") .& (fits.d .== d), :], :n_seasons)
        scatterlines!(ax3, s.n_seasons, s.σ_g; label = "d = $d")
        scatterlines!(ax4, s.n_seasons, s.l_t)
    end
    axislegend(ax3; position = :lt)
    save(joinpath(RESULTS, "summary.png"), fig)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
