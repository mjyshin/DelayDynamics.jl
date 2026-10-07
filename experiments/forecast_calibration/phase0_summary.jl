# Phase 0 summary: WIS, coverage, and interval width by d and horizon, the draft's Eq. (8)
# selection by season, and a figure.
#
#   results/phase0_summary_<ext>.tsv, results/fig_phase0_<ext>.png
#
# Run: julia --project=experiments/forecast_calibration experiments/forecast_calibration/phase0_summary.jl [on|off]

using DelimitedFiles, Statistics, CairoMakie

ext = isempty(ARGS) ? "on" : ARGS[1]
M, hdr = readdlm(joinpath(@__DIR__, "results", "phase0_ext_$ext.tsv"), '\t'; header = true)
col(name) = M[:, findfirst(==(name), vec(hdr))]
d, season, t, h = Int.(col("d")), Int.(col("season")), Int.(col("t")), Int.(col("h"))
wisv = Float64.(col("wis"))
cov = Dict(L => Float64.(col("cov$L")) for L in (50, 80, 95))
wid = Dict(L => Float64.(col("wlog$L")) for L in (50, 80, 95))
ds = sort(unique(d))
seasons = sort(unique(season))
H = maximum(h)

# Per d and horizon
rows = []
for dd in ds, hh in 1:H
    k = (d .== dd) .& (h .== hh)
    push!(rows, (dd, hh, mean(wisv[k]), mean(cov[50][k]), mean(cov[80][k]), mean(cov[95][k]),
        mean(wid[50][k]), mean(wid[80][k]), mean(wid[95][k])))
end
open(joinpath(@__DIR__, "results", "phase0_summary_$ext.tsv"), "w") do io
    println(io, join(["d", "h", "wis", "cov50", "cov80", "cov95", "wlog50", "wlog80", "wlog95"], '\t'))
    for r in rows
        println(io, join((x isa AbstractFloat ? round(x; sigdigits = 3) : x for x in r), '\t'))
    end
end

# The draft's Eq. (8): risk of a season = WIS averaged over horizon and its epidemic weeks;
# past-averaged with weights α = 1, 2, … (oldest first), normalised to mean 1
risk(dd, s) = mean(wisv[(d .== dd) .& (season .== s)])
dhat = map(eachindex(seasons)) do j
    past = seasons[1:j]
    α = collect(1.0:j)
    α ./= mean(α)
    n_wk = [count((d .== ds[1]) .& (season .== s) .& (h .== 1)) for s in past]
    L = [sum(α[i] * risk(dd, past[i]) * n_wk[i] for i in eachindex(past)) / sum(n_wk) for dd in ds]
    ds[argmin(L)]
end

println("d\tWIS(all h)\tcov80 h1..h$H\twidth80 h1..h$H")
for dd in ds
    k = d .== dd
    c = [round(mean(cov[80][k .& (h .== hh)]); digits = 2) for hh in 1:H]
    wv = [round(mean(wid[80][k .& (h .== hh)]); digits = 2) for hh in 1:H]
    println("$dd\t$(round(mean(wisv[k]); sigdigits = 3))\t$c\t$wv")
end
println("selected d by season (Eq. 8, after each season): ", collect(zip(seasons, dhat)))

# Figure: WIS, 80% coverage, and 80% log-width against d, one line per horizon
C = [colorant"#2a78d6", colorant"#eb6834", colorant"#1baf7a", colorant"#4a3aa7"]
fig = Figure(size = (1100, 380), fontsize = 14, backgroundcolor = :white)
panels = (("mean WIS (raw scale)", r -> r[3], nothing), ("80% coverage", r -> r[5], 0.8),
    ("80% interval width (log scale)", r -> r[8], nothing))
for (j, (ttl, f, ref)) in enumerate(panels)
    ax = Axis(fig[1, j]; title = ttl, titlealign = :left, xlabel = "d", xticks = ds,
        xgridvisible = false)
    ref === nothing || hlines!(ax, [ref]; color = (:black, 0.4), linestyle = :dash)
    for hh in 1:H
        rr = [r for r in rows if r[2] == hh]
        scatterlines!(ax, [r[1] for r in rr], [f(r) for r in rr]; color = C[hh], label = "h = $hh",
            linewidth = 2, markersize = 8)
    end
end
Legend(fig[1, 4], fig.content[1]; framevisible = false)
save(joinpath(@__DIR__, "results", "fig_phase0_$ext.png"), fig; px_per_unit = 2)
