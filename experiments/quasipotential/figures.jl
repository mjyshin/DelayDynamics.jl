# Figures for Stage 1: estimated vs true fields, and error against series length.
#
#   results/fig_fields.png  flux and landscape-pull arrows (truth vs time-reversal estimate)
#                           over the data cloud, Δt = 0.12, n = 1000, seed 1
#   results/fig_error.png   relative error against the number of loops / seasons
#
# The fitted fields are cached in results/fields.jls; delete it to refit.
#
# Run: julia --project=experiments/quasipotential experiments/quasipotential/figures.jl

include(joinpath(@__DIR__, "stage1c.jl"))    # also brings in stage1.jl
using CairoMakie, Serialization, DelimitedFiles

const TRUTH = colorant"#2a78d6"      # categorical slot 1 (blue)
const ESTIMATE = colorant"#eb6834"   # slot 2 (orange)
const THIRD = colorant"#1baf7a"      # slot 3 (aqua)
const CLOUD = colorant"#c3c2b7"
const INK = colorant"#52514e"

## Field estimates on a grid ##

# Grid points within `r` of some data point (no arrows where there is no data)
function grid_near(X, lims; k = 15, r = 0.25)
    g = range(lims...; length = k)
    pts = [[a, b] for a in g for b in g]
    return filter(p -> minimum(sum(abs2, p .- x) for x in eachcol(X)) < r^2, pts)
end

function split_fields(fwd, bwd, pts, Δt)
    μ̂ = [drift(fwd, x, Δt) for x in pts]
    μ̄ = [drift(bwd, x, Δt) for x in pts]
    ∇D̂ = [(div_diffusion(fwd, x, Δt) + div_diffusion(bwd, x, Δt))[1:2] / 2 for x in pts]
    flux = [(f - b)[1:2] / 2 for (f, b) in zip(μ̂, μ̄)]
    land = [(f + b)[1:2] / 2 - v for (f, b, v) in zip(μ̂, μ̄, ∇D̂)]
    return flux, land
end

function autonomous_fields(sys, Δt, n, lims; rng)
    Z = simulate(sys, Δt, n; rng)
    fwd = row_gps(Propagator(ColVecs(Z); prop_mode = DeltaMode(), Δt = 1))
    bwd = row_gps(Propagator(ColVecs(reverse(Z; dims = 2)); prop_mode = DeltaMode(), Δt = 1))
    pts = grid_near(Z, lims)
    flux, land = split_fields(fwd, bwd, pts, Δt)
    return (; name = sys.name, cloud = Z, pts, flux, land,
        flux_true = [true_flux(sys, z) for z in pts],
        land_true = [sys.D * sys.score(z) for z in pts])
end

# Forced system: one week w₀; the cloud shows points within ±2 weeks of it
function forced_fields(sys::Forced, Δt, n, lims, w₀; rng)
    Z = simulate(sys, Δt, n; rng)
    fwd = row_gps(Propagator(ColVecs(Z); prop_mode = DeltaMode(), Δt = 1))[1:2]
    bwd = row_gps(Propagator(ColVecs(reverse(Z; dims = 2)); prop_mode = DeltaMode(), Δt = 1))[1:2]
    near = abs.(Z[3, :] .- w₀) .≤ 2Δt
    cloud = Z[1:2, near]
    pts2 = grid_near(cloud, lims; r = 0.4)
    pts = [vcat(p, w₀) for p in pts2]
    flux, land = split_fields(fwd, bwd, pts, Δt)
    return (; name = "Forced, week $(round(Int, w₀ / Δt)) of 52", cloud, pts = pts2, flux, land,
        flux_true = [true_flux(sys, p, w₀) for p in pts2],
        land_true = [true_landscape(sys, p, w₀) for p in pts2])
end

cache = joinpath(@__DIR__, "results", "fields.jls")
fields = if isfile(cache)
    deserialize(cache)
else
    f = [autonomous_fields(rotating_ou(), 0.12, 1000, (-2.4, 2.4); rng = Xoshiro(2000)),
        autonomous_fields(stuart_landau(), 0.12, 1000, (-1.6, 1.6); rng = Xoshiro(2001)),
        forced_fields(Forced(), 0.12, 1000, (-3.0, 3.0), 13 * 0.12; rng = Xoshiro(2002))]
    serialize(cache, f)
    f
end

## Figure 1: fields ##

function arrows_panel!(ax, F, est, tru; scale)
    scatter!(ax, F.cloud[1, :], F.cloud[2, :]; color = (CLOUD, 0.5), markersize = 3)
    xs, ys = first.(F.pts), last.(F.pts)
    arrows2d!(ax, xs, ys, first.(tru), last.(tru); lengthscale = scale, color = TRUTH,
        shaftwidth = 2, tipwidth = 7, tiplength = 7)
    arrows2d!(ax, xs, ys, first.(est), last.(est); lengthscale = scale, color = ESTIMATE,
        shaftwidth = 2, tipwidth = 7, tiplength = 7)
end

fig = Figure(size = (900, 1300), fontsize = 14, backgroundcolor = :white)
for (i, F) in enumerate(fields)
    span = maximum(abs, F.cloud) * 1.05
    scale = 0.12 * span / maximum(norm, vcat(F.flux_true, F.land_true))
    for (j, (est, tru, what)) in enumerate(((F.flux, F.flux_true, "flux J/ρ"),
        (F.land, F.land_true, "landscape pull 𝐃∇log ρ")))
        err = relerr(est, tru)
        ax = Axis(fig[i, j]; aspect = DataAspect(), title = "$(F.name): $what",
            subtitle = "relative error on this grid: $(round(err; digits = 2))",
            titlealign = :left, subtitlecolor = INK, xgridvisible = false, ygridvisible = false,
            xlabel = "z₁", ylabel = "z₂", limits = ((-span, span), (-span, span)))
        arrows_panel!(ax, F, est, tru; scale)
    end
end
Legend(fig[length(fields) + 1, 1:2],
    [MarkerElement(color = (CLOUD, 0.8), marker = :circle, markersize = 8),
        LineElement(color = TRUTH, linewidth = 3), LineElement(color = ESTIMATE, linewidth = 3)],
    ["data cloud (z_t)", "truth", "estimate (time reversal)"];
    orientation = :horizontal, framevisible = false)
save(joinpath(@__DIR__, "results", "fig_fields.png"), fig; px_per_unit = 2)

## Figure 2: error against series length (Δt = 0.12) ##

function read_tsv(name)
    M, H = readdlm(joinpath(@__DIR__, "results", name), '\t'; header = true)
    return [Dict(zip(vec(H), M[r, :])) for r in axes(M, 1)]
end

loops(Δt, n, period) = n * Δt / period
series = [
    ("rotating OU", [r for r in read_tsv("stage1b.tsv") if r["system"] == "rotating OU" && r["Δt"] == 0.12],
        "flux_1", "land_1", 2π, TRUTH),
    ("Stuart–Landau", [r for r in read_tsv("stage1b.tsv") if r["system"] == "Stuart–Landau" && r["Δt"] == 0.12],
        "flux_1", "land_1", 2π, ESTIMATE),
    ("forced (seasonal)", read_tsv("stage1c.tsv"), "flux", "land", P, THIRD)]

fig2 = Figure(size = (900, 380), fontsize = 14, backgroundcolor = :white)
axes2 = Axis[]
for (j, (what, key)) in enumerate((("flux J/ρ", 3), ("landscape pull", 4)))
    ax = Axis(fig2[1, j]; title = what, titlealign = :left, xscale = log2,
        xlabel = "loops (seasons) in the series", ylabel = j == 1 ? "relative error" : "",
        xticks = [5, 10, 20], limits = (nothing, (0, nothing)), xgridvisible = false)
    push!(axes2, ax)
    for (name, rows, kf, kl, period, col) in series
        k = key == 3 ? kf : kl
        x = [loops(r["Δt"], r["n"], period) for r in rows]
        y = [Float64(r[k]) for r in rows]
        scatter!(ax, x, y; color = (col, 0.35), markersize = 9)
        xs = sort(unique(round.(x; digits = 2)))
        ym = [mean(y[round.(x; digits = 2) .== v]) for v in xs]
        scatterlines!(ax, xs, ym; color = col, linewidth = 2, markersize = 9, label = name)
    end
    vlines!(ax, [13]; color = (INK, 0.6), linestyle = :dash, linewidth = 1)
    text!(ax, 13, 0; text = " flu ≈ 13 seasons", align = (:left, :bottom), color = INK, fontsize = 12)
end
Legend(fig2[2, 1:2], axes2[1]; orientation = :horizontal, framevisible = false,
    unique = true)
save(joinpath(@__DIR__, "results", "fig_error.png"), fig2; px_per_unit = 2)
println("saved figures")
