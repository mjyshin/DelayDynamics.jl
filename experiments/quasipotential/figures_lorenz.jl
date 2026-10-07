# Figure for Stage 2 (Lorenz): the landscape Û and the flux on the embedded cloud, and Û along
# time next to x(t). Reads the cached fit results/lorenz_<tag>.jls from stage2_lorenz.jl.
#
#   results/fig_lorenz_<tag>.png
#
# Run: julia --project=experiments/quasipotential experiments/quasipotential/figures_lorenz.jl [tag]

using CairoMakie, Serialization, Statistics, LinearAlgebra
include(joinpath(@__DIR__, "gradgp.jl"))    # GradGP type, needed to deserialize

const ARROW = colorant"#eb6834"
const INK = colorant"#52514e"
const USEQ = cgrad([colorant"#eef4fc", colorant"#2a78d6", colorant"#0d2a52"])

tag = isempty(ARGS) ? "het_s1" : ARGS[1]
F = deserialize(joinpath(@__DIR__, "results", "lorenz_$tag.jls"))
Z, Û, x = F.Z, F.Û .- minimum(F.Û), F.x
xs = x[(end - size(Z, 2) + 1):end]          # x aligned with z (window end)
crange = (0.0, quantile(Û, 0.98))           # clip the few highest values for contrast

fig = Figure(size = (1000, 900), fontsize = 14, backgroundcolor = :white)
for (j, (a, b)) in enumerate(((1, 2), (1, 3)))
    ax = Axis(fig[1, j]; aspect = DataAspect(), title = "Û on the cloud, flux arrows: (z$a, z$b)",
        titlealign = :left, xlabel = "z$a", ylabel = "z$b", xgridvisible = false, ygridvisible = false)
    sc = scatter!(ax, Z[a, :], Z[b, :]; color = Û, colormap = USEQ, colorrange = crange,
        markersize = 5)
    P, Fl = F.flux_pts[1:3:end], F.flux[1:3:end]
    arrows2d!(ax, [p[a] for p in P], [p[b] for p in P], [f[a] for f in Fl], [f[b] for f in Fl];
        lengthscale = 0.02, color = (ARROW, 0.8), shaftwidth = 1.5, tipwidth = 6, tiplength = 6)
    j == 2 && Colorbar(fig[1, 3], sc; label = "Û (min = 0; light = valley)")
end

# Along time: x(t) and Û(z_t); shaded where x changes sign (a lobe switch)
win = 1:min(length(ARGS) > 2 ? parse(Int, ARGS[3]) : 400, length(xs))
dt_plot = length(ARGS) > 1 ? parse(Float64, ARGS[2]) : 0.05
t = (win .- 1) .* dt_plot
switch = [i for i in win[1:(end - 1)] if sign(xs[i]) != sign(xs[i + 1])]
ax1 = Axis(fig[2, 1:3]; ylabel = "x(t)", title = "x(t) and Û along the trajectory (vertical lines: lobe switches)",
    titlealign = :left, xgridvisible = false, xticklabelsvisible = false)
vlines!(ax1, (switch .- 1) .* dt_plot; color = (INK, 0.25))
lines!(ax1, t, xs[win]; color = INK, linewidth = 1.5)
ax2 = Axis(fig[3, 1:3]; ylabel = "Û(z_t)", xlabel = "time", xgridvisible = false)
vlines!(ax2, (switch .- 1) .* dt_plot; color = (INK, 0.25))
lines!(ax2, t, Û[win]; color = colorant"#2a78d6", linewidth = 1.5)
linkxaxes!(ax1, ax2)
rowsize!(fig.layout, 1, Relative(0.55))
save(joinpath(@__DIR__, "results", "fig_lorenz_$tag.png"), fig; px_per_unit = 2)

# Is Û higher at lobe switches than elsewhere?
sw_all = [i for i in 1:(length(xs) - 1) if sign(xs[i]) != sign(xs[i + 1])]
println("mean Û at lobe switches: ", round(mean(Û[sw_all]); digits = 2),
    "  elsewhere: ", round(mean(Û[setdiff(eachindex(Û), sw_all)]); digits = 2),
    "  (switches: $(length(sw_all)))")
