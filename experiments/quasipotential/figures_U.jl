# Figure for Stage 1d: exact vs estimated landscape U, and seasonal transport ∇ψ.
#
#   results/fig_U.png   row 1: Stuart–Landau, U exact | Û (route a)
#                       row 2: forced system at week 13, U(z̃|w) exact | Û, with ∇ψ̂ vs m′
#
# Run: julia --project=experiments/quasipotential experiments/quasipotential/figures_U.jl

include(joinpath(@__DIR__, "stage1d.jl"))
using CairoMakie, Serialization

const TRUTH = colorant"#2a78d6"
const ESTIMATE = colorant"#eb6834"
const CLOUD = colorant"#c3c2b7"
const INK = colorant"#52514e"

function fit_U_psi(sys, noise; rng, n = 1000, n_sub = 400, Δt = 0.12)
    Z = simulate(sys, Δt, n; rng)
    fwd = row_gps(Propagator(ColVecs(Z); prop_mode = DeltaMode(), Δt = 1, noise))[1:2]
    bwd = row_gps(Propagator(ColVecs(reverse(Z; dims = 2)); prop_mode = DeltaMode(), Δt = 1, noise))[1:2]
    idx = sort(randperm(rng, n)[1:n_sub])
    X = Z[:, idx]
    T = fields_at(fwd, bwd, collect(eachcol(X)), Δt)
    gpU = fit_gradgp(X, reduce(hcat, [-(e - v) ./ d for (e, v, d) in zip(T.even, T.∇D̂, T.D̂)]); dims = [1, 2])
    gpψ = fit_gradgp(X, reduce(hcat, T.flux); dims = [1, 2], fixed_l = gpU.l)
    return (; Z, gpU, gpψ)
end

# Values on a grid, NaN where no data are near (no extrapolated landscape)
function grid_values(f, cloud, g; r = 0.3)
    [minimum(sum(abs2, [a, b] .- c) for c in eachcol(cloud)) < r^2 ? f([a, b]) : NaN for a in g, b in g]
end

# U as a sequential heatmap (one hue, light = low U = valley), NaN cells transparent.
# Contour lines were dropped: Makie 0.24's contour errors on some masked level sets.
const USEQ = cgrad([colorant"#eef4fc", colorant"#2a78d6", colorant"#0d2a52"])
function landscape_panel!(ax, g, V, crange, cloud)
    hm = heatmap!(ax, g, g, V; colormap = USEQ, colorrange = crange, nan_color = :transparent)
    scatter!(ax, cloud[1, :], cloud[2, :]; color = (CLOUD, 0.7), markersize = 2.5)
    return hm
end

sl = stuart_landau()
fs = Forced()
cache = joinpath(@__DIR__, "results", "fields_U.jls")      # delete to refit
F_sl, F_fc = isfile(cache) ? deserialize(cache) :
             let f = (fit_U_psi(sl, Homoscedastic(); rng = Xoshiro(5002)),
                     fit_U_psi(fs, Homoscedastic(); rng = Xoshiro(5003)))
                 serialize(cache, f)
                 f
             end

fig = Figure(size = (1000, 900), fontsize = 14, backgroundcolor = :white)

# Row 1: Stuart–Landau (U defined up to a constant: shift both so their minimum is 0)
g = range(-1.6, 1.6; length = 60)
Ue = grid_values(x -> exact_U(sl, x), F_sl.Z, g)
Uh = grid_values(x -> gp_predict(F_sl.gpU, x), F_sl.Z, g)
Ue .-= minimum(filter(!isnan, Ue)); Uh .-= minimum(filter(!isnan, Uh))
crange = (0.0, maximum(filter(!isnan, Ue)))
for (j, (V, ttl)) in enumerate(((Ue, "exact U"), (Uh, "estimate Û (time reversal + gradient GP)")))
    ax = Axis(fig[1, j]; aspect = DataAspect(), title = "Stuart–Landau: $ttl", titlealign = :left,
        xlabel = "z₁", ylabel = "z₂", xgridvisible = false, ygridvisible = false)
    hm = landscape_panel!(ax, g, V, crange, F_sl.Z)
    j == 2 && Colorbar(fig[1, 3], hm; label = "U (min = 0)")
end

# Row 2: forced system at week 13 (U(z̃|w) up to a constant for that week)
w₀ = 13 * 0.12
near = abs.(F_fc.Z[3, :] .- w₀) .≤ 2 * 0.12
cloud = F_fc.Z[1:2, near]
g2 = range(-3.0, 3.0; length = 60)
Ue2 = grid_values(x -> exact_U(fs, vcat(x, w₀)), cloud, g2; r = 0.6)
Uh2 = grid_values(x -> gp_predict(F_fc.gpU, vcat(x, w₀)), cloud, g2; r = 0.6)
Ue2 .-= minimum(filter(!isnan, Ue2)); Uh2 .-= minimum(filter(!isnan, Uh2))
crange2 = (0.0, maximum(filter(!isnan, Ue2)))
ga = range(-2.5, 2.5; length = 9)
arrow_pts = [[a, b] for a in ga for b in ga if minimum(sum(abs2, [a, b] .- c) for c in eachcol(cloud)) < 0.36]
for (j, (V, ttl)) in enumerate(((Ue2, "exact U(z̃ | w), m′ arrows"), (Uh2, "Û(z̃ | w), ∇ψ̂ arrows")))
    ax = Axis(fig[2, j]; aspect = DataAspect(), title = "Forced, week 13: $ttl", titlealign = :left,
        xlabel = "z̃₁", ylabel = "z̃₂", xgridvisible = false, ygridvisible = false,
        limits = ((-3, 3), (-3, 3)))
    hm = landscape_panel!(ax, g2, V, crange2, cloud)
    j == 2 && Colorbar(fig[2, 3], hm; label = "U(z̃ | w) (min = 0)")
    vec_at(p) = j == 1 ? centre(fs, w₀)[2] : gp_predict_grad(F_fc.gpψ, vcat(p, w₀))
    V2 = [vec_at(p) for p in arrow_pts]
    arrows2d!(ax, first.(arrow_pts), last.(arrow_pts), first.(V2), last.(V2);
        lengthscale = 0.35, color = j == 1 ? colorant"#eb6834" : colorant"#eb6834", shaftwidth = 2, tipwidth = 8, tiplength = 8)
end
Label(fig[3, 1:2], "Grey dots: data (near the week-13 slice in row 2). Colour: U, light = valley, same scale within a row;\n" *
                   "U is fixed up to a constant (minimum set to 0). Orange arrows: seasonal transport (left exact m′, right ∇ψ̂).";
    color = INK, fontsize = 12, tellwidth = false)
save(joinpath(@__DIR__, "results", "fig_U.png"), fig; px_per_unit = 2)
println("saved fig_U.png")
