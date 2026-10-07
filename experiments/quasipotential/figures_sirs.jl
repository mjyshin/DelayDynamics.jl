# Stage 2 (SIRS): robust seasonal split and figure, from the cached fits (results/sirs_<tag>.jls).
#
# Seasonal transport is taken as the mean flux in each week, E[v | θ]. Within a week slice the
# circulation w satisfies ∇·(ρw) = 0, which forces E[w | θ] = 0, so the slice mean of the flux
# is pure transport: the velocity of the cloud's centre, d/dt E[z̃ | θ]. (A change of the cloud's
# shape is then counted as circulation.) Data check: E[v̂ | θ] against the week-to-week change
# of the mean of z̃.
#
#   results/fig_sirs_<tag>.png, and a printed summary per run
#
# Run: julia --project=experiments/quasipotential experiments/quasipotential/figures_sirs.jl [tag ...]

using CairoMakie, Serialization, Statistics, LinearAlgebra
include(joinpath(@__DIR__, "gradgp.jl"))

const C_PULL, C_TRANS, C_CIRC = colorant"#2a78d6", colorant"#eb6834", colorant"#1baf7a"
const INK = colorant"#52514e"
const USEQ = cgrad([colorant"#eef4fc", colorant"#2a78d6", colorant"#0d2a52"])

function robust_split(F)
    wk = F.week[F.idx]
    v = [f[F.epi] for f in F.flux]
    g = [e[F.epi] for e in F.even]
    vbar = Dict(w => mean(v[wk .== w]) for w in unique(wk))          # E[v | week]
    transport = [vbar[w] for w in wk]
    circ = [a - b for (a, b) in zip(v, transport)]
    # Week means of z̃ over the whole series, and their centred weekly change
    Zt = F.Z[F.epi, :]
    zbar = [vec(mean(Zt[:, F.week .== w]; dims = 2)) for w in 0:51]
    dz = [(zbar[mod(w + 1, 52) + 1] - zbar[mod(w - 1, 52) + 1]) / 2 for w in 0:51]
    ws = sort(collect(keys(vbar)))
    check = relerr_vec([vbar[w] for w in ws], [dz[w + 1] for w in ws])
    blocks = 0:4:48
    e2(x, k) = mean(sum(abs2, x[i]) for i in k)
    shares = map(blocks) do b
        k = findall(w -> b ≤ w < b + 4, wk)
        s = [e2(g, k), e2(transport, k), e2(circ, k)]
        s ./ sum(s)
    end
    all_k = eachindex(wk)
    overall = let s = [e2(g, all_k), e2(transport, all_k), e2(circ, all_k)]
        s ./ sum(s)
    end
    return (; overall, shares, blocks, vbar, ws, zbar, dz, check)
end

relerr_vec(est, tru) = sqrt(sum(sum(abs2, a - b) for (a, b) in zip(est, tru)) / sum(sum(abs2, b) for b in tru))

function draw(tag)
    F = deserialize(joinpath(@__DIR__, "results", "sirs_$tag.jls"))
    S = robust_split(F)
    fig = Figure(size = (1100, 1050), fontsize = 14, backgroundcolor = :white)

    # A: shares across the season
    axA = Axis(fig[1, 1]; title = "Shares of the epidemic drift, by week of season", titlealign = :left,
        xlabel = "week of season (0 = summer trough)", ylabel = "share", limits = (nothing, (0, 1)),
        xgridvisible = false)
    x = collect(S.blocks) .+ 2
    for (j, (lab, col)) in enumerate((("landscape pull", C_PULL), ("seasonal transport", C_TRANS),
        ("circulation", C_CIRC)))
        scatterlines!(axA, x, [s[j] for s in S.shares]; color = col, label = lab, linewidth = 2, markersize = 8)
    end
    axislegend(axA; position = :lt, framevisible = false)

    # B: transport check, per epidemic coordinate
    axB = Axis(fig[1, 2]; title = "Transport check: mean flux vs movement of the mean",
        titlealign = :left, xlabel = "week of season", ylabel = "velocity (z̃ units / week)",
        xgridvisible = false)
    for (i, ls) in zip(eachindex(F.epi), (:solid, :dash))
        lines!(axB, S.ws, [S.vbar[w][i] for w in S.ws]; color = C_TRANS, linestyle = ls, linewidth = 2,
            label = "E[v̂ | week], z̃$i")
        lines!(axB, 0:51, [d[i] for d in S.dz]; color = INK, linestyle = ls, linewidth = 1.5,
            label = "Δ mean z̃$i")
    end
    Legend(fig[1, 3], axB; framevisible = false, labelsize = 11)

    # C: the seasonal loop of the cloud's centre, and the cloud at four weeks coloured by Û
    axC = Axis(fig[2, 1:2]; title = "Cloud at four weeks (colour: Û, own zero per week) and the loop of its centre",
        titlealign = :left, xlabel = "z̃₁", ylabel = "z̃₂", xgridvisible = false, ygridvisible = false)
    Zt = F.Z[F.epi, :]
    loop = reduce(hcat, S.zbar)
    lines!(axC, vcat(loop[1, :], loop[1, 1]), vcat(loop[2, :], loop[2, 1]); color = INK, linewidth = 2)
    hm = nothing
    for (k, w) in enumerate((8, 20, 32, 44))
        sel = abs.(mod.(F.week .- w .+ 26, 52) .- 26) .≤ 1
        hm = scatter!(axC, Zt[1, sel], Zt[2, sel]; color = F.Ûw[sel], colormap = USEQ,
            colorrange = (-2, 2), markersize = 6)
        c = S.zbar[w + 1]
        text!(axC, c[1], c[2]; text = "wk $w", color = INK, fontsize = 12, offset = (6, 6))
    end
    Colorbar(fig[2, 3], hm; label = "Û − mean of its week")

    # D: log incidence and Û along time (first 5 seasons)
    n5 = min(52 * 5, length(F.yk))
    axD1 = Axis(fig[3, 1:2]; ylabel = "log incidence", xgridvisible = false, xticklabelsvisible = false,
        title = "Log incidence and Û (own zero per week) along time", titlealign = :left)
    lines!(axD1, 1:n5, log.(F.yk[1:n5]); color = INK)
    axD2 = Axis(fig[4, 1:2]; ylabel = "Û − week mean", xlabel = "week", xgridvisible = false)
    lines!(axD2, 1:n5, F.Ûw[1:n5]; color = C_PULL)
    linkxaxes!(axD1, axD2)
    rowsize!(fig.layout, 2, Relative(0.4))
    save(joinpath(@__DIR__, "results", "fig_sirs_$tag.png"), fig; px_per_unit = 2)
    return S
end

tags = isempty(ARGS) ? ["s1_13", "s2_13", "s1_26", "s2_26"] : ARGS
for t in tags
    S = draw(t)
    println("$t: shares pull/transport/circulation = ", round.(S.overall; digits = 3),
        ";  transport check (mean flux vs movement of the mean) rel. error = ", round(S.check; digits = 3))
end
