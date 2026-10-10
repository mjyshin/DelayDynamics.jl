# Step 1, label-free diagnostic (notes/season_gp_review.md §E): M0 fit on every season
# before 2024-2025; correlation of the standardized LOO residuals, binned by time lag |Δt|
# and by distance in f's kernel metric ‖(x_i − x_j) ./ l‖ (phase inputs only, no t).
#
# Reading (review §E): high at small |Δt| for any distance → η(t) (M1); high only at small
# |Δt| and small distance → §3a product (M2); high at small distance for every |Δt| → f misfit.
#
# Run: julia --project=experiments/season_gp experiments/season_gp/diag.jl

include(joinpath(@__DIR__, "common.jl"))
using CairoMakie

const DT_BINS = [1:1, 2:2, 3:3, 4:6, 7:12, 13:26, 27:45, 46:58, 59:104, 105:10_000]
const DZ_EDGES = [0.0, 0.5, 1.0, 2.0, 4.0, Inf]

# Standardized LOO residuals: e_i = α_i / √[C⁻¹]_ii (unit variance under the model)
loo_std(f::GPFit) = f.post.data.α ./ sqrt.(HGP._inv_diag(f.post))

function residual_correlation(f::GPFit, rows)
    e = loo_std(f)
    Xz = f.X[1:(f.P), :] ./ f.θ.l
    n = length(e)
    ve = mean(abs2, e)
    S = zeros(length(DT_BINS), length(DZ_EDGES) - 1)
    C = zeros(Int, size(S))
    for a in 1:n, b in (a + 1):n
        Δt = rows[b] - rows[a]
        ib = findfirst(r -> Δt in r, DT_BINS)
        dz = norm(view(Xz, :, a) .- view(Xz, :, b))
        jb = searchsortedlast(DZ_EDGES, dz)
        S[ib, jb] += e[a] * e[b]
        C[ib, jb] += 1
    end
    return S ./ max.(C, 1) ./ ve, C, ve
end

# Leave-block-out residuals (fixed 26-week blocks, label-free): r_B = [C⁻¹]_BB⁻¹ α_B, with
# model covariance [C⁻¹]_BB⁻¹. Returns the empirical and model-implied correlation by |Δt|
# within blocks (lags 1..BLOCK−1).
const BLOCK = 26
function block_correlation(f::GPFit; mask = trues(length(f.ỹ)))
    Ci = inv(f.post.data.C)
    α = f.post.data.α
    n = length(α)
    emp = zeros(BLOCK - 1)
    imp = zeros(BLOCK - 1)
    cnt = zeros(Int, BLOCK - 1)
    for b0 in 1:BLOCK:(n - BLOCK + 1)
        B = b0:(b0 + BLOCK - 1)
        Σ = inv(Symmetric(Ci[B, B]))
        r = Σ * α[B]
        s = sqrt.(diag(Σ))
        e = r ./ s
        R = Σ ./ (s * s')
        for a in 1:BLOCK, b in (a + 1):BLOCK
            mask[B[a]] && mask[B[b]] || continue
            emp[b - a] += e[a] * e[b]
            imp[b - a] += R[a, b]
            cnt[b - a] += 1
        end
    end
    return emp ./ cnt, imp ./ cnt, cnt
end

function run_diag(; ds = (2, 12))
    data = flu_data()
    n_tr = findfirst(==("2024-2025"), data.season) - 1
    out = joinpath(RESULTS, "diag_loo_corr.csv")
    tab = DataFrame()
    btab = DataFrame()
    fig = Figure(size = (900, 700))
    for (p, d) in enumerate(ds)
        inp = make_inputs(data, n_tr, d)
        rows = d:(n_tr - 1)
        X, Δ = training_set(inp, data, rows)
        t = @elapsed f = fit_arm(:M0, X, Δ)
        R, C, ve = residual_correlation(f, collect(rows))
        println("d = $d: n = $(length(rows)), fit $(round(t; digits = 1)) s, θ = $(f.θ), mean e² = $(round(ve; digits = 3))")
        emp, imp, cnt = block_correlation(f)
        for lag in eachindex(emp)
            push!(btab, (d = d, subset = "all", lag = lag, emp = emp[lag], implied = imp[lag], npairs = cnt[lag]))
        end
        uq = data.u[collect(rows)]
        empH, impH, cntH = block_correlation(f; mask = uq .> quantile(uq, 0.75))
        for lag in eachindex(empH)
            push!(btab, (d = d, subset = "u>q75", lag = lag, emp = empH[lag], implied = impH[lag], npairs = cntH[lag]))
        end
        ax2 = Axis(fig[2, p]; title = "d = $d, leave-26-week-block-out", xlabel = "|Δt| (weeks)", ylabel = "residual corr.")
        hlines!(ax2, [0.0]; color = :gray)
        scatterlines!(ax2, eachindex(emp), emp; label = "empirical")
        lines!(ax2, eachindex(imp), imp; label = "model-implied (M0)", linestyle = :dash)
        okH = cntH .≥ 20
        scatterlines!(ax2, findall(okH), empH[okH]; label = "empirical, u > q75")
        lines!(ax2, findall(okH), impH[okH]; label = "implied, u > q75", linestyle = :dash)
        p == length(ds) && axislegend(ax2; position = :rt, labelsize = 10)
        for (i, r) in enumerate(DT_BINS), j in 1:(length(DZ_EDGES) - 1)
            push!(tab, (d = d, dt_lo = first(r), dt_hi = last(r), dz_lo = DZ_EDGES[j], dz_hi = DZ_EDGES[j + 1],
                corr = R[i, j], npairs = C[i, j]))
        end
        ax = Axis(fig[1, p]; title = "d = $d", xlabel = "time-lag bin |Δt| (weeks)", ylabel = "LOO residual corr.",
            xticks = (1:length(DT_BINS), [first(r) == last(r) ? "$(first(r))" : "$(first(r))–$(min(last(r), 999))" for r in DT_BINS]),
            xticklabelrotation = π / 4)
        hlines!(ax, [0.0]; color = :gray)
        for j in 1:(length(DZ_EDGES) - 1)
            ok = C[:, j] .≥ 30
            any(ok) || continue
            scatterlines!(ax, findall(ok), R[ok, j]; label = "‖Δz‖/l ∈ [$(DZ_EDGES[j]), $(DZ_EDGES[j + 1]))")
        end
        p == length(ds) && axislegend(ax; position = :rt, labelsize = 10)
    end
    CSV.write(out, tab)
    CSV.write(joinpath(RESULTS, "diag_block_corr.csv"), btab)
    save(joinpath(RESULTS, "diag_loo_corr.png"), fig)
    return tab, btab
end

if abspath(PROGRAM_FILE) == @__FILE__
    tab, btab = run_diag()
    for d in unique(btab.d)
        for sub in ("all", "u>q75")
            s = btab[(btab.d .== d) .& (btab.subset .== sub), :]
            println("\nd = $d, block LOO ($sub), lags 1..25: empirical − implied = ", round.(s.emp .- s.implied; digits = 2))
            println("   empirical = ", round.(s.emp; digits = 2), "\n   pairs = ", s.npairs)
        end
    end
    for d in unique(tab.d)
        println("\nd = $d: corr (pairs) by |Δt| bin (rows) and ‖Δz‖/l bin (columns)")
        sub = tab[tab.d .== d, :]
        for r in DT_BINS
            s = sub[sub.dt_lo .== first(r), :]
            println(rpad("$(first(r))–$(last(r))", 12), join([s.npairs[j] ≥ 30 ? lpad(string(round(s.corr[j]; digits = 2), " (", s.npairs[j], ")"), 16) : lpad("–", 16) for j in 1:nrow(s)]))
        end
    end
end
