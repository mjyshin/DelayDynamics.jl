# Check of step 3 reading 2: at each origin, the M2 g posterior along the observed path
# (h = 1..4): mean |E g|, and sd of g against σ_g; summed over 4 steps, against √4·ϵ.
#
# Run: julia --project=experiments/season_gp experiments/season_gp/gcheck.jl

include(joinpath(@__DIR__, "common.jl"))

function gcheck(; ds = (2, 12), seasons = ("2018-2019", "2023-2024", "2025-2026"))
    data = flu_data()
    for d in ds, s in seasons
        n_tr = findfirst(==(s), data.season) - 1
        inp = make_inputs(data, n_tr, d)
        X, Δ = training_set(inp, data, d:(n_tr - 1))
        f0 = fit_arm(:M0, X, Δ)
        f = fit_arm(:M2, X, Δ; θ0 = f0.θ)
        m1, sd1, sdsum, msum = Float64[], Float64[], Float64[], Float64[]
        for k in flu_origins(data, s)
            gp = g_origin_posterior(f, inp, data, k)
            Xf = ColVecs(reduce(hcat, gp_input(inp, i) for i in k:(k + 3)))
            μ, Σ = AbstractGPs.mean_and_cov(gp(Xf, 1.0e-9))
            push!(m1, abs(μ[1])); push!(sd1, sqrt(Σ[1, 1])); push!(sdsum, sqrt(sum(Σ))); push!(msum, abs(sum(μ)))
        end
        sc = f.sΔ
        println("d = $d, $s: σ_g = $(round(f.θ.σ_g * sc; digits = 3)), l_t = $(round(f.θ.l_t; digits = 1)), ϵ = $(round(f.θ.ϵ * sc; digits = 3)); ",
            "h=1: |E g| $(round(mean(m1) * sc; digits = 3)), sd g $(round(mean(sd1) * sc; digits = 3)); ",
            "sum over 4 steps: |E Σg| $(round(mean(msum) * sc; digits = 3)), sd Σg $(round(mean(sdsum) * sc; digits = 3)) vs 2ϵ $(round(2 * f.θ.ϵ * sc; digits = 3))")
    end
end

gcheck()
