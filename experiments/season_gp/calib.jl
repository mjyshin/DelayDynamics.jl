# Does a held-out-calibrated one-step noise give calibrated h-step forecasts by
# autoregression? M0 signal fit unchanged (flu TSCV setup of tscv.jl); only the rollout
# noise changes.
#
# Leave-block-out residuals from the M0 fit, closed form: r_B = Σ_B α_B with
# Σ_B = ([C⁻¹]_BB)⁻¹ = Cov(r_B) under the model. Contiguous blocks of the training pairs;
# the 2019–22 splice is a block edge. Standardized target units throughout.
#   A_hom  ϵ_new² = max(mean_i(r_i² − Σ_ii + ϵ²), ϵ²)
#   A_het  ImprovedMLHGP noise stage (v = 1), signal not refit: pseudo-targets
#          z_i = |r_i| ϵ / √Σ_ii (variance ϵ² under the model); noise GP = the package's
#          homoscedastic fit on (x without t, z), Matérn 5/2; ϵ(x) = max(s_v μ_z(x), ϵ)
#   B      A_het + AR(1) kicks; ϕ from the within-block autocorrelation ρ_k of r_i / √Σ_ii:
#          ρ₂/ρ₁ if ρ₁ > 0, else ρ₃/ρ₂ (0 if ρ₂ ≤ 0); capped at 0.95
# Primary block = 52 weeks; d + H and 26 as stability checks (ϵ_new and ϕ only).
#
# Run: julia --project=experiments/season_gp experiments/season_gp/calib.jl [N] [d ...]

include(joinpath(@__DIR__, "common.jl"))

const H = 4
const VALID = ["2012-2013", "2013-2014", "2014-2015", "2015-2016", "2016-2017", "2017-2018",
    "2018-2019", "2022-2023", "2023-2024", "2024-2025", "2025-2026"]
const EXCL = "2024-2025"
const ARMS = ("M0", "A_hom", "A_het", "B")
const PHI_CAP = 0.95

rms(x) = sqrt(mean(abs2, x))

# Contiguous blocks of length L over training rows, restarting at the splice
function make_blocks(rows, splice, L)
    segs = splice === nothing ? [eachindex(rows)] :
           [findall(<(splice), rows), findall(≥(splice), rows)]
    blocks = UnitRange{Int}[]
    for seg in segs
        isempty(seg) && continue
        for b0 in first(seg):L:last(seg)
            push!(blocks, b0:min(b0 + L - 1, last(seg)))
        end
    end
    return blocks
end

function block_residuals(f::GPFit, blocks)
    Ci = inv(f.post.data.C)
    α = f.post.data.α
    r = similar(α)
    s2 = similar(α)
    for B in blocks
        Σ = inv(Symmetric(Ci[B, B]))
        r[B] .= Σ * α[B]
        s2[B] .= diag(Σ)
    end
    return r, s2
end

function block_acf(z, blocks; lags = 1:4)
    m2 = mean(abs2, z)
    return [begin
                num, cnt = 0.0, 0
                for B in blocks, i in first(B):(last(B) - l)
                    num += z[i] * z[i + l]
                    cnt += 1
                end
                num / cnt / m2
            end for l in lags]
end

function choose_ϕ(ρ)
    raw = ρ[1] > 0 ? ρ[2] / ρ[1] : (ρ[2] > 0 ? ρ[3] / ρ[2] : 0.0)
    return clamp(raw, 0.0, PHI_CAP), raw ≥ PHI_CAP
end

function run_calib(; N = 300, ds = (2, 6, 12), seasons = VALID)
    data = flu_data()
    splice = findfirst(==("2022-2023"), data.season)
    res = DataFrame()
    par = DataFrame()
    for d in ds, s in seasons
        n_tr = findfirst(==(s), data.season) - 1
        inp = make_inputs(data, n_tr, d)
        rows = collect(d:(n_tr - 1))
        X, Δ = training_set(inp, data, rows)
        t_fit = @elapsed f = fit_arm(:M0, X, Δ)
        ϵ = f.θ.ϵ
        sp = splice ≤ n_tr ? splice : nothing
        arms = nothing
        for L in (d + H, 26, 52)
            blocks = make_blocks(rows, sp, L)
            r, s2 = block_residuals(f, blocks)
            ϵnew = sqrt(max(mean(r .^ 2 .- s2 .+ ϵ^2), ϵ^2))
            ρ = block_acf(r ./ sqrt.(s2), blocks)
            ϕ, capped = choose_ϕ(ρ)
            ϵhet = NaN
            if L == 52
                z = abs.(r) .* ϵ ./ sqrt.(s2)
                gp2 = DelayDynamics.fit(AbstractHomoscedasticGP, ColVecs(f.X[1:(f.P), :]), z; kernel = Matern52Kernel())
                sv = HGP.correction_factor(1)
                ϵfun = Xs -> max.(sv .* mean(gp2.ρ, ColVecs(Xs[1:(f.P), :])), ϵ)
                ϵhet = rms(ϵfun(f.X)) * f.sΔ
                fh = fit_arm(:M0, X, Δ; fixed_θ = (f.θ..., ϵ = ϵnew))
                arms = Dict("M0" => (f, (;)), "A_hom" => (fh, (;)),
                    "A_het" => (f, (; ϵfun)), "B" => (f, (; ϵfun, ϕ)))
            end
            push!(par, (d = d, season = s, block = L, ϵ = ϵ * f.sΔ, ϵ_new = ϵnew * f.sΔ, ϵ_het_rms = ϵhet,
                ratio_r2 = mean(r .^ 2 ./ s2), ρ1 = ρ[1], ρ2 = ρ[2], ρ3 = ρ[3], ρ4 = ρ[4],
                ϕ = ϕ, capped = capped, t_fit = t_fit))
        end
        t_roll = @elapsed for k in flu_origins(data, s; H), a in ARMS
            fa, kw = arms[a]
            U = rollout(fa, inp, data, k, H, N; rng_ξ = Xoshiro(hash((d, k))), rng_g = Xoshiro(0), kw...)
            for row in score(U, data.u[(k + 1):(k + H)])
                push!(res, (d = d, season = s, k = k, arm = a, row...))
            end
        end
        p52 = par[(par.d .== d) .& (par.season .== s) .& (par.block .== 52), :]
        println("d = $d, $s: fit $(round(t_fit; digits = 1)) s, rollouts $(round(t_roll; digits = 1)) s; ϵ $(round(p52.ϵ[1]; digits = 3)) → ",
            "A_hom $(round(p52.ϵ_new[1]; digits = 3)), A_het rms $(round(p52.ϵ_het_rms[1]; digits = 3)); mean r²/Σ $(round(p52.ratio_r2[1]; digits = 2)); ",
            "ρ₁..₄ $(round.([p52.ρ1[1], p52.ρ2[1], p52.ρ3[1], p52.ρ4[1]]; digits = 3)), ϕ $(round(p52.ϕ[1]; digits = 3))")
        flush(stdout)
    end
    CSV.write(joinpath(RESULTS, "calib.csv"), res)
    CSV.write(joinpath(RESULTS, "calib_params.csv"), par)
    return res, par
end

function boot(g; B = 2000, rng = Xoshiro(1))
    groups = [g[g.season .== s, :] for s in unique(g.season)]
    r = Float64[]
    for _ in 1:B
        x = reduce(vcat, groups[rand(rng, 1:length(groups), length(groups))])
        push!(r, rms(x.logerr) / rms(x.sdlog))
    end
    return quantile(r, (0.05, 0.95))
end

function summarize(res, par; io = stdout)
    df = res[res.season .!= EXCL, :]
    f3(x) = string(round(x; digits = 3))
    f2(x) = string(round(x; digits = 2))
    for d in sort(unique(df.d))
        println(io, "\nd = $d")
        println(io, "| h | arm | spread sd | realized sd | ratio [90% CI] | cov50 | cov90 | WIS ×1e4 |")
        println(io, "| --- | --- | --- | --- | --- | --- | --- | --- |")
        for h in 1:H, a in ARMS
            g = df[(df.d .== d) .& (df.h .== h) .& (df.arm .== a), :]
            ci = h in (1, 4) ? boot(g) : (NaN, NaN)
            println(io, "| $h | $a | $(f3(rms(g.sdlog))) | $(f3(rms(g.logerr))) | $(f2(rms(g.logerr) / rms(g.sdlog)))",
                h in (1, 4) ? " [$(f2(ci[1])), $(f2(ci[2]))]" : "", " | $(f2(mean(g.cov50))) | $(f2(mean(g.cov90))) | $(f2(1.0e4 * mean(g.wis))) |")
        end
    end
    println(io, "\nParameters by block size (mean over seasons except $EXCL; ϵ in Δlog y):")
    p = par[par.season .!= EXCL, :]
    for d in sort(unique(p.d)), L in sort(unique(p.block[p.d .== d]))
        q = p[(p.d .== d) .& (p.block .== L), :]
        println(io, "d = $d, block $L: ϵ $(f3(mean(q.ϵ))) → ϵ_new $(f3(mean(q.ϵ_new))) (range $(f3(minimum(q.ϵ_new)))–$(f3(maximum(q.ϵ_new)))); ",
            "mean r²/Σ $(f2(mean(q.ratio_r2))); ρ₁..₄ $(f3(mean(q.ρ1))), $(f3(mean(q.ρ2))), $(f3(mean(q.ρ3))), $(f3(mean(q.ρ4))); ",
            "A_het rms ϵ $(L == 52 ? f3(mean(q.ϵ_het_rms)) : "–"); ϕ mean $(f2(mean(q.ϕ))), range $(f2(minimum(q.ϕ)))–$(f2(maximum(q.ϕ))), capped $(sum(q.capped))/$(nrow(q))")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    N = isempty(ARGS) ? 300 : parse(Int, ARGS[1])
    ds = length(ARGS) > 1 ? Tuple(parse.(Int, ARGS[2:end])) : (2, 6, 12)
    seasons = get(ENV, "SEASONS", "") == "" ? VALID : String.(split(ENV["SEASONS"], ","))
    res, par = run_calib(; N, ds, seasons)
    summarize(res, par)
    isempty(get(ENV, "SEASONS", "")) && open(io -> summarize(res, par; io), joinpath(RESULTS, "calib_summary.txt"), "w")
end
