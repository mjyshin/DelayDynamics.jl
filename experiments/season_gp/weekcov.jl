# How the season-week covariate enters (M0 setup otherwise: homoscedastic, independent
# kicks, delta mode, PCA 90% on the u-window only).
#   W_raw   raw week w as an undelayed row (current)
#   W_none  no week covariate: inputs [u; z]
#   W_cos   cos, sin of 2πw/52 as two undelayed rows
# Per arm, d and TSCV season: M0 fit; residuals by peak bin (in-sample, 52-week block-LOO;
# training epidemic windows); centred ρ₁..₄ of training block-LOO residuals in epidemic
# windows and of held-out one-step errors (F1 method); rollouts h = 1..min(12, data left).
#
# Run: julia --project=experiments/season_gp experiments/season_gp/weekcov.jl [N] [d ...]

include(joinpath(@__DIR__, "peak.jl"))

const WARMS = (:raw, :none, :cos)
wname(w) = "W_$(w)"

function run_weekcov(; N = 300, ds = DS, seasons = VALID, arms = WARMS)
    data = flu_data()
    splice = findfirst(==("2022-2023"), data.season)
    pk = peaks(data)
    fits, resid, res = DataFrame(), DataFrame(), DataFrame()
    for week in arms, d in ds, s in seasons
        n_tr = findfirst(==(s), data.season) - 1
        inp = make_inputs(data, n_tr, d; week)
        rows = collect(d:(n_tr - 1))
        X, Δ = training_set(inp, data, rows)
        t_fit = @elapsed f = fit_arm(:M0, X, Δ)
        sp = splice ≤ n_tr ? splice : nothing
        push!(fits, (arm = wname(week), d = d, season = s, l = join(round.(f.θ.l; sigdigits = 3), ";"),
            σ = f.θ.σ * f.sΔ, ϵ = f.θ.ϵ * f.sΔ, t_fit = t_fit))
        μin = mean(f.post, ColVecs(X))
        blocks = make_blocks(rows, sp, 52)
        r, s2 = block_residuals(f, blocks)
        for (i, row) in enumerate(rows)
            S = data.season[row]
            ws = epi_window(data, S)
            (ws === nothing || !(data.w[row] in ws)) && continue
            push!(resid, (arm = wname(week), d = d, fitseason = s, season = S, row = row, bin = binof(row + 1 - pk[S]),
                res_in = (f.ỹ[i] - μin[i]) * f.sΔ, res_blk = r[i] * f.sΔ, z_blk = r[i] / sqrt(s2[i])))
        end
        t_roll = @elapsed for k in flu_origins(data, s; H = 4)
            Hk = min(HMAX, length(data.u) - k)
            U = rollout(f, inp, data, k, Hk, N; rng_ξ = Xoshiro(hash((d, k))), rng_g = Xoshiro(0))
            for sc in score(U, data.u[(k + 1):(k + Hk)])
                push!(res, (arm = wname(week), d = d, season = s, k = k, kp = k + sc.h - pk[s], sc...))
            end
        end
        println("$(wname(week)) d = $d, $s: fit $(round(t_fit; digits = 1)) s, rollouts $(round(t_roll; digits = 1)) s; ",
            "l $(fits.l[end]), ϵ $(round(fits.ϵ[end]; digits = 3))")
        flush(stdout)
    end
    CSV.write(joinpath(RESULTS, "weekcov_fits.csv"), fits)
    CSV.write(joinpath(RESULTS, "weekcov_resid.csv"), resid)
    CSV.write(joinpath(RESULTS, "weekcov_s3.csv"), res)
end

function report_weekcov(; io = stdout)
    fits = CSV.read(joinpath(RESULTS, "weekcov_fits.csv"), DataFrame)
    resid = CSV.read(joinpath(RESULTS, "weekcov_resid.csv"), DataFrame)
    res = CSV.read(joinpath(RESULTS, "weekcov_s3.csv"), DataFrame)
    fits = fits[fits.season .!= EXCL, :]
    resid = resid[resid.fitseason .!= EXCL, :]
    df = res[res.season .!= EXCL, :]
    df.bin = binof.(df.kp)
    arms = wname.(WARMS)
    r2(x) = string(round(x; digits = 2))
    r3(x) = string(round(x; digits = 3))
    println(io, "## 1. Lengthscales (12-season fit; rows u, z…, covariates) and ϵ (mean over seasons)")
    for a in arms, d in DS
        q = fits[(fits.arm .== a) .& (fits.d .== d), :]
        println(io, "$a d = $d: l $(q.l[end]); ϵ $(r3(mean(q.ϵ))), σ $(r3(mean(q.σ)))")
    end
    println(io, "\n## 2. Mean residual (log) by target week − peak week: in-sample / block-LOO / held-out h = 1")
    println(io, "| arm | d | ", join(binname.(PBINS), " | "), " |")
    println(io, "| --- | --- | ", join(fill("---", length(PBINS)), " | "), " |")
    for a in arms, d in DS
        g = resid[(resid.arm .== a) .& (resid.d .== d), :]
        h = df[(df.arm .== a) .& (df.d .== d) .& (df.h .== 1), :]
        println(io, "| $a | $d | ", join(["$(r3(mean(g.res_in[g.bin .== b]))) / $(r3(mean(g.res_blk[g.bin .== b]))) / $(r3(-mean(h.logerr[h.bin .== b])))"
                                          for b in eachindex(PBINS)], " | "), " |")
    end
    println(io, "\n## 3. Centred ρ₁..₄ (± SE of ρ₁): training block-LOO in epidemic windows | held-out one-step errors")
    for a in arms, d in DS
        g = resid[(resid.arm .== a) .& (resid.d .== d), :]
        trg = [Dict(zip(x.row, x.z_blk)) for x in groupby(g, [:fitseason, :season])]
        h = df[(df.arm .== a) .& (df.d .== d) .& (df.h .== 1), :]
        hog = [Dict(zip(x.k, -x.logerr ./ x.sdlog)) for x in groupby(h, :season)]
        t, o = est(trg; centred = true), est(hog; centred = true)
        println(io, "$a d = $d: training $(join(r2.(t.ρ), ", ")) (± $(r2(t.se_ρ1))) | held-out $(join(r2.(o.ρ), ", ")) (± $(r2(o.se_ρ1)))")
    end
    println(io, "\n## 4. Held-out RMSE / spread ratio [90% CI] / cov90 by h, and WIS ×1e4 by h")
    println(io, "| arm | d | RMSE h=1/4/8/12 | ratio h=1 | ratio h=4 | ratio h=8/12 | cov90 h=1/4/8/12 | WIS h=1..12 |")
    println(io, "| --- | --- | --- | --- | --- | --- | --- | --- |")
    for a in arms, d in DS
        g = df[(df.arm .== a) .& (df.d .== d), :]
        gh(h) = g[g.h .== h, :]
        rat(h) = rms(gh(h).logerr) / rms(gh(h).sdlog)
        ci(h) = boot_ratio_ci(gh(h))
        println(io, "| $a | $d | ", join([r3(rms(gh(h).logerr)) for h in (1, 4, 8, 12)], "/"),
            " | $(r2(rat(1))) [$(r2(ci(1)[1])), $(r2(ci(1)[2]))] | $(r2(rat(4))) [$(r2(ci(4)[1])), $(r2(ci(4)[2]))] | $(r2(rat(8)))/$(r2(rat(12))) | ",
            join([r2(mean(gh(h).cov90)) for h in (1, 4, 8, 12)], "/"), " | ", join([round(1.0e4 * mean(gh(h).wis); digits = 1) for h in 1:HMAX], ", "), " |")
    end
    println(io, "\n## 5. Sensitivity to d (L = mean WIS over h = 1..4 per season)")
    for a in arms
        g = df[(df.arm .== a) .& (df.h .≤ 4), :]
        L = combine(groupby(g, [:season, :d]), :wis => mean => :L)
        M = [only(L.L[(L.season .== s) .& (L.d .== d)]) for s in unique(L.season), d in DS]
        rel = (maximum(M; dims = 2) .- minimum(M; dims = 2)) ./ mean(M; dims = 2)
        Lm = vec(mean(M; dims = 1))
        r4 = [rms(df.logerr[(df.arm .== a) .& (df.d .== d) .& (df.h .== 4)]) / rms(df.sdlog[(df.arm .== a) .& (df.d .== d) .& (df.h .== 4)]) for d in DS]
        println(io, "$a: L ×1e4 by d = $(join(round.(1.0e4 .* Lm; digits = 1), " / ")); mean per-season (max−min)/mean across d $(r2(mean(rel))); ",
            "sd log L between d $(r3(mean(std(log.(M); dims = 2)))); h = 4 ratio by d $(join(r2.(r4), " / ")) (range $(r2(maximum(r4) - minimum(r4))))")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    N = isempty(ARGS) ? 300 : parse(Int, ARGS[1])
    ds = length(ARGS) > 1 ? Tuple(parse.(Int, ARGS[2:end])) : DS
    seasons = get(ENV, "SEASONS", "") == "" ? VALID : String.(split(ENV["SEASONS"], ","))
    run_weekcov(; N, ds, seasons)
    if isempty(get(ENV, "SEASONS", ""))
        open(io -> report_weekcov(; io), joinpath(RESULTS, "weekcov_summary.txt"), "w")
        report_weekcov()
    end
end
