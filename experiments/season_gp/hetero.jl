# Heteroscedastic noise (arm H) against M0 (flu TSCV setup; independent kicks).
#   H  the package's fit(AbstractImprovedMLHGP, X, ỹ; kernel) with defaults (v = 1,
#      loo_correct = true) on the standardized target. The kernel is Matern52 ∘
#      SelectTransform(1:P), so the time row is ignored by both the signal and the noise GP
#      (the ARD lengthscale on that row is inert). Rollout: mean and f variance from H's
#      final signal posterior; per-step noise variance from the package's `_noise_var`
#      (noise GP + moment_to_noise_var) at the trajectory's current input.
#   M0 numbers are reused from peak.jl (same seeds and setup).
#
# Outputs: results/hetero_{fit,s1,s3}.csv, results/hetero_summary.txt
#
# Run: julia --project=experiments/season_gp experiments/season_gp/hetero.jl [N] [d ...]

include(joinpath(@__DIR__, "peak.jl"))

function fit_H(X, Δ)
    P = size(X, 1) - 1
    mΔ, sΔ = mean(Δ), std(Δ)
    ỹ = (Δ .- mΔ) ./ sΔ
    k = Matern52Kernel() ∘ SelectTransform(1:P)
    gp = DelayDynamics.fit(AbstractImprovedMLHGP, ColVecs(X), ỹ; kernel = k)
    post = HGP._signal_post(gp)
    θs = gp.signal.θ
    ϵfun = Xs -> sqrt.(HGP._noise_var(gp, ColVecs(Xs)))
    θ = (σ = θs.σ, l = θs.l[1:P], ϵ = sqrt(mean(θs.ϵ .^ 2)))
    f = GPFit(:M0, θ, post, post, X, ỹ, mΔ, sΔ, P, NaN, 0)
    return f, ϵfun, gp
end

function run_hetero(; N = 300, ds = DS, seasons = VALID)
    data = flu_data()
    splice = findfirst(==("2022-2023"), data.season)
    pk = peaks(data)
    fitrows, s1, res = DataFrame(), DataFrame(), DataFrame()
    for d in ds, s in seasons
        n_tr = findfirst(==(s), data.season) - 1
        inp = make_inputs(data, n_tr, d)
        rows = collect(d:(n_tr - 1))
        X, Δ = training_set(inp, data, rows)
        t_fit = @elapsed f, ϵfun, gp = fit_H(X, Δ)
        sp = splice ≤ n_tr ? splice : nothing
        x = ColVecs(X)
        μin = mean(f.post, x)
        ϵtr = ϵfun(X)
        r, _ = block_residuals(f, make_blocks(rows, sp, 52))
        for (i, row) in enumerate(rows)
            S = data.season[row]
            ws = epi_window(data, S)
            inwin = ws !== nothing && data.w[row] in ws
            push!(s1, (d = d, fitseason = s, season = S, inwin = inwin, bin = inwin ? binof(row + 1 - pk[S]) : 0,
                res_in = (f.ỹ[i] - μin[i]) * f.sΔ, res_blk = r[i] * f.sΔ, ϵ = ϵtr[i] * f.sΔ))
        end
        push!(fitrows, (d = d, season = s, σ = f.θ.σ * f.sΔ, l = join(round.(f.θ.l; sigdigits = 3), ";"),
            ϵ_rms = f.θ.ϵ * f.sΔ, ϵ_min = minimum(ϵtr) * f.sΔ, ϵ_max = maximum(ϵtr) * f.sΔ, t_fit = t_fit))
        t_roll = @elapsed for k in flu_origins(data, s; H = 4)
            Hk = min(HMAX, length(data.u) - k)
            U = rollout(f, inp, data, k, Hk, N; rng_ξ = Xoshiro(hash((d, k))), rng_g = Xoshiro(0), ϵfun)
            for row in score(U, data.u[(k + 1):(k + Hk)])
                push!(res, (d = d, season = s, k = k, arm = "H", kp = k + row.h - pk[s], row...))
            end
        end
        println("d = $d, $s: fit $(round(t_fit; digits = 1)) s, rollouts $(round(t_roll; digits = 1)) s; σ $(round(fitrows.σ[end]; digits = 3)), ",
            "ϵ(x) $(round(fitrows.ϵ_min[end]; digits = 3))–$(round(fitrows.ϵ_max[end]; digits = 3)), l $(fitrows.l[end])")
        flush(stdout)
    end
    CSV.write(joinpath(RESULTS, "hetero_fit.csv"), fitrows)
    CSV.write(joinpath(RESULTS, "hetero_s1.csv"), s1)
    CSV.write(joinpath(RESULTS, "hetero_s3.csv"), res)
end

function report_hetero(; io = stdout)
    fits = CSV.read(joinpath(RESULTS, "hetero_fit.csv"), DataFrame)
    s1 = CSV.read(joinpath(RESULTS, "hetero_s1.csv"), DataFrame)
    m0s1 = CSV.read(joinpath(RESULTS, "peak_s1.csv"), DataFrame)
    m0fit = CSV.read(joinpath(RESULTS, "peak_s3_fits.csv"), DataFrame)
    f2t = CSV.read(joinpath(RESULTS, "f2.csv"), DataFrame)
    h3 = CSV.read(joinpath(RESULTS, "hetero_s3.csv"), DataFrame)
    p3 = CSV.read(joinpath(RESULTS, "peak_s3.csv"), DataFrame)
    df = vcat(p3[p3.arm .== "M0", :], h3)
    df = df[df.season .!= EXCL, :]
    df.bin = binof.(df.kp)
    fits = fits[fits.season .!= EXCL, :]
    s1 = s1[s1.fitseason .!= EXCL, :]
    r2(x) = string(round(x; digits = 2))
    r3(x) = string(round(x; digits = 3))
    println(io, "## 1. Fit: H signal σ, lengthscales (12-season fit), noise sd ϵ(x) by peak bin and off-season; M0 ϵ")
    println(io, "| d | H σ | H l (u, z…, w) | ", join(binname.(PBINS), " | "), " | off-season | M0 ϵ |")
    println(io, "| --- | --- | --- | ", join(fill("---", length(PBINS)), " | "), " | --- | --- |")
    for d in DS
        q = fits[fits.d .== d, :]
        g = s1[s1.d .== d, :]
        m0 = m0fit[(m0fit.d .== d) .& (m0fit.arm .== "M0") .& (m0fit.season .!= EXCL), :]
        println(io, "| $d | $(r3(mean(q.σ))) | $(q.l[end]) | ", join([r3(mean(g.ϵ[g.inwin .& (g.bin .== b)])) for b in eachindex(PBINS)], " | "),
            " | $(r3(mean(g.ϵ[.!g.inwin]))) | $(r3(mean(m0.ϵ))) |")
    end
    println(io, "\n## 2. Mean residual (log) by target week − peak week (training: epidemic windows, pooled over fits)")
    println(io, "| d | quantity | ", join(binname.(PBINS), " | "), " |")
    println(io, "| --- | --- | ", join(fill("---", length(PBINS)), " | "), " |")
    for d in DS
        g = s1[(s1.d .== d) .& s1.inwin, :]
        m = m0s1[m0s1.d .== d, :]
        hh = df[(df.d .== d) .& (df.arm .== "H") .& (df.h .== 1), :]
        mh = f2t[(f2t.d .== d) .& (f2t.h .== 1), :]
        for (lab, a, col) in (("in-sample", m, :res_in), ("block-LOO", m, :res_blk))
            println(io, "| $d | M0 / H $lab | ", join(["$(r3(mean(a[a.bin .== b, col]))) / $(r3(mean(g[g.bin .== b, col])))" for b in eachindex(PBINS)], " | "), " |")
        end
        println(io, "| $d | M0 / H held-out h = 1 | ", join(["$(r3(mh.mean_err[b])) / $(r3(-mean(hh.logerr[hh.bin .== b])))" for b in eachindex(PBINS)], " | "), " |")
    end
    println(io, "\n## 3. Held-out: peak-bin bias, RMSE, spread ratio [90% CI] / cov90, WIS ×1e4")
    println(io, "| d | arm | bias peak h=1 / h=4 | RMSE h=1/4/8/12 | ratio h=1 | ratio h=4 | ratio h=8/12 | cov90 h=1/4/8/12 | WIS h=1..12 |")
    println(io, "| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for d in DS, a in ("M0", "H")
        g = df[(df.d .== d) .& (df.arm .== a), :]
        gh(h) = g[g.h .== h, :]
        b(h) = r3(-mean(gh(h).logerr[gh(h).bin .== 3]))
        rat(h) = rms(gh(h).logerr) / rms(gh(h).sdlog)
        ci(h) = boot_ratio_ci(gh(h))
        println(io, "| $d | $a | $(b(1)) / $(b(4)) | ", join([r3(rms(gh(h).logerr)) for h in (1, 4, 8, 12)], "/"),
            " | $(r2(rat(1))) [$(r2(ci(1)[1])), $(r2(ci(1)[2]))] | $(r2(rat(4))) [$(r2(ci(4)[1])), $(r2(ci(4)[2]))] | $(r2(rat(8)))/$(r2(rat(12))) | ",
            join([r2(mean(gh(h).cov90)) for h in (1, 4, 8, 12)], "/"), " | ", join([round(1.0e4 * mean(gh(h).wis); digits = 1) for h in 1:HMAX], ", "), " |")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    N = isempty(ARGS) ? 300 : parse(Int, ARGS[1])
    ds = length(ARGS) > 1 ? Tuple(parse.(Int, ARGS[2:end])) : DS
    seasons = get(ENV, "SEASONS", "") == "" ? VALID : String.(split(ENV["SEASONS"], ","))
    run_hetero(; N, ds, seasons)
    if isempty(get(ENV, "SEASONS", ""))
        open(io -> report_hetero(; io), joinpath(RESULTS, "hetero_summary.txt"), "w")
        report_hetero()
    end
end
