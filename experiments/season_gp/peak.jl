# The one-step mean at epidemic peaks (flu TSCV setup; homoscedastic noise, independent
# kicks in every arm, so only the mean differs). Weeks are aligned by target week − the
# season's observed peak week, binned; training rows are restricted to each training
# season's epidemic window (start − 1 … end − 1), as the forecast origins.
#
#   S1  per TSCV training set, M0: mean residual (observed Δu − GP mean, log units) by bin,
#       in-sample and 52-week leave-block-out (closed form, fixed hyperparameters), with the
#       held-out one-step bias (tscv.csv); f posterior sd and nearest other-season distance
#       (k_f metric, inputs without t) by bin
#   S2  K1 = k_f + σ_lin² Linear; K2 = RationalQuadratic with ARD (evidence fits)
#   S3  M0, K1, K2 rollouts, h = 1..min(12, data left): bias by bin, spread ratio, cov90, WIS
#
# Run: julia --project=experiments/season_gp experiments/season_gp/peak.jl s1|s3 [N] [d ...]

include(joinpath(@__DIR__, "f12.jl"))       # setup, make_blocks, block_residuals, epi_window, DS, VALID

const PBINS = [(-100, -3), (-2, -1), (0, 0), (1, 2), (3, 100)]
binof(k) = findfirst(b -> b[1] ≤ k ≤ b[2], PBINS)
binname(b) = b == (0, 0) ? "0" : b[1] == -100 ? "≤$(b[2])" : b[2] == 100 ? "≥$(b[1])" : "$(b[1])..$(b[2])"

peaks(data) = Dict(s => findall(==(s), data.season)[argmax(data.y[data.season .== s])] for s in unique(data.season))

function run_s1(; ds = DS)
    data = flu_data()
    splice = findfirst(==("2022-2023"), data.season)
    pk = peaks(data)
    out = DataFrame()
    for d in ds, s in VALID
        s == EXCL && continue
        inp, rows, f, sp = setup(data, d, s, splice)
        x = ColVecs(f.X)
        μin = mean(f.post, x)
        sdf = sqrt.(max.(var(f.post, x), 0.0))
        r, _ = block_residuals(f, make_blocks(rows, sp, 52))
        Z = f.X[1:(f.P), :] ./ f.θ.l
        seas = data.season[rows]
        for (i, row) in enumerate(rows)
            S = seas[i]
            ws = epi_window(data, S)
            (ws === nothing || !(data.w[row] in ws)) && continue
            other = findall(!=(S), seas)
            nn = isempty(other) ? NaN : minimum(norm(view(Z, :, i) .- view(Z, :, j)) for j in other)
            push!(out, (d = d, fitseason = s, season = S, bin = binof(row + 1 - pk[S]),
                res_in = (f.ỹ[i] - μin[i]) * f.sΔ, res_blk = r[i] * f.sΔ, sd_f = sdf[i] * f.sΔ, nn = nn))
        end
        println("d = $d, $s done"); flush(stdout)
    end
    CSV.write(joinpath(RESULTS, "peak_s1.csv"), out)
    return out
end

function report_s1(; io = stdout)
    s1 = CSV.read(joinpath(RESULTS, "peak_s1.csv"), DataFrame)
    f2t = CSV.read(joinpath(RESULTS, "f2.csv"), DataFrame)
    r3(x) = string(round(x; digits = 3))
    println(io, "## S1 mean residual (log units) by target week − peak week; training pooled over the TSCV fits")
    println(io, "| d | quantity | ", join(binname.(PBINS), " | "), " |")
    println(io, "| --- | --- | ", join(fill("---", length(PBINS)), " | "), " |")
    for d in DS
        g = s1[s1.d .== d, :]
        for (lab, col) in (("in-sample", :res_in), ("block-LOO", :res_blk))
            println(io, "| $d | $lab | ", join([r3(mean(g[g.bin .== b, col])) for b in eachindex(PBINS)], " | "), " |")
        end
        h = f2t[(f2t.d .== d) .& (f2t.h .== 1), :]
        println(io, "| $d | held-out (h = 1) | ", join([r3(x) for x in h.mean_err], " | "), " |")
        println(io, "| $d | sd_f | ", join([r3(mean(g[g.bin .== b, :sd_f])) for b in eachindex(PBINS)], " | "), " |")
        println(io, "| $d | NN other-season dist. (median) | ", join([r3(median(filter(!isnan, g[g.bin .== b, :nn]))) for b in eachindex(PBINS)], " | "), " |")
    end
end

const PARMS = (:M0, :K1, :K2)

function run_s3(; N = 300, ds = DS, seasons = VALID)
    data = flu_data()
    pk = peaks(data)
    res, fits = DataFrame(), DataFrame()
    for d in ds, s in seasons
        n_tr = findfirst(==(s), data.season) - 1
        inp = make_inputs(data, n_tr, d)
        X, Δ = training_set(inp, data, d:(n_tr - 1))
        F = Dict{Symbol, GPFit}()
        for a in PARMS
            t = @elapsed F[a] = fit_arm(a, X, Δ; θ0 = a == :M0 ? nothing : F[:M0].θ)
            θ = F[a].θ
            push!(fits, (d = d, season = s, arm = String(a), σ = θ.σ * F[a].sΔ, ϵ = θ.ϵ * F[a].sΔ,
                l = join(round.(θ.l; sigdigits = 3), ";"), σ_lin = a == :K1 ? θ.σ_lin * F[a].sΔ : NaN,
                α = a == :K2 ? θ.α : NaN, nlml = F[a].nlp, t_fit = t))
        end
        t_roll = @elapsed for k in flu_origins(data, s; H = 4), a in PARMS
            Hk = min(HMAX, length(data.u) - k)
            U = rollout(F[a], inp, data, k, Hk, N; rng_ξ = Xoshiro(hash((d, k))), rng_g = Xoshiro(0))
            for row in score(U, data.u[(k + 1):(k + Hk)])
                push!(res, (d = d, season = s, k = k, arm = String(a), kp = k + row.h - pk[s], row...))
            end
        end
        q = fits[(fits.d .== d) .& (fits.season .== s), :]
        println("d = $d, $s: fits ", join(round.(q.t_fit; digits = 1), "/"), " s, rollouts $(round(t_roll; digits = 1)) s; ",
            "−log ML M0/K1/K2 ", join(round.(q.nlml; digits = 1), "/"), "; σ_lin $(round(q.σ_lin[2]; digits = 3)), α $(round(q.α[3]; digits = 2))")
        flush(stdout)
    end
    CSV.write(joinpath(RESULTS, "peak_s3.csv"), res)
    CSV.write(joinpath(RESULTS, "peak_s3_fits.csv"), fits)
    return res, fits
end

function report_s3(; io = stdout)
    res = CSV.read(joinpath(RESULTS, "peak_s3.csv"), DataFrame)
    fits = CSV.read(joinpath(RESULTS, "peak_s3_fits.csv"), DataFrame)
    df = res[res.season .!= EXCL, :]
    df.bin = binof.(df.kp)
    r2(x) = string(round(x; digits = 2))
    r3(x) = string(round(x; digits = 3))
    println(io, "\n## S2 fitted hyperparameters (mean over seasons except $EXCL; −log ML on the standardized target)")
    for d in DS, a in String.(PARMS)
        q = fits[(fits.d .== d) .& (fits.arm .== a) .& (fits.season .!= EXCL), :]
        println(io, "d = $d $a: σ $(r3(mean(q.σ))), ϵ $(r3(mean(q.ϵ))), −log ML $(r2(mean(q.nlml)))",
            a == "K1" ? ", σ_lin $(r3(mean(q.σ_lin))) (range $(r3(minimum(q.σ_lin)))–$(r3(maximum(q.σ_lin))))" : "",
            a == "K2" ? ", α $(r2(mean(q.α))) (range $(r2(minimum(q.α)))–$(r2(maximum(q.α))))" : "",
            "; l (12-season fit) $(q.l[end])")
    end
    println(io, "\n## S3 mean error (truth − median, log) by peak bin, and RMSE")
    println(io, "| d | arm | h | ", join(binname.(PBINS), " | "), " | RMSE |")
    println(io, "| --- | --- | --- | ", join(fill("---", length(PBINS)), " | "), " | --- |")
    for d in DS, h in (1, 4, 8, 12), a in String.(PARMS)
        g = df[(df.d .== d) .& (df.arm .== a) .& (df.h .== h), :]
        nrow(g) == 0 && continue
        println(io, "| $d | $a | $h | ", join([any(g.bin .== b) ? r3(-mean(g.logerr[g.bin .== b])) : "–" for b in eachindex(PBINS)], " | "),
            " | $(r3(rms(g.logerr))) |")
    end
    println(io, "\n## S3 spread ratio [90% CI] / cov90, and WIS ×1e4 by h")
    for d in DS
        println(io, "\nd = $d")
        println(io, "| arm | h = 1 | h = 4 | h = 8 | h = 12 | WIS h = 1..12 |")
        println(io, "| --- | --- | --- | --- | --- | --- |")
        for a in String.(PARMS)
            cells = String[]
            for h in (1, 4, 8, 12)
                g = df[(df.d .== d) .& (df.arm .== a) .& (df.h .== h), :]
                ci = boot_ratio_ci(g)
                push!(cells, "$(r2(rms(g.logerr) / rms(g.sdlog))) [$(r2(ci[1])), $(r2(ci[2]))] / $(r2(mean(g.cov90)))")
            end
            w = [1.0e4 * mean(df.wis[(df.d .== d) .& (df.arm .== a) .& (df.h .== h)]) for h in 1:HMAX]
            println(io, "| $a | ", join(cells, " | "), " | ", join(round.(w; digits = 1), ", "), " |")
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    stage = ARGS[1]
    N = length(ARGS) > 1 ? parse(Int, ARGS[2]) : 300
    ds = length(ARGS) > 2 ? Tuple(parse.(Int, ARGS[3:end])) : DS
    seasons = get(ENV, "SEASONS", "") == "" ? VALID : String.(split(ENV["SEASONS"], ","))
    if stage == "s1"
        run_s1(; ds)
        report_s1()
        open(io -> report_s1(; io), joinpath(RESULTS, "peak_s1_summary.txt"), "w")
    elseif stage == "s3"
        run_s3(; N, ds, seasons)
        isempty(get(ENV, "SEASONS", "")) && open(io -> report_s3(; io), joinpath(RESULTS, "peak_s3_summary.txt"), "w")
        report_s3()
    end
end
