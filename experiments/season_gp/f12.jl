# F1: kick memory in epidemic weeks only, training vs held-out, centred per season.
#   training  52-week leave-block-out residuals of the M0 fit (recomputed: deterministic,
#             same fits as tscv.jl), standardized by the model-implied sd, restricted to
#             rows in each training season's epidemic window (start − 1 … end − 1)
#   held-out  M0 one-step errors at the forecast origins (tscv.csv), e = (truth − median)/sd
#   ρ_k over pairs of consecutive weeks both in the window; centred (per-season mean removed)
#   and uncentred. (c, ϕ) by least squares on ρ₁..₄; season-bootstrap SEs.
# F2: one-step and h = 4 errors (truth − median, log scale) aligned to the season's observed
#   peak week (by target week), binned; season-bootstrap CIs; sign flips before/after peak.
#
# Run: julia --project=experiments/season_gp experiments/season_gp/f12.jl

include(joinpath(@__DIR__, "srs.jl"))       # fit_cϕ, make_blocks, block_residuals, setup

# Windows: vector of (season, Dict(index => value)) with consecutive indices
function window_acf(groups; centred = true)
    num, cnt = zeros(4), zeros(Int, 4)
    ss, n = 0.0, 0
    for e in groups
        m = centred ? mean(values(e)) : 0.0
        for (k, v) in e
            ss += (v - m)^2
            n += 1
            for l in 1:4
                haskey(e, k + l) && (num[l] += (v - m) * (e[k + l] - m); cnt[l] += 1)
            end
        end
    end
    return num ./ max.(cnt, 1) ./ (ss / n)
end

function est(groups; centred, B = 1000, rng = Xoshiro(3))
    ρ = window_acf(groups; centred)
    c, ϕ = fit_cϕ(ρ)
    bs = zeros(B, 3)
    for b in 1:B
        g = groups[rand(rng, 1:length(groups), length(groups))]
        ρb = window_acf(g; centred)
        bs[b, :] .= (fit_cϕ(ρb)..., ρb[1])
    end
    se = vec(std(bs; dims = 1))
    return (; ρ, c, ϕ, se_c = se[1], se_ϕ = se[2], se_ρ1 = se[3])
end

epi_window(data, S) = begin
    row = data.epi[data.epi.season .== S, :]
    nrow(row) == 0 ? nothing : (row.season_week_start[1] - 1):(row.season_week_end[1] - 1)
end

function f1(; ds = DS)
    data = flu_data()
    splice = findfirst(==("2022-2023"), data.season)
    tscv = CSV.read(joinpath(RESULTS, "tscv.csv"), DataFrame)
    out = DataFrame()
    for d in ds
        # training: pool the epidemic windows of every training season, from each TSCV fit
        trgroups = Dict{Int, Float64}[]
        for s in VALID
            s == EXCL && continue
            inp, rows, f, sp = setup(data, d, s, splice)
            blocks = make_blocks(rows, sp, 52)
            r, s2 = block_residuals(f, blocks)
            z = r ./ sqrt.(s2)
            for S in unique(data.season[rows])
                ws = epi_window(data, S)
                ws === nothing && continue
                e = Dict(rows[i] => z[i] for i in eachindex(rows) if data.season[rows[i]] == S && data.w[rows[i]] in ws)
                isempty(e) || push!(trgroups, e)
            end
        end
        g = tscv[(tscv.arm .== "M0") .& (tscv.h .== 1) .& (tscv.d .== d) .& (tscv.season .!= EXCL), :]
        hogroups = [Dict(zip(x.k, -x.logerr ./ x.sdlog)) for x in groupby(g, :season)]
        smeans = [mean(values(e)) for e in hogroups]
        for (src, groups) in (("training", trgroups), ("held-out", hogroups)), centred in (true, false)
            q = est(groups; centred)
            push!(out, (d = d, source = src, centred = centred, n_windows = length(groups),
                ρ1 = q.ρ[1], ρ2 = q.ρ[2], ρ3 = q.ρ[3], ρ4 = q.ρ[4], se_ρ1 = q.se_ρ1, c = q.c, se_c = q.se_c,
                ϕ = q.ϕ, se_ϕ = q.se_ϕ,
                season_mean_sd = src == "held-out" ? std(smeans) : std([mean(values(e)) for e in groups]),
                season_mean_share = src == "held-out" ? var(smeans) / var(-g.logerr ./ g.sdlog) : NaN))
        end
    end
    CSV.write(joinpath(RESULTS, "f1.csv"), out)
    return out
end

const KBINS = [(-100, -3), (-2, -1), (0, 0), (1, 2), (3, 100)]

function f2(; ds = DS, B = 2000, rng = Xoshiro(4))
    data = flu_data()
    tscv = CSV.read(joinpath(RESULTS, "tscv.csv"), DataFrame)
    peak = Dict(s => findall(==(s), data.season)[argmax(data.y[data.season .== s])] for s in unique(data.season))
    out = DataFrame()
    flips = DataFrame()
    for d in ds, h in (1, 4)
        g = tscv[(tscv.arm .== "M0") .& (tscv.h .== h) .& (tscv.d .== d) .& (tscv.season .!= EXCL), :]
        g.kp = g.k .+ h .- [peak[s] for s in g.season]
        g.err = -g.logerr
        seasons = unique(g.season)
        for (lo, hi) in KBINS
            sel(x) = x[(x.kp .≥ lo) .& (x.kp .≤ hi), :]
            m = mean(sel(g).err)
            bs = [begin
                      x = reduce(vcat, [g[g.season .== s, :] for s in seasons[rand(rng, 1:length(seasons), length(seasons))]])
                      y = sel(x)
                      nrow(y) == 0 ? NaN : mean(y.err)
                  end for _ in 1:B]
            bs = filter(!isnan, bs)
            push!(out, (d = d, h = h, bin = "$(lo)..$(hi)", n = nrow(sel(g)), mean_err = m,
                lo = quantile(bs, 0.05), hi = quantile(bs, 0.95)))
        end
        nflip, nboth, nposneg = 0, 0, 0
        for s in seasons
            x = g[g.season .== s, :]
            b, a = x.err[x.kp .< 0], x.err[x.kp .> 0]
            (isempty(b) || isempty(a)) && continue
            nboth += 1
            if sign(mean(b)) != sign(mean(a))
                nflip += 1
                mean(b) > 0 && (nposneg += 1)
            end
        end
        push!(flips, (d = d, h = h, seasons = nboth, flips = nflip, pos_before_neg_after = nposneg))
    end
    CSV.write(joinpath(RESULTS, "f2.csv"), out)
    CSV.write(joinpath(RESULTS, "f2_flips.csv"), flips)
    return out, flips
end

function report(o1, o2, fl; io = stdout)
    f2_(x) = string(round(x; digits = 2))
    println(io, "## F1 (epidemic windows; season-bootstrap SE)")
    println(io, "| d | source | centred | ρ₁ ± SE | ρ₂ | ρ₃ | ρ₄ | c ± SE | ϕ ± SE | sd of season means |")
    println(io, "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in eachrow(o1)
        println(io, "| $(r.d) | $(r.source) ($(r.n_windows)) | $(r.centred) | $(f2_(r.ρ1)) ± $(f2_(r.se_ρ1)) | $(f2_(r.ρ2)) | $(f2_(r.ρ3)) | $(f2_(r.ρ4)) | ",
            "$(f2_(r.c)) ± $(f2_(r.se_c)) | $(f2_(r.ϕ)) ± $(f2_(r.se_ϕ)) | $(f2_(r.season_mean_sd))",
            r.source == "held-out" ? " (share of var $(f2_(r.season_mean_share)))" : "", " |")
    end
    println(io, "\n## F2 mean error (truth − median, log) by target week − peak week [90% CI]")
    println(io, "| d | h | ", join([b == (0, 0) ? "0" : "$(max(b[1], -99))..$(min(b[2], 99))" for b in KBINS], " | "), " | flips (pos→neg) / seasons |")
    println(io, "| --- | --- | ", join(fill("---", length(KBINS)), " | "), " | --- |")
    for d in DS, h in (1, 4)
        x = o2[(o2.d .== d) .& (o2.h .== h), :]
        fr = fl[(fl.d .== d) .& (fl.h .== h), :]
        println(io, "| $d | $h | ", join(["$(f2_(r.mean_err)) [$(f2_(r.lo)), $(f2_(r.hi))] ($(r.n))" for r in eachrow(x)], " | "),
            " | $(fr.flips[1]) ($(fr.pos_before_neg_after[1])) / $(fr.seasons[1]) |")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    o2, fl = f2()
    o1 = f1()
    report(o1, o2, fl)
    open(io -> report(o1, o2, fl; io), joinpath(RESULTS, "f12_summary.txt"), "w")
end
