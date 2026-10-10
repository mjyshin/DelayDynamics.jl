# Why is the h = 4 forecast too narrow at large d? M0 only (flu TSCV setup of tscv.jl).
# Per origin k and h = 1..4, the spread of the h-step change u_{k+h} − u_k from:
#   1a  analogs: in each earlier training season, the point nearest to the origin in the
#       standardized GP inputs without w; sd of their real h-step changes
#   1b  sd of the analogs' real changes minus M0's mean rollout from each analog's own origin
#   2   M0 rollout (independent kicks)
#   3   M0 rollout with AR(1) kicks, ϕ = ρ₃/ρ₂ of the training LOO standardized residuals
#   4   as 1b, with w in the analog distance
#   realized: truth − M0 median (and − AR median)
# Pooled over origins as root-mean-square; season-bootstrap 90% CIs for 1b/2 and 3/2.
#
# Run: julia --project=experiments/season_gp experiments/season_gp/analogs.jl [N] [window] [d ...]
#      window = 0 (default): no calendar restriction on analogs; w > 0: |w_j − w_k| ≤ w

include(joinpath(@__DIR__, "common.jl"))

const H = 4
const VALID = ["2012-2013", "2013-2014", "2014-2015", "2015-2016", "2016-2017", "2017-2018",
    "2018-2019", "2022-2023", "2023-2024", "2024-2025", "2025-2026"]
const EXCL = "2024-2025"

stdx(inp, i) = (inp.Xraw[:, i] .- inp.μx) ./ inp.sx

function acf(e, lag)
    x = e .- mean(e)
    return sum(x[1:(end - lag)] .* x[(1 + lag):end]) / sum(abs2, x)
end

function nearest(data, inp, k, S, n_tr; with_w, window)
    xk = stdx(inp, k)
    rows = with_w ? (1:length(xk)) : (1:(length(xk) - 1))
    best, jb = Inf, 0
    for j in inp.d:(n_tr - H)
        data.season[j] == S || continue
        window > 0 && abs(data.w[j] - data.w[k]) > window && continue
        dist = sum(abs2, stdx(inp, j)[rows] .- xk[rows])
        dist < best && ((best, jb) = (dist, j))
    end
    return jb
end

function run_analogs(; N = 300, Nmean = 100, window = 0, ds = (2, 6, 12), seasons = VALID)
    data = flu_data()
    rows_out = DataFrame()
    params = DataFrame()
    for d in ds, s in seasons
        n_tr = findfirst(==(s), data.season) - 1
        inp = make_inputs(data, n_tr, d)
        X, Δ = training_set(inp, data, d:(n_tr - 1))
        t_fit = @elapsed f = fit_arm(:M0, X, Δ)
        e = f.post.data.α ./ sqrt.(HGP._inv_diag(f.post))
        ρ = [acf(e, l) for l in 1:3]
        ϕ = ρ[2] > 0 ? clamp(ρ[3] / ρ[2], 0.0, 0.95) : 0.0
        push!(params, (d = d, season = s, ρ1 = ρ[1], ρ2 = ρ[2], ρ3 = ρ[3], ϕ_lag1 = ρ[1],
            ϕ_lag2 = ρ[2] / ρ[1], ϕ = ϕ, t_fit = t_fit))
        earlier = unique(data.season[1:n_tr])
        cache = Dict{Int, Vector{Float64}}()
        meanchange(j) = get!(cache, j) do
            U = rollout(f, inp, data, j, H, Nmean; rng_ξ = Xoshiro(hash((d, j, 3))), rng_g = Xoshiro(0))
            vec(mean(U; dims = 2)) .- data.u[j]
        end
        t_roll = @elapsed for k in flu_origins(data, s; H)
            U2 = rollout(f, inp, data, k, H, N; rng_ξ = Xoshiro(hash((d, k))), rng_g = Xoshiro(0))
            U3 = rollout(f, inp, data, k, H, N; rng_ξ = Xoshiro(hash((d, k))), rng_g = Xoshiro(0), ϕ)
            J = [nearest(data, inp, k, S, n_tr; with_w = false, window) for S in earlier]
            Jw = [nearest(data, inp, k, S, n_tr; with_w = true, window) for S in earlier]
            J, Jw = filter(>(0), J), filter(>(0), Jw)
            C = [data.u[j + h] - data.u[j] for h in 1:H, j in J]
            M = reduce(hcat, meanchange(j) for j in J)
            Cw = [data.u[j + h] - data.u[j] for h in 1:H, j in Jw]
            Mw = reduce(hcat, meanchange(j) for j in Jw)
            off = mean(abs(data.w[j] - data.w[k]) > 4 for j in J)
            for h in 1:H
                truth = data.u[k + h]
                push!(rows_out, (d = d, season = s, k = k, h = h, n_analog = length(J), offseason = off,
                    v1a = var(C[h, :]), v1b = var(C[h, :] .- M[h, :]), v2 = var(U2[h, :]), v3 = var(U3[h, :]),
                    v4 = var(Cw[h, :] .- Mw[h, :]), e2 = truth - median(U2[h, :]), e3 = truth - median(U3[h, :])))
            end
        end
        println("d = $d, $s: fit $(round(t_fit; digits = 1)) s, rollouts $(round(t_roll; digits = 1)) s; ",
            "ρ₁..₃ = $(round.(ρ; digits = 3)), ϕ = $(round(ϕ; digits = 3)); analogs off ±4 weeks: ",
            "$(round(mean(rows_out.offseason[(rows_out.d .== d) .& (rows_out.season .== s)]); digits = 2))")
        flush(stdout)
    end
    tag = window > 0 ? "_w$(window)" : ""
    CSV.write(joinpath(RESULTS, "analogs$(tag).csv"), rows_out)
    CSV.write(joinpath(RESULTS, "analogs_phi$(tag).csv"), params)
    return rows_out, params
end

rms(v) = sqrt(mean(v))
function pooled(g)
    return (sd1a = rms(g.v1a), sd1b = rms(g.v1b), sd2 = rms(g.v2), sd3 = rms(g.v3), sd4 = rms(g.v4),
        real2 = sqrt(mean(abs2, g.e2)), real3 = sqrt(mean(abs2, g.e3)))
end

function boot_ratio(g, num, den; B = 2000, rng = Xoshiro(1))
    groups = [g[g.season .== s, :] for s in unique(g.season)]
    r = Float64[]
    for _ in 1:B
        x = reduce(vcat, groups[rand(rng, 1:length(groups), length(groups))])
        push!(r, rms(x[!, num]) / rms(x[!, den]))
    end
    return quantile(r, (0.05, 0.95))
end

function summarize(rows_out, params; io = stdout)
    df = rows_out[rows_out.season .!= EXCL, :]
    f2(x) = string(round(x; digits = 3))
    for d in sort(unique(df.d))
        p = params[(params.d .== d) .& (params.season .!= EXCL), :]
        println(io, "\nd = $d ($(length(unique(df.k[df.d .== d]))) origins, $(length(unique(df.season))) seasons; ",
            "mean ρ₁, ρ₂, ρ₃ = $(f2(mean(p.ρ1))), $(f2(mean(p.ρ2))), $(f2(mean(p.ρ3))); ϕ (lag 3/2) mean $(f2(mean(p.ϕ))), ",
            "range $(f2(minimum(p.ϕ)))–$(f2(maximum(p.ϕ))); lag-1 est. $(f2(mean(p.ϕ_lag1))), lag-2/1 est. $(f2(mean(p.ϕ_lag2))))")
        println(io, "| h | 1a | 1b | 2 | 3 | 4 | realized (M0 / AR) | 1b/2 [90% CI] | 3/2 [90% CI] |")
        println(io, "| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for h in 1:H
            g = df[(df.d .== d) .& (df.h .== h), :]
            q = pooled(g)
            c1 = boot_ratio(g, :v1b, :v2)
            c3 = boot_ratio(g, :v3, :v2)
            println(io, "| $h | $(f2(q.sd1a)) | $(f2(q.sd1b)) | $(f2(q.sd2)) | $(f2(q.sd3)) | $(f2(q.sd4)) | ",
                "$(f2(q.real2)) / $(f2(q.real3)) | $(round(q.sd1b / q.sd2; digits = 2)) [$(round(c1[1]; digits = 2)), $(round(c1[2]; digits = 2))] | ",
                "$(round(q.sd3 / q.sd2; digits = 2)) [$(round(c3[1]; digits = 2)), $(round(c3[2]; digits = 2))] |")
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    N = isempty(ARGS) ? 300 : parse(Int, ARGS[1])
    window = length(ARGS) > 1 ? parse(Int, ARGS[2]) : 0
    ds = length(ARGS) > 2 ? Tuple(parse.(Int, ARGS[3:end])) : (2, 6, 12)
    seasons = get(ENV, "SEASONS", "") == "" ? VALID : split(ENV["SEASONS"], ",")
    rows_out, params = run_analogs(; N, window, ds, seasons = String.(seasons))
    summarize(rows_out, params)
    open(joinpath(RESULTS, "analogs_summary$(window > 0 ? "_w$(window)" : "").txt"), "w") do io
        summarize(rows_out, params; io)
    end
end
