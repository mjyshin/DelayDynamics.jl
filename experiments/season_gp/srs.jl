# One-step-only noise model with memory, then an S R S signal refit (flu TSCV setup).
# Nothing is tuned on h.
#
#   noise kick  s(x)(√c a_t + √(1 − c) w_t): s(x) = A_het noise sd (calib.jl), a unit AR(1)
#               with ϕ, w white; (c, ϕ) fit by least squares to ρ_k = c ϕ^k, k = 1..4, of the
#               52-week leave-block-out residuals standardized by their model-implied sd
#               (grid on ϕ, c in closed form, clamped to [0, 1])
#   gate        G1: M0 signal + this kick (arms M0, B of calib.jl for reference);
#               G2: (c, ϕ) of the held-out one-step errors at consecutive origins (tscv.csv)
#   refit       R1: refit σ, l of M0 with noise covariance Σ = S[c ϕ^|i−j| + (1 − c)δ_ij]S
#               (zero across the splice); recompute s, c, ϕ; once more. R2: rollouts.
#   horizons    h = 1..min(12, data left)
#
# Run: julia --project=experiments/season_gp experiments/season_gp/srs.jl gate|refit [N] [d ...]

include(joinpath(@__DIR__, "calib.jl"))      # make_blocks, block_residuals, block_acf, choose_ϕ

const HMAX = 12
const DS = (2, 6, 12)

## (c, ϕ) from residual correlations ##

function fit_cϕ(ρ)
    best = (Inf, 0.0, 0.0)
    k = eachindex(ρ)
    for ϕ in 0.005:0.005:0.99
        p = ϕ .^ k
        c = clamp(sum(ρ .* p) / sum(abs2, p), 0.0, 1.0)
        sse = sum(abs2, ρ .- c .* p)
        sse < best[1] && (best = (sse, c, ϕ))
    end
    return best[2], best[3]
end

# Block bootstrap of (c, ϕ): resample whole blocks with replacement
function boot_cϕ(z, blocks; B = 300, rng = Xoshiro(1))
    out = zeros(B, 2)
    for b in 1:B
        pick = blocks[rand(rng, 1:length(blocks), length(blocks))]
        zz = reduce(vcat, (z[B_] for B_ in pick))
        ends = cumsum(length.(pick))
        bl = [(e - length(p) + 1):e for (e, p) in zip(ends, pick)]
        out[b, :] .= fit_cϕ(block_acf(zz, bl))
    end
    return vec(std(out; dims = 1))
end

# Mean model-implied correlation of the standardized block residuals at lags 1..4
function implied_acf(f::GPFit, blocks)
    Ci = inv(f.post.data.C)
    acc, cnt = zeros(4), zeros(Int, 4)
    for B in blocks
        Σ = inv(Symmetric(Ci[B, B]))
        s = sqrt.(diag(Σ))
        R = Σ ./ (s * s')
        for l in 1:4, i in 1:(length(B) - l)
            acc[l] += R[i, i + l]
            cnt[l] += 1
        end
    end
    return acc ./ cnt
end

## Noise sd model (ImprovedMLHGP noise stage, v = 1) ##

# Pseudo-targets |r_i| s_i / √Σ_ii have variance s_i² under the current model
function het_noise(f::GPFit, r, s2, s_cur, floor)
    z = abs.(r) .* s_cur ./ sqrt.(s2)
    gp2 = DelayDynamics.fit(AbstractHomoscedasticGP, ColVecs(f.X[1:(f.P), :]), z; kernel = Matern52Kernel())
    sv = HGP.correction_factor(1)
    return Xs -> max.(sv .* mean(gp2.ρ, ColVecs(Xs[1:(f.P), :])), floor)
end

function noise_stats(f, rows, sp, s_cur, floor)
    blocks = make_blocks(rows, sp, 52)
    r, s2 = block_residuals(f, blocks)
    z = r ./ sqrt.(s2)
    ρ = block_acf(z, blocks)
    c, ϕ = fit_cϕ(ρ)
    se = boot_cϕ(z, blocks)
    ϵfun = het_noise(f, r, s2, s_cur, floor)
    return (; blocks, r, s2, ρ, c, ϕ, se, ϵfun, ρimp = implied_acf(f, blocks))
end

## Signal refit with correlated noise ##

function noise_cov(s, c, ϕ, rows, sp)
    n = length(rows)
    side = sp === nothing ? falses(n) : rows .≥ sp
    R = [i == j ? 1.0 : (side[i] == side[j] ? c * ϕ^abs(rows[i] - rows[j]) : 0.0) for i in 1:n, j in 1:n]
    return Symmetric(s .* R .* s')
end

function refit_signal(f::GPFit, Σ)
    P = f.P
    x = ColVecs(f.X)
    nlp(θ, δ) = -logpdf(GP(kf(θ, P))(x, Matrix(Σ) + δ * I), f.ỹ)
    init = (σ = positive(f.θ.σ), l = positive(copy(f.θ.l)))
    θ, _ = HGP._fit_with_jitter(1.0e-9, 1.0e-3) do δ
        θ, res = HGP.optimize_loss(θ -> nlp(θ, δ), init; g_tol = HGP.default_g_tol(length(f.ỹ)))
        isfinite(res.minimum) || throw(LinearAlgebra.PosDefException(0))
        θ
    end
    post = posterior(GP(kf(θ, P))(x, Matrix(Σ) + 1.0e-9 * I), f.ỹ)
    postf = AbstractGPs.PosteriorGP(GP(kf(θ, P)), post.data)
    θfull = (θ..., ϵ = sqrt(mean(diag(Σ))))
    return GPFit(:M0, θfull, post, postf, f.X, f.ỹ, f.mΔ, f.sΔ, P, nlp(θ, 0.0), 0)
end

## Runs ##

function score_rows!(res, f, inp, data, k, Hk, N, d, s, arm; kw...)
    U = rollout(f, inp, data, k, Hk, N; rng_ξ = Xoshiro(hash((d, k))), rng_g = Xoshiro(0), kw...)
    for row in score(U, data.u[(k + 1):(k + Hk)])
        push!(res, (d = d, season = s, k = k, arm = arm, row...))
    end
end

function setup(data, d, s, splice)
    n_tr = findfirst(==(s), data.season) - 1
    inp = make_inputs(data, n_tr, d)
    rows = collect(d:(n_tr - 1))
    X, Δ = training_set(inp, data, rows)
    f = fit_arm(:M0, X, Δ)
    sp = splice ≤ n_tr ? splice : nothing
    return inp, rows, f, sp
end

function run_gate(; N = 300, ds = DS, seasons = VALID)
    data = flu_data()
    splice = findfirst(==("2022-2023"), data.season)
    res, par = DataFrame(), DataFrame()
    for d in ds, s in seasons
        t = @elapsed begin
            inp, rows, f, sp = setup(data, d, s, splice)
            ns = noise_stats(f, rows, sp, f.θ.ϵ, f.θ.ϵ)
            ϕB, _ = choose_ϕ(ns.ρ)
            push!(par, (d = d, season = s, c = ns.c, ϕ = ns.ϕ, se_c = ns.se[1], se_ϕ = ns.se[2],
                ρ1 = ns.ρ[1], ρ2 = ns.ρ[2], ρ3 = ns.ρ[3], ρ4 = ns.ρ[4],
                imp1 = ns.ρimp[1], imp2 = ns.ρimp[2], imp3 = ns.ρimp[3], imp4 = ns.ρimp[4], ϕB = ϕB))
            for k in flu_origins(data, s; H = 4)
                Hk = min(HMAX, length(data.u) - k)
                score_rows!(res, f, inp, data, k, Hk, N, d, s, "M0")
                score_rows!(res, f, inp, data, k, Hk, N, d, s, "B"; ϵfun = ns.ϵfun, ϕ = ϕB)
                score_rows!(res, f, inp, data, k, Hk, N, d, s, "G1"; ϵfun = ns.ϵfun, ϕ = ns.ϕ, c = ns.c)
            end
        end
        println("d = $d, $s: $(round(t; digits = 1)) s; ρ₁..₄ $(round.(ns.ρ; digits = 3)) (implied $(round.(ns.ρimp; digits = 3))); ",
            "c = $(round(ns.c; digits = 2)) ± $(round(ns.se[1]; digits = 2)), ϕ = $(round(ns.ϕ; digits = 2)) ± $(round(ns.se[2]; digits = 2))")
        flush(stdout)
    end
    CSV.write(joinpath(RESULTS, "srs_gate.csv"), res)
    CSV.write(joinpath(RESULTS, "srs_gate_params.csv"), par)
    return res, par
end

function run_refit(; N = 300, ds = DS, seasons = VALID)
    data = flu_data()
    splice = findfirst(==("2022-2023"), data.season)
    res, par = DataFrame(), DataFrame()
    for d in ds, s in seasons
        t = @elapsed begin
            inp, rows, f0, sp = setup(data, d, s, splice)
            ϵ0 = f0.θ.ϵ
            ns = noise_stats(f0, rows, sp, ϵ0, ϵ0)
            f = f0
            for it in 1:2
                sv = ns.ϵfun(f.X)
                f = refit_signal(f0, noise_cov(sv, ns.c, ns.ϕ, rows, sp))
                ns = noise_stats(f, rows, sp, sv, ϵ0)
                push!(par, (d = d, season = s, iter = it, σ0 = f0.θ.σ, σ = f.θ.σ,
                    l0 = join(round.(f0.θ.l; sigdigits = 3), ";"), l = join(round.(f.θ.l; sigdigits = 3), ";"),
                    lratio_geo = exp(mean(log.(f.θ.l ./ f0.θ.l))), mean_s = mean(ns.ϵfun(f.X)) * f.sΔ, ϵ0 = ϵ0 * f.sΔ,
                    c = ns.c, ϕ = ns.ϕ, ρ1 = ns.ρ[1], ρ2 = ns.ρ[2]))
            end
            for k in flu_origins(data, s; H = 4)
                Hk = min(HMAX, length(data.u) - k)
                score_rows!(res, f, inp, data, k, Hk, N, d, s, "R"; ϵfun = ns.ϵfun, ϕ = ns.ϕ, c = ns.c)
            end
        end
        p = par[end, :]
        println("d = $d, $s: $(round(t; digits = 1)) s; σ $(round(p.σ0; digits = 2)) → $(round(p.σ; digits = 2)), ",
            "l geo ratio $(round(p.lratio_geo; digits = 2)), mean s $(round(p.mean_s; digits = 3)) (ϵ0 $(round(p.ϵ0; digits = 3))), ",
            "c $(round(p.c; digits = 2)), ϕ $(round(p.ϕ; digits = 2))")
        flush(stdout)
    end
    CSV.write(joinpath(RESULTS, "srs_refit.csv"), res)
    CSV.write(joinpath(RESULTS, "srs_refit_params.csv"), par)
    return res, par
end

## Summaries ##

function boot_ratio_ci(g; B = 2000, rng = Xoshiro(1))
    groups = [g[g.season .== s, :] for s in unique(g.season)]
    r = Float64[]
    for _ in 1:B
        x = reduce(vcat, groups[rand(rng, 1:length(groups), length(groups))])
        push!(r, rms(x.logerr) / rms(x.sdlog))
    end
    return quantile(r, (0.05, 0.95))
end

function ratio_table(df, arms, hs; io = stdout)
    f2(x) = string(round(x; digits = 2))
    for d in sort(unique(df.d))
        println(io, "\nd = $d")
        println(io, "| h | ", join(["$a ratio [90% CI] / cov90" for a in arms], " | "), " |")
        println(io, "| --- | ", join(fill("---", length(arms)), " | "), " |")
        for h in hs
            cells = String[]
            for a in arms
                g = df[(df.d .== d) .& (df.h .== h) .& (df.arm .== a), :]
                nrow(g) == 0 && (push!(cells, "–"); continue)
                ci = boot_ratio_ci(g)
                push!(cells, "$(f2(rms(g.logerr) / rms(g.sdlog))) [$(f2(ci[1])), $(f2(ci[2]))] / $(f2(mean(g.cov90)))")
            end
            println(io, "| $h | ", join(cells, " | "), " |")
        end
    end
end

# G2: held-out one-step errors at consecutive origins (M0, tscv.csv), e = −logerr / sdlog
function g2(; B = 2000, rng = Xoshiro(2))
    t = CSV.read(joinpath(RESULTS, "tscv.csv"), DataFrame)
    t = t[(t.arm .== "M0") .& (t.h .== 1) .& (t.season .!= EXCL), :]
    out = DataFrame()
    acf_of(g) = begin
        num, cnt = zeros(4), zeros(Int, 4)
        m2 = 0.0
        for x in groupby(g, :season)
            e = Dict(zip(x.k, -x.logerr ./ x.sdlog))
            m2 += sum(abs2, values(e))
            for (k, v) in e, l in 1:4
                haskey(e, k + l) && (num[l] += v * e[k + l]; cnt[l] += 1)
            end
        end
        num ./ cnt ./ (m2 / nrow(g))
    end
    for d in DS
        g = t[t.d .== d, :]
        ρ = acf_of(g)
        c, ϕ = fit_cϕ(ρ)
        seasons = unique(g.season)
        bs = zeros(B, 2)
        for b in 1:B
            pick = seasons[rand(rng, 1:length(seasons), length(seasons))]
            gb = reduce(vcat, [transform(g[g.season .== s, :], :season => (_ -> "$s#$i") => :season) for (i, s) in enumerate(pick)])
            bs[b, :] .= fit_cϕ(acf_of(gb))
        end
        se = vec(std(bs; dims = 1))
        push!(out, (d = d, n = nrow(g), ρ1 = ρ[1], ρ2 = ρ[2], ρ3 = ρ[3], ρ4 = ρ[4], c = c, ϕ = ϕ, se_c = se[1], se_ϕ = se[2]))
    end
    return out
end

function summarize_gate(; io = stdout)
    res = CSV.read(joinpath(RESULTS, "srs_gate.csv"), DataFrame)
    par = CSV.read(joinpath(RESULTS, "srs_gate_params.csv"), DataFrame)
    df = res[res.season .!= EXCL, :]
    f2(x) = string(round(x; digits = 2))
    println(io, "## G1 training (c, ϕ) per d (seasons except $EXCL)")
    for d in DS
        p = par[(par.d .== d) .& (par.season .!= EXCL), :]
        last_ = par[(par.d .== d) .& (par.season .== "2025-2026"), :]
        println(io, "d = $d: mean ρ₁..₄ $(f2(mean(p.ρ1))), $(f2(mean(p.ρ2))), $(f2(mean(p.ρ3))), $(f2(mean(p.ρ4))) ",
            "(model-implied $(f2(mean(p.imp1))), $(f2(mean(p.imp2))), $(f2(mean(p.imp3))), $(f2(mean(p.imp4)))); ",
            "c mean $(f2(mean(p.c))) (block-boot SE $(f2(mean(p.se_c)))), ϕ mean $(f2(mean(p.ϕ))) (SE $(f2(mean(p.se_ϕ)))); ",
            "12-season fit: c $(f2(last_.c[1])) ± $(f2(last_.se_c[1])), ϕ $(f2(last_.ϕ[1])) ± $(f2(last_.se_ϕ[1]))")
    end
    println(io, "\n## G2 held-out one-step errors (M0, consecutive origins; season-bootstrap SE)")
    for r in eachrow(g2())
        println(io, "d = $(r.d) ($(r.n) errors): ρ₁..₄ $(f2(r.ρ1)), $(f2(r.ρ2)), $(f2(r.ρ3)), $(f2(r.ρ4)); ",
            "c $(f2(r.c)) ± $(f2(r.se_c)), ϕ $(f2(r.ϕ)) ± $(f2(r.se_ϕ))")
    end
    println(io, "\n## Spread ratio (RMS realized / RMS forecast sd) and cov90")
    ratio_table(df, ("M0", "B", "G1"), 1:4; io)
end

function summarize_refit(; io = stdout)
    gate = CSV.read(joinpath(RESULTS, "srs_gate.csv"), DataFrame)
    ref = CSV.read(joinpath(RESULTS, "srs_refit.csv"), DataFrame)
    par = CSV.read(joinpath(RESULTS, "srs_refit_params.csv"), DataFrame)
    df = vcat(gate, ref)
    df = df[df.season .!= EXCL, :]
    f2(x) = string(round(x; digits = 2))
    f3(x) = string(round(x; digits = 3))
    println(io, "## R1 parameter changes (mean over seasons except $EXCL)")
    for d in DS, it in 1:2
        p = par[(par.d .== d) .& (par.iter .== it) .& (par.season .!= EXCL), :]
        println(io, "d = $d, iter $it: σ $(f2(mean(p.σ0))) → $(f2(mean(p.σ))); lengthscale geometric ratio $(f2(mean(p.lratio_geo))) ",
            "(range $(f2(minimum(p.lratio_geo)))–$(f2(maximum(p.lratio_geo)))); mean s $(f3(mean(p.mean_s))) (M0 ϵ $(f3(mean(p.ϵ0)))); ",
            "c $(f2(mean(p.c))), ϕ $(f2(mean(p.ϕ))), ρ₁ $(f2(mean(p.ρ1)))")
    end
    println(io, "\n## R2 spread ratio and cov90 (h = 1, 4, 8, 12)")
    ratio_table(df, ("M0", "B", "G1", "R"), (1, 4, 8, 12); io)
    println(io, "\n## One-step held-out RMSE (log) and WIS ×1e4 by h")
    for d in DS
        println(io, "d = $d:")
        for a in ("M0", "B", "G1", "R")
            g = df[(df.d .== d) .& (df.arm .== a), :]
            g1 = g[g.h .== 1, :]
            w = [mean(g.wis[g.h .== h]) * 1.0e4 for h in 1:HMAX if any(g.h .== h)]
            println(io, "  $a: RMSE h=1 $(f3(rms(g1.logerr))); WIS h=1..12 ", join(round.(w; digits = 1), ", "))
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    stage = ARGS[1]
    N = length(ARGS) > 1 ? parse(Int, ARGS[2]) : 300
    ds = length(ARGS) > 2 ? Tuple(parse.(Int, ARGS[3:end])) : DS
    seasons = get(ENV, "SEASONS", "") == "" ? VALID : String.(split(ENV["SEASONS"], ","))
    if stage == "gate"
        run_gate(; N, ds, seasons)
        open(io -> summarize_gate(; io), joinpath(RESULTS, "srs_gate_summary.txt"), "w")
        summarize_gate()
    elseif stage == "refit"
        run_refit(; N, ds, seasons)
        open(io -> summarize_refit(; io), joinpath(RESULTS, "srs_refit_summary.txt"), "w")
        summarize_refit()
    elseif stage == "summary"
        summarize_gate(); summarize_refit()
    end
end
