# Step 3: flu TSCV (notebook protocol). For each validation season s and d: train once on
# every earlier season (expanding window, spliced series), fit M0, M1, M2 (M1/M2 start from
# M0's θ); at each epidemic-period origin forecast H = 4 weeks with N trajectories per arm
# (common ξ random numbers across arms). M1/M2 also condition g on the last m one-step
# residuals before the origin (in-season data the baseline does not use).
#
# Outputs (appended per (d, s)): results/tscv.csv (one row per origin × h × arm),
# results/tscv_fits.csv (one row per fit).
#
# Run: [TAG=_x] julia --project=experiments/season_gp experiments/season_gp/tscv.jl [N] [d ...] [-- season ...]

include(joinpath(@__DIR__, "common.jl"))

const H = 4
const ARMS = (:M0, :M1, :M2)
const VALID = ["2012-2013", "2013-2014", "2014-2015", "2015-2016", "2016-2017", "2017-2018",
    "2018-2019", "2022-2023", "2023-2024", "2024-2025", "2025-2026"]

function append_csv(path, df)
    CSV.write(path, df; append = isfile(path))
end

function run_tscv(; N = 300, ds = (2, 6, 12), seasons = VALID, tag = "")
    data = flu_data()
    out = joinpath(RESULTS, "tscv$(tag).csv")
    outfit = joinpath(RESULTS, "tscv_fits$(tag).csv")
    for d in ds, s in seasons
        n_tr = findfirst(==(s), data.season) - 1
        n_seasons = length(unique(data.season[1:n_tr]))
        inp = make_inputs(data, n_tr, d)
        rows = d:(n_tr - 1)
        X, Δ = training_set(inp, data, rows)
        fits = Dict{Symbol, GPFit}()
        fitrows = DataFrame()
        for arm in ARMS
            t = @elapsed fits[arm] = fit_arm(arm, X, Δ; θ0 = arm == :M0 ? nothing : fits[:M0].θ)
            f = fits[arm]
            push!(fitrows, (d = d, season = s, n_seasons = n_seasons, n = length(Δ), arm = String(arm),
                sΔ = f.sΔ, σ = f.θ.σ * f.sΔ, ϵ = f.θ.ϵ * f.sΔ,
                σ_g = arm == :M0 ? 0.0 : f.θ.σ_g * f.sΔ, l_t = arm == :M0 ? NaN : f.θ.l_t,
                l = join(round.(f.θ.l; sigdigits = 4), ";"), nlp = f.nlp, iters = f.iters, t_fit = t))
        end
        res = DataFrame()
        t_roll = @elapsed for k in flu_origins(data, s; H)
            truth = data.u[(k + 1):(k + H)]
            for arm in ARMS
                U = rollout(fits[arm], inp, data, k, H, N; rng_ξ = Xoshiro(hash((d, k))), rng_g = Xoshiro(hash((d, k, 2))))
                for r in score(U, truth)
                    push!(res, (d = d, season = s, n_seasons = n_seasons, k = k, week = data.w[k], arm = String(arm), r...))
                end
            end
        end
        append_csv(out, res)
        append_csv(outfit, fitrows)
        m = combine(groupby(res, :arm), :wis => mean => :L, :cov90 => mean => :cov90)
        f2 = fits[:M2]
        println("d = $d, $s ($n_seasons seasons, n = $(length(Δ))): fits ",
            join(round.(fitrows.t_fit; digits = 1), "/"), " s, rollouts $(round(t_roll; digits = 1)) s; ",
            "M2 σ_g = $(round(f2.θ.σ_g * f2.sΔ; sigdigits = 3)), l_t = $(round(f2.θ.l_t; digits = 1)), ϵ = $(round(f2.θ.ϵ * f2.sΔ; sigdigits = 3)); ",
            "L ×1e4 = ", join(["$(r.arm) $(round(1.0e4 * r.L; digits = 2))" for r in eachrow(m)], ", "),
            "; cov90 = ", join(round.(m.cov90; digits = 2), "/"))
        flush(stdout)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    i = findfirst(==("--"), ARGS)
    head = i === nothing ? ARGS : ARGS[1:(i - 1)]
    seasons = i === nothing ? VALID : ARGS[(i + 1):end]
    N = isempty(head) ? 300 : parse(Int, head[1])
    ds = length(head) > 1 ? Tuple(parse.(Int, head[2:end])) : (2, 6, 12)
    tag = get(ENV, "TAG", "")
    run_tscv(; N, ds, seasons, tag)
end
