# Step 4 (reduced): SIRS scenario S2 of the review (§E). The user's SIRS (user_sirs.jl) with
# a second, slow driver component: η = η_fast + η_slow, η_fast ~ GP(0, 0.05² Matérn52(6.5)),
# η_slow ~ GP(0, 0.05² Matérn52(40)). No measurement noise. 30 years after a 10-year discard.
#
# Protocol: refit at 15, 20, 25 training years; each fit forecasts the next 5 years.
# Origins: weeks where the noise-free incidence exceeds a threshold set for 10 weeks per
# year on average. Arms M0, M1, M2; H = 4; N trajectories.
#
# Run: julia --project=experiments/season_gp experiments/season_gp/sirs_s2.jl [N] [d ...]

include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "..", "forecast_calibration", "user_sirs.jl"))

const H = 4
const ARMS = (:M0, :M1, :M2)

function s2_data(; years = 30, discard = 10, σ = 0.05, σ_slow = 0.05, l_slow = 40.0, seed = 42)
    model = get_model(; n_seasons = years + discard, σ, seed)
    Random.seed!(seed + 1)
    ηslow = rand(GP(σ_slow^2 * with_lengthscale(Matern52Kernel(), l_slow))(model.t, 1.0e-9))
    R0t = max.(1.0e-6, model.R0 .+ ηslow)
    β = cubic_spline_interpolation(model.t, R0t .* model.θ.γ)
    sim = run_sim(model; θ = (model.θ..., β = β))
    k = (52 * discard + 1):length(sim.t)
    y = sim.y[k]
    w = round.(Int, sim.w[k])
    season = fld.(round.(Int, sim.t[k]), 52)
    return (; y, u = log.(y), w, season = string.(season), year = season .- discard)
end

function s2_threshold(data)
    yrs = unique(data.year)
    count_above(q) = mean(count(i -> data.year[i] == s && data.y[i] ≥ q, eachindex(data.y)) for s in yrs)
    lo, hi = extrema(data.y)
    for _ in 1:60
        q = sqrt(lo * hi)
        count_above(q) > 10 ? (lo = q) : (hi = q)
    end
    return sqrt(lo * hi)
end

function run_s2(; N = 300, ds = (2, 12), refits = (15, 20, 25))
    data = s2_data()
    q = s2_threshold(data)
    out = joinpath(RESULTS, "sirs_s2.csv")
    outfit = joinpath(RESULTS, "sirs_s2_fits.csv")
    for d in ds, r in refits
        n_tr = findfirst(≥(r), data.year) - 1
        inp = make_inputs(data, n_tr, d)
        X, Δ = training_set(inp, data, d:(n_tr - 1))
        fits = Dict{Symbol, GPFit}()
        fitrows = DataFrame()
        for arm in ARMS
            t = @elapsed fits[arm] = fit_arm(arm, X, Δ; θ0 = arm == :M0 ? nothing : fits[:M0].θ)
            f = fits[arm]
            push!(fitrows, (d = d, years = r, n = length(Δ), arm = String(arm), σ = f.θ.σ * f.sΔ, ϵ = f.θ.ϵ * f.sΔ,
                σ_g = arm == :M0 ? 0.0 : f.θ.σ_g * f.sΔ, l_t = arm == :M0 ? NaN : f.θ.l_t, nlp = f.nlp, t_fit = t))
        end
        origins = [k for k in (n_tr + 1):length(data.u) if data.year[k] < r + 5 && data.y[k] ≥ q && k + H ≤ length(data.u)]
        res = DataFrame()
        t_roll = @elapsed for k in origins, arm in ARMS
            U = rollout(fits[arm], inp, data, k, H, N; rng_ξ = Xoshiro(hash((d, k))), rng_g = Xoshiro(hash((d, k, 2))))
            for row in score(U, data.u[(k + 1):(k + H)])
                push!(res, (d = d, years = r, season = data.season[k], k = k, arm = String(arm), row...))
            end
        end
        CSV.write(out, res; append = isfile(out))
        CSV.write(outfit, fitrows; append = isfile(outfit))
        h4 = res[res.h .== 4, :]
        println("d = $d, refit at $r years (n = $(length(Δ))): fits ", join(round.(fitrows.t_fit; digits = 1), "/"),
            " s, $(length(origins)) origins, rollouts $(round(t_roll; digits = 1)) s; σ_g/l_t M1 ",
            "$(round(fitrows.σ_g[2]; digits = 3))/$(round(fitrows.l_t[2]; digits = 1)), M2 $(round(fitrows.σ_g[3]; digits = 3))/$(round(fitrows.l_t[3]; digits = 1)); ",
            "spread h=4 ", join(["$a $(round(spread_ratio(g.logerr, g.wid80); digits = 2))" for (a, g) in pairs(groupby(h4, :arm))], ", "))
        flush(stdout)
    end
    df = CSV.read(out, DataFrame)
    println("\nPooled over refits (origins in years 15–29):")
    for g in groupby(df, [:d, :arm])
        s = [spread_ratio(x.logerr, x.wid80) for x in groupby(g, :h)]
        c = [mean(x.cov90) for x in groupby(g, :h)]
        println("d = $(g.d[1]) $(g.arm[1]): spread h=1..4 ", round.(s; digits = 2), ", cov90 ", round.(c; digits = 2),
            ", WIS×1e4 $(round(1.0e4 * mean(g.wis); digits = 3)), log WIS proxy |logerr| $(round(mean(abs.(g.logerr)); digits = 3))")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    N = isempty(ARGS) ? 300 : parse(Int, ARGS[1])
    ds = length(ARGS) > 1 ? Tuple(parse.(Int, ARGS[2:end])) : (2, 12)
    run_s2(; N, ds)
end
