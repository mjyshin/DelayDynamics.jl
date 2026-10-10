# Does a phase-space RNN beat the GP forecaster? Flu TSCV, h = 1..min(12, data left).
#
#   GP_pkg  the package forecaster as the user runs it: Dynamics(y, d; delay = 1,
#           reduce_delay = PCAReducer(pratio = 0.9), prop_space = DataSpace(propagate = 1,
#           extend_phase = true)) on y = [log incidence, raw week]; package defaults otherwise
#           (JointMode, ImprovedMLHGP, Matérn 5/2, Mixture aggregator); forecasts through
#           DynamicalSystem + trajectory with the future weeks in `yt`
#   RNN     model code from sciml/julia/rnn/rnn.ipynb (RNNForecaster, rnn_step, Gaussian NLL,
#           Lux Training loop). Input x_t = the standardized GP input [u_t; z_t] with the week
#           row set to w_{t+1}. Two Gaussian heads, Δu_{t+1} and u_{t+1}, teacher-forced
#           one-step NLL. Rollout: per step and trajectory, the delta or the value head with
#           probability 1/2 (the package's Mixture rule), sample, re-encode z with the fitted
#           encoder; one hidden state per trajectory, warmed up on the history to the origin.
#           GRU, hidden 32, window 40, burn-in 10, batch 32, Adam 3e-3. Iterations: early
#           stopping on the one-step NLL of the last training season (≤ 3000, checked every
#           100), then a refit on all training seasons for that many iterations.
#   M0, B   from peak_s3.csv and srs_gate.csv (same seeds, h ≤ 12)
#
# Run: julia --project=experiments/season_gp experiments/season_gp/rnn.jl gp|rnn|robust|report [N] [d ...]

include(joinpath(@__DIR__, "srs.jl"))
using Lux: Lux, GRUCell, Dense, Training, AutoZygote, softplus
using Optimisers: Adam

## RNN model (from rnn.ipynb) ##

struct RNNForecaster{C, Hd} <: Lux.AbstractLuxContainerLayer{(:cell, :head)}
    cell::C
    head::Hd
end
RNNForecaster(d_in, d_hidden, d_out; cell = GRUCell) = RNNForecaster(cell(d_in => d_hidden), Dense(d_hidden => d_out))

function rnn_step(m::RNNForecaster, x, carry, ps, st)
    input = carry === nothing ? x : (x, carry)
    (h, carry), st_cell = m.cell(input, ps.cell, st.cell)
    out, st_head = m.head(h, ps.head, st.head)
    return out, carry, (cell = st_cell, head = st_head)
end

# Two Gaussian heads: out rows (μ_Δ, ρ_Δ, μ_u, ρ_u), σ = softplus(ρ) + 1e-3
heads(out) = (out[1:1, :], softplus.(out[2:2, :]) .+ 1.0f-3, out[3:3, :], softplus.(out[4:4, :]) .+ 1.0f-3)
function nll2(out, y)
    μd, σd, μu, σu = heads(out)
    return mean(log.(σd) .+ abs2.(y[1:1, :] .- μd) ./ (2 .* σd .^ 2) .+ log.(σu) .+ abs2.(y[2:2, :] .- μu) ./ (2 .* σu .^ 2)) / 2
end

# Windows hold [x; y] rows: x (P rows) is the input at t, y (2 rows) the targets of t
function objective(P, burnin)
    return function (model, ps, st, W)
        carry, loss = nothing, 0.0f0
        for t in 1:size(W, 2)
            out, carry, st = rnn_step(model, W[1:P, t, :], carry, ps, st)
            t > burnin && (loss += nll2(out, W[(P + 1):end, t, :]))
        end
        return loss / (size(W, 2) - burnin), st, (;)
    end
end

function seq_nll(model, ps, st, S, P, score_from)
    carry, tot, n = nothing, 0.0, 0
    for t in 1:size(S, 2)
        out, carry, st = rnn_step(model, S[1:P, t:t], carry, ps, st)
        t ≥ score_from && (tot += nll2(out, S[(P + 1):end, t:t]); n += 1)
    end
    return tot / n
end

const RNN_HP = (window = 40, burnin = 10, batch = 32, lr = 3.0f-3, maxit = 3000, every = 100)

function train_rnn(S, P, iters; hidden, seed, val = nothing)
    rng = Xoshiro(seed)
    model = RNNForecaster(P, hidden, 4)
    ps, st = Lux.setup(rng, model)
    ts = Training.TrainState(model, ps, st, Adam(RNN_HP.lr))
    obj = objective(P, RNN_HP.burnin)
    L = RNN_HP.window
    hist = Tuple{Int, Float64}[]
    for it in 1:iters
        starts = rand(rng, 1:(size(S, 2) - L + 1), RNN_HP.batch)
        W = stack(S[:, s:(s + L - 1)] for s in starts)
        _, _, _, ts = Training.single_train_step!(AutoZygote(), obj, W, ts)
        if val !== nothing && it % RNN_HP.every == 0
            push!(hist, (it, seq_nll(model, ts.parameters, Lux.testmode(ts.states), val.S, P, val.from)))
        end
    end
    return model, ts.parameters, Lux.testmode(ts.states), hist
end

## RNN data ##

# RNN input at t: GP input rows 1:P with the week row replaced by standardized w_{t+1}
function rnn_x(inp, data, xgp::AbstractVector, t)
    P = nphase(inp)
    x = xgp[1:P]
    x[P] = (data.w[t + 1] - inp.μx[P]) / inp.sx[P]
    return Float32.(x)
end

function rnn_sequence(inp, data, rows, sc)
    X = reduce(hcat, rnn_x(inp, data, gp_input(inp, t), t) for t in rows)
    Y = Float32.(vcat(((data.u[rows .+ 1] .- data.u[rows]) .- sc.mΔ)' ./ sc.sΔ, (data.u[rows .+ 1] .- sc.mu)' ./ sc.su))
    return vcat(X, Y)
end

struct RNNFit
    model::Any
    ps::Any
    st::Any
    sc::NamedTuple
    iters::Int
    P::Int
end

function fit_rnn(inp, data, n_tr, d; hidden = 32, seed = 0)
    P = nphase(inp)
    rows = collect(d:(n_tr - 1))
    Δ = data.u[rows .+ 1] .- data.u[rows]
    last_s = data.season[n_tr]
    vstart = findfirst(==(last_s), data.season)              # first week of the last training season
    trrows = filter(t -> t + 1 < vstart, rows)
    sc = (mΔ = mean(Δ[1:length(trrows)]), sΔ = std(Δ[1:length(trrows)]),
        mu = mean(data.u[trrows .+ 1]), su = std(data.u[trrows .+ 1]))
    Str = rnn_sequence(inp, data, trrows, sc)
    Sall = rnn_sequence(inp, data, rows, sc)
    _, _, _, hist = train_rnn(Str, P, RNN_HP.maxit; hidden, seed, val = (S = Sall, from = length(trrows) + 1))
    best = hist[argmin(last.(hist))][1]
    sc2 = (mΔ = mean(Δ), sΔ = std(Δ), mu = mean(data.u[rows .+ 1]), su = std(data.u[rows .+ 1]))
    model, ps, st, _ = train_rnn(rnn_sequence(inp, data, rows, sc2), P, best; hidden, seed)
    return RNNFit(model, ps, st, sc2, best, P), hist
end

function rollout_rnn(r::RNNFit, inp, data, k, Hk, N; rng)
    d = inp.d
    P = r.P
    carry, st = nothing, r.st
    for t in d:(k - 1)
        _, carry, st = rnn_step(r.model, rnn_x(inp, data, gp_input(inp, t), t)[:, :], carry, r.ps, st)
    end
    carry = map(c -> repeat(c, 1, N), carry)
    U = Matrix{Float64}(undef, d + Hk, N)
    U[1:d, :] .= data.u[(k - d + 1):k]
    X = repeat(rnn_x(inp, data, gp_input(inp, k), k), 1, N)
    for j in 1:Hk
        i = k + j - 1
        out, carry, st = rnn_step(r.model, X, carry, r.ps, st)
        μd, σd, μu, σu = heads(out)
        ε = randn(rng, N)
        usedelta = rand(rng, N) .< 0.5
        for n in 1:N
            U[d + j, n] = usedelta[n] ? U[d + j - 1, n] + r.sc.mΔ + r.sc.sΔ * (μd[n] + σd[n] * ε[n]) :
                          r.sc.mu + r.sc.su * (μu[n] + σu[n] * ε[n])
        end
        if j < Hk
            for n in 1:N
                X[:, n] .= rnn_x(inp, data, window_input(inp, data, view(U, (j + 1):(j + d), n), i + 1), i + 1)
            end
        end
    end
    return U[(d + 1):end, :]
end

## Runs ##

const OUT = Dict("gp" => "rnn_gp", "rnn" => "rnn_rnn", "robust" => "rnn_robust")

function run_gp(; N = 300, ds = DS, seasons = VALID)
    data = flu_data()
    res, tim = DataFrame(), DataFrame()
    for d in ds, s in seasons
        n_tr = findfirst(==(s), data.season) - 1
        Ytr = Float32.(hcat(data.u[1:n_tr], data.w[1:n_tr]))
        t_fit = @elapsed dyn = Dynamics(StateSpaceSet(Ytr), d; delay = 1,
            reduce_delay = PCAReducer(pratio = 0.9), prop_space = DataSpace(propagate = 1, extend_phase = true))
        t_fc = @elapsed for k in flu_origins(data, s; H = 4)
            Hk = min(HMAX, length(data.u) - k)
            Y0 = Float32.(hcat(data.u[1:k], data.w[1:k]))
            Yt = fill(Float32(NaN), Hk, 2)
            Yt[:, 2] .= data.w[(k + 1):(k + Hk)]
            sys = DynamicalSystem(dyn, StateSpaceSet(Y0); yt = StateSpaceSet(Yt), rng = Xoshiro(hash((d, k))))
            sol = trajectory(sys, Hk; trajectories = N)
            U = Float64.(Array(sol.y)[1, 2:(Hk + 1), :])
            for sc in score(U, data.u[(k + 1):(k + Hk)])
                push!(res, (arm = "GP_pkg", d = d, season = s, k = k, sc...))
            end
        end
        push!(tim, (arm = "GP_pkg", d = d, season = s, t_fit = t_fit, t_fc = t_fc, iters = 0))
        println("GP_pkg d = $d, $s: fit $(round(t_fit; digits = 1)) s, forecasts $(round(t_fc; digits = 1)) s"); flush(stdout)
    end
    return res, tim
end

function run_rnn(; N = 300, ds = DS, seasons = VALID, variants = [("RNN", 32, 0)])
    data = flu_data()
    res, tim = DataFrame(), DataFrame()
    for (name, hidden, seed) in variants, d in ds, s in seasons
        n_tr = findfirst(==(s), data.season) - 1
        inp = make_inputs(data, n_tr, d)
        t_fit = @elapsed r, hist = fit_rnn(inp, data, n_tr, d; hidden, seed)
        t_fc = @elapsed for k in flu_origins(data, s; H = 4)
            Hk = min(HMAX, length(data.u) - k)
            U = rollout_rnn(r, inp, data, k, Hk, N; rng = Xoshiro(hash((d, k))))
            for sc in score(U, data.u[(k + 1):(k + Hk)])
                push!(res, (arm = name, d = d, season = s, k = k, sc...))
            end
        end
        push!(tim, (arm = name, d = d, season = s, t_fit = t_fit, t_fc = t_fc, iters = r.iters))
        println("$name d = $d, $s: fit $(round(t_fit; digits = 1)) s (best iters $(r.iters), val NLL ",
            "$(round(minimum(last.(hist)); digits = 3)) at $(r.iters), $(round(last(hist)[2]; digits = 3)) at 3000), forecasts $(round(t_fc; digits = 1)) s")
        flush(stdout)
    end
    return res, tim
end

## Report ##

function load_all()
    parts = DataFrame[]
    for f in ("rnn_gp", "rnn_rnn", "rnn_robust")
        p = joinpath(RESULTS, "$f.csv")
        isfile(p) && push!(parts, select(CSV.read(p, DataFrame), :arm, :d, :season, :k, :h, :wis, :cov90, :logerr, :sdlog))
    end
    p3 = CSV.read(joinpath(RESULTS, "peak_s3.csv"), DataFrame)
    push!(parts, select(p3[p3.arm .== "M0", :], :arm, :d, :season, :k, :h, :wis, :cov90, :logerr, :sdlog))
    g = CSV.read(joinpath(RESULTS, "srs_gate.csv"), DataFrame)
    g = g[g.arm .== "B", :]
    g.arm .= "M0+B"
    push!(parts, select(g, :arm, :d, :season, :k, :h, :wis, :cov90, :logerr, :sdlog))
    df = vcat(parts...)
    return df[df.season .!= EXCL, :]
end

function report(; io = stdout)
    df = load_all()
    r2(x) = string(round(x; digits = 2))
    r3(x) = string(round(x; digits = 3))
    main = [a for a in ("M0", "M0+B", "GP_pkg", "RNN") if a in df.arm]
    println(io, "## Main table (seasons except $EXCL; WIS ×1e4; ratio = RMS error / RMS forecast sd)")
    println(io, "| arm | d | L (h=1..4) | WIS h=1/4/8/12 | RMSE h=1/4/8/12 | ratio h=1/4/8/12 [90% CI at h=4] | cov90 h=1/4/8/12 |")
    println(io, "| --- | --- | --- | --- | --- | --- | --- |")
    for a in main, d in DS
        g = df[(df.arm .== a) .& (df.d .== d), :]
        nrow(g) == 0 && continue
        gh(h) = g[g.h .== h, :]
        ci = boot_ratio_ci(gh(4))
        println(io, "| $a | $d | $(r2(1.0e4 * mean(g.wis[g.h .≤ 4]))) | ", join([r2(1.0e4 * mean(gh(h).wis)) for h in (1, 4, 8, 12)], "/"),
            " | ", join([r3(rms(gh(h).logerr)) for h in (1, 4, 8, 12)], "/"),
            " | ", join([r2(rms(gh(h).logerr) / rms(gh(h).sdlog)) for h in (1, 4, 8, 12)], "/"), " [$(r2(ci[1])), $(r2(ci[2]))]",
            " | ", join([r2(mean(gh(h).cov90)) for h in (1, 4, 8, 12)], "/"), " |")
    end
    println(io, "\n## d-sensitivity: L by d, and mean per-season (max − min)/mean across d")
    for a in main
        g = df[(df.arm .== a) .& (df.h .≤ 4), :]
        L = combine(groupby(g, [:season, :d]), :wis => mean => :L)
        all(any(L.d .== d) for d in DS) || continue
        M = [only(L.L[(L.season .== s) .& (L.d .== d)]) for s in unique(L.season), d in DS]
        println(io, "$a: L ×1e4 = $(join(round.(1.0e4 .* vec(mean(M; dims = 1)); digits = 1), " / ")); ",
            "(max−min)/mean $(r2(mean((maximum(M; dims = 2) .- minimum(M; dims = 2)) ./ mean(M; dims = 2))))")
    end
    println(io, "\n## Per-season L ×1e4 (h = 1..4), d = 6")
    seasons = sort(unique(df.season))
    println(io, "| arm | ", join(seasons, " | "), " |")
    println(io, "| --- | ", join(fill("---", length(seasons)), " | "), " |")
    for a in sort(unique(df.arm))
        g = df[(df.arm .== a) .& (df.d .== 6) .& (df.h .≤ 4), :]
        nrow(g) == 0 && continue
        println(io, "| $a | ", join([r2(1.0e4 * mean(g.wis[g.season .== s])) for s in seasons], " | "), " |")
    end
    rob = [a for a in unique(df.arm) if startswith(a, "RNN")]
    if length(rob) > 1
        println(io, "\n## RNN robustness at d = 6 (hidden 16/32/64, seeds 0/1/2 at hidden 32)")
        Ls, R4 = Float64[], Float64[]
        for a in sort(rob)
            g = df[(df.arm .== a) .& (df.d .== 6), :]
            L = 1.0e4 * mean(g.wis[g.h .≤ 4])
            r4 = rms(g.logerr[g.h .== 4]) / rms(g.sdlog[g.h .== 4])
            push!(Ls, L); push!(R4, r4)
            println(io, "$a: L $(r2(L)), WIS h=12 $(r2(1.0e4 * mean(g.wis[g.h .== 12]))), ratio h=4 $(r2(r4)), cov90 h=4 $(r2(mean(g.cov90[g.h .== 4])))")
        end
        println(io, "spread: L $(r2(minimum(Ls)))–$(r2(maximum(Ls))); ratio h=4 $(r2(minimum(R4)))–$(r2(maximum(R4)))")
    end
    println(io, "\n## Wall time per season (s): fit / forecast (mean over d and seasons)")
    for f in ("rnn_gp_time", "rnn_rnn_time", "rnn_robust_time")
        p = joinpath(RESULTS, "$f.csv")
        isfile(p) || continue
        t = CSV.read(p, DataFrame)
        for g in groupby(t, :arm)
            println(io, "$(g.arm[1]): $(r2(mean(g.t_fit))) / $(r2(mean(g.t_fc)))", any(g.iters .> 0) ? "; iterations chosen $(join(g.iters, ","))" : "")
        end
    end
    fm = CSV.read(joinpath(RESULTS, "peak_s3_fits.csv"), DataFrame)
    println(io, "M0 (from peak_s3_fits): fit $(r2(mean(fm.t_fit[fm.arm .== "M0"]))) s; forecasts 1–5 s per season (logs)")
end

if abspath(PROGRAM_FILE) == @__FILE__
    stage = ARGS[1]
    N = length(ARGS) > 1 ? parse(Int, ARGS[2]) : 300
    ds = length(ARGS) > 2 ? Tuple(parse.(Int, ARGS[3:end])) : DS
    seasons = get(ENV, "SEASONS", "") == "" ? VALID : String.(split(ENV["SEASONS"], ","))
    tag = get(ENV, "TAG", "")
    if stage == "gp"
        res, tim = run_gp(; N, ds, seasons)
    elseif stage == "rnn"
        res, tim = run_rnn(; N, ds, seasons)
    elseif stage == "robust"
        res, tim = run_rnn(; N, ds = (6,), seasons, variants = [("RNN_h16", 16, 0), ("RNN_h64", 64, 0), ("RNN_s1", 32, 1), ("RNN_s2", 32, 2)])
    end
    if stage != "report"
        CSV.write(joinpath(RESULTS, "$(OUT[stage])$(tag).csv"), res)
        CSV.write(joinpath(RESULTS, "$(OUT[stage])_time$(tag).csv"), tim)
    end
    if stage == "report"
        report()
        open(io -> report(; io), joinpath(RESULTS, "rnn_summary.txt"), "w")
    end
end
