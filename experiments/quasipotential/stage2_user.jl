# Stage 2 on the user's SIRS simulation (user_sirs.jl): deterministic SIRS ODE driven by a
# smooth GP shock on R₀(t), plus iid observation noise on log y. Same analysis as
# stage2_sirs.jl, applied to Y = [log y; cos(2π(w − 1)/52)] as in the user's pipeline.
#
#   R1 user_d2      10 seasons, observation noise 0.05, d = 2 for log y (the user's setup)
#   R2 user_d6      10 seasons, observation noise 0.05, d = 6
#   R3 user_d2_clean 10 seasons, no observation noise, d = 2
#   R4 user_d2_30   30 seasons, observation noise 0.05, d = 2
#
# Caches results/sirs_<tag>.jls in the format figures_sirs.jl reads.
#
# Run: julia --project=experiments/quasipotential experiments/quasipotential/stage2_user.jl [k ...]

include(joinpath(@__DIR__, "stage1d.jl"))
include(joinpath(@__DIR__, "user_sirs.jl"))
using Serialization

function run_user(tag; seasons = 10, obs_noise = 0.05, d_y = 2, d_c = 2, noise = ImprovedMLHGP(),
        n_sub = 400, seed = 1, clock = true)
    sim = run_sim(get_model(; n_seasons = seasons + 10))
    data = get_data(sim; noise = obs_noise)
    θ = (data.w .- 1) ./ 52
    # Without the clock, the week is used only to report results, never as an input
    Y = clock ? vcat(log.(data.y)', cos.(2π .* θ)') : reshape(log.(data.y), 1, :)
    emb = clock ?
          Embedding(ColVecs(Y), [d_y, d_c]; delay = [1, 2],
        reduce_delay = [1 => PCAReducer(pratio = 0.9), 2 => PCAReducer(n_components = 2)]) :
          Embedding(ColVecs(Y), d_y; reduce_delay = PCAReducer(pratio = 0.9))
    Z = Matrix(emb.z)'
    keep = (size(Y, 2) - size(Z, 2) + 1):size(Y, 2)
    tk, yk = data.t[keep], data.y[keep]
    week = round.(Int, data.w[keep]) .- 1                       # 0 = trough of R₀
    season = fld.(round.(Int, tk), 52)
    clock_rows = clock ? [i for i in axes(Z, 1) if max(abs(cor(Z[i, :], cos.(2π .* θ[keep]))),
                                                       abs(cor(Z[i, :], sin.(2π .* θ[keep])))) > 0.9] : Int[]
    # How much of the season's phase z carries: R² of a linear fit of (cos θ, sin θ) on z
    Φ = hcat(ones(size(Z, 2)), Z')
    phase_R2 = map((cos, sin)) do f
        c = f.(2π .* θ[keep])
        1 - sum(abs2, c - Φ * (Φ \ c)) / sum(abs2, c .- mean(c))
    end
    epi = setdiff(axes(Z, 1), clock_rows)
    Δt = 1.0
    rng = Xoshiro(seed)

    t_fit = @elapsed begin
        fwd = row_gps(Propagator(ColVecs(Z); prop_mode = DeltaMode(), Δt = 1, noise))
        bwd = row_gps(Propagator(ColVecs(reverse(Z; dims = 2)); prop_mode = DeltaMode(), Δt = 1, noise))
    end
    idx = sort(randperm(rng, size(Z, 2) - 2)[1:min(n_sub, size(Z, 2) - 2)] .+ 1)
    P = [Z[:, k] for k in idx]
    μf = [drift_corrected(fwd, z, Δt) for z in P]
    μb = [drift_corrected(bwd, z, Δt) for z in P]
    flux = [(a - b) / 2 for (a, b) in zip(μf, μb)]
    even = [(a + b) / 2 for (a, b) in zip(μf, μb)]
    dhat(z) = mean((diffusion(fwd[i], z, Δt) + diffusion(bwd[i], z, Δt)) / 2 for i in epi)
    d̂ = [dhat(z) for z in P]
    G = reduce(hcat, [-e[epi] ./ d for (e, d) in zip(even, d̂)])
    gpU = fit_gradgp(Z[:, idx], G; dims = epi, noise_scale = median(d̂) ./ d̂)
    gpψ = fit_gradgp(Z[:, idx], reduce(hcat, [f[epi] for f in flux]); dims = epi, fixed_l = gpU.l)
    ∇ψ = [gp_predict_grad(gpψ, z) for z in P]
    pull = [e[epi] for e in even]
    circ = [f[epi] - g for (f, g) in zip(flux, ∇ψ)]
    curl = sqrt(sum(abs2, G - reduce(hcat, [gp_predict_grad(gpU, z) for z in P])) / sum(abs2, G))

    clock_flux, clock_even = NaN, NaN
    if clock
        vel = [(Z[clock_rows, k + 1] - Z[clock_rows, k - 1]) / 2 for k in idx]
        clock_flux = relerr([f[clock_rows] for f in flux], vel)
        clock_even = sqrt(mean(sum(abs2, e[clock_rows]) for e in even) / mean(sum(abs2, v) for v in vel))
    end

    Rr = reduce(hcat, [Z[:, t + 1] - Z[:, t] - drift(fwd, Z[:, t], Δt) for t in 1:(size(Z, 2) - 1)])
    acf1 = [cor(Rr[i, 1:(end - 1)], Rr[i, 2:end]) for i in epi]
    kk = 6
    Rk = reduce(hcat, [sum(Rr[:, t:(t + kk - 1)]; dims = 2) for t in 1:(size(Rr, 2) - kk + 1)])
    var_ratio = [var(Rk[i, :]) / (kk * var(Rr[i, :])) for i in epi]

    Ueff = [gp_predict(gpU, z) for z in eachcol(Z)]
    logd = [log(dhat(z)) for z in eachcol(Z)]
    Û = Ueff .+ logd
    within(v) = (u = copy(v); for w in 0:51
        k = week .== w
        any(k) && (u[k] .-= mean(v[k]))
    end; u)
    Ûw = within(Û)
    full = [s for s in unique(season) if count(==(s), season) ≥ 48]
    anomaly = [mean(Ûw[season .== s]) for s in full]
    attack = [sum(yk[season .== s]) for s in full]
    size_cor = length(full) > 3 ? cor(anomaly, log.(attack)) : NaN

    blocks = 0:4:48
    serialize(joinpath(@__DIR__, "results", "sirs_$tag.jls"),
        (; Z, tk, yk, week, season, epi, clock_rows, Û, Ûw, gpU, gpψ, idx, flux, even, ∇ψ,
            pull, circ, shares = [], blocks, attack, anomaly, full))
    return (; tag, seasons, obs_noise, d_y, clock, m_epi = length(epi), phase_R2 = round.(phase_R2; digits = 2),
        t_fit, clock_flux, clock_even,
        curl, U_sd_within_week = std(Ûw), sd_Ueff = std(within(Ueff)), sd_logd = std(within(logd)),
        size_cor, acf1 = round.(acf1; digits = 2), var_ratio = round.(var_ratio; digits = 2),
        l_U = round.(gpU.l; digits = 2))
end

if abspath(PROGRAM_FILE) == @__FILE__
    runs = [("user_d2", (;)), ("user_d6", (d_y = 6,)), ("user_d2_clean", (obs_noise = 0.0,)),
        ("user_d2_30", (seasons = 30,)),
        ("user_noclock_d6", (d_y = 6, clock = false)), ("user_noclock_d12", (d_y = 12, clock = false)),
        ("user_d6_ref", (d_y = 6,))]          # rerun of R2 for its phase R²
    which = isempty(ARGS) ? eachindex(runs) : parse.(Int, ARGS)
    results = []
    for k in which
        tag, kw = runs[k]
        res = run_user(tag; kw...)
        push!(results, res)
        println(res)
        flush(stdout)
    end
    out = isempty(ARGS) ? "stage2_user.tsv" : "stage2_user_runs_$(join(which, '_')).tsv"
    open(joinpath(@__DIR__, "results", out), "w") do io
        println(io, join(keys(first(results)), '\t'))
        for r in results
            println(io, join((v isa AbstractFloat ? round(v; sigdigits = 3) : v for v in r), '\t'))
        end
    end
end
