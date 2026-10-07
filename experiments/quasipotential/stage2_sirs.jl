# Stage 2: synthetic seasonally forced SIRS (sirs.jl), observed as log incidence plus the
# season clock, at flu sampling (weekly, 52 per season).
#
#   Y = [log y_t; cos(2πθ_t)],  θ_t = t/52
#   emb = Embedding(Y, [6, 4]; delay = [1, 2],
#             reduce_delay = [1 => PCA to 90%, 2 => PCA to 2 rows (cos-like, sin-like)])
#   forward and reversed propagators on all rows, each drift chord-corrected
#   flux = (μ_f − μ_b)/2, even = (μ_f + μ_b)/2
#   U(z̃ | θ) by route (b) along the epidemic rows; ψ with U's lengthscales
#
# Reported: shares of landscape pull / seasonal transport / circulation by week of the season
# (week 0 = summer trough), clock-plane checks, memory diagnostics, and whether atypical
# seasons sit higher on the landscape. Fits cached in results/sirs_<tag>.jls.
#
# Run: julia --project=experiments/quasipotential experiments/quasipotential/stage2_sirs.jl [k ...]

include(joinpath(@__DIR__, "stage1d.jl"))
include(joinpath(@__DIR__, "sirs.jl"))
using Serialization

const D_Y, D_C = 6, 4

function run_sirs(tag; seed, seasons, noise = ImprovedMLHGP(), n_sub = 400)
    rng = Xoshiro(seed)
    r = simulate_sirs(SIRS(), 52 * seasons + max(D_Y, D_C) - 1; rng)
    θ = r.t ./ 52
    Y = vcat(log.(r.y)', cos.(2π .* θ)')
    emb = Embedding(ColVecs(Y), [D_Y, D_C]; delay = [1, 2],
        reduce_delay = [1 => PCAReducer(pratio = 0.9), 2 => PCAReducer(n_components = 2)])
    Z = Matrix(emb.z)'
    keep = (size(Y, 2) - size(Z, 2) + 1):size(Y, 2)            # time points with a full window
    tk, yk = r.t[keep], r.y[keep]
    week = mod.(round.(Int, tk) .- 26, 52)                     # week of season, 0 = summer trough
    season = fld.(round.(Int, tk) .- 26, 52)                  # seasons run trough to trough
    clock_rows = [i for i in axes(Z, 1) if max(abs(cor(Z[i, :], cos.(2π .* tk ./ 52))),
                                               abs(cor(Z[i, :], sin.(2π .* tk ./ 52)))) > 0.9]
    epi = setdiff(axes(Z, 1), clock_rows)
    Δt = 1.0

    t_fit = @elapsed begin
        fwd = row_gps(Propagator(ColVecs(Z); prop_mode = DeltaMode(), Δt = 1, noise))
        bwd = row_gps(Propagator(ColVecs(reverse(Z; dims = 2)); prop_mode = DeltaMode(), Δt = 1, noise))
    end

    idx = sort(randperm(rng, size(Z, 2) - 2)[1:min(n_sub, size(Z, 2) - 2)] .+ 1)   # interior points
    P = [Z[:, k] for k in idx]
    μf = [drift_corrected(fwd, z, Δt) for z in P]
    μb = [drift_corrected(bwd, z, Δt) for z in P]
    flux = [(a - b) / 2 for (a, b) in zip(μf, μb)]
    even = [(a + b) / 2 for (a, b) in zip(μf, μb)]
    dhat(z) = mean((diffusion(fwd[i], z, Δt) + diffusion(bwd[i], z, Δt)) / 2 for i in epi)
    d̂ = [dhat(z) for z in P]

    # Slope error ∝ 1/√d̂ (drift error ∝ √d̂, divided by d̂): noise variance ∝ 1/d̂
    gpU = fit_gradgp(Z[:, idx], reduce(hcat, [-e[epi] ./ d for (e, d) in zip(even, d̂)]); dims = epi,
        noise_scale = median(d̂) ./ d̂)
    G = reduce(hcat, [-e[epi] ./ d for (e, d) in zip(even, d̂)])
    gnorm = [sqrt(sum(abs2, c)) for c in eachcol(G)]
    println("  d̂ quantiles (0, 5, 50, 95, 100%): ", round.(quantile(d̂, [0, 0.05, 0.5, 0.95, 1]); sigdigits = 3),
        "\n  |G| quantiles: ", round.(quantile(gnorm, [0, 0.05, 0.5, 0.95, 1]); sigdigits = 3),
        "\n  gpU: σ = $(round(gpU.σ; sigdigits = 3)), noise = $(round(gpU.noise; sigdigits = 3)), l = $(round.(gpU.l; sigdigits = 3))")
    gpψ = fit_gradgp(Z[:, idx], reduce(hcat, [f[epi] for f in flux]); dims = epi, fixed_l = gpU.l)
    ∇ψ = [gp_predict_grad(gpψ, z) for z in P]
    pull = [e[epi] for e in even]
    circ = [f[epi] - g for (f, g) in zip(flux, ∇ψ)]

    # Shares by 4-week block of the season
    wk = week[idx]
    blocks = 0:4:48
    shares = map(blocks) do b
        k = findall(w -> b ≤ w < b + 4, wk)
        e = [mean(sum(abs2, v) for v in x[k]) for x in (pull, ∇ψ, circ)]
        e ./ sum(e)
    end
    overall = let e = [mean(sum(abs2, v) for v in x) for x in (pull, ∇ψ, circ)]
        e ./ sum(e)
    end

    # Clock plane: flux vs its velocity, even part and noise relative to the epidemic rows
    vel = [(Z[clock_rows, k + 1] - Z[clock_rows, k - 1]) / 2 for k in idx]
    clock_flux = relerr([f[clock_rows] for f in flux], vel)
    clock_even = sqrt(mean(sum(abs2, e[clock_rows]) for e in even) / mean(sum(abs2, v) for v in vel))
    clock_D = mean(mean(diffusion(fwd[i], z, Δt) for i in clock_rows) for z in P) / mean(d̂)

    # Memory on the epidemic rows (raw one-step residuals over the whole series)
    Rr = reduce(hcat, [Z[:, t + 1] - Z[:, t] - drift(fwd, Z[:, t], Δt) for t in 1:(size(Z, 2) - 1)])
    acf1 = [cor(Rr[i, 1:(end - 1)], Rr[i, 2:end]) for i in epi]
    kk = D_Y
    Rk = reduce(hcat, [sum(Rr[:, t:(t + kk - 1)]; dims = 2) for t in 1:(size(Rr, 2) - kk + 1)])
    var_ratio = [var(Rk[i, :]) / (kk * var(Rr[i, :])) for i in epi]

    # Û at every point, with its own zero per week of the season
    Ueff = [gp_predict(gpU, z) for z in eachcol(Z)]
    logd = [log(dhat(z)) for z in eachcol(Z)]
    Û = Ueff .+ logd
    within(v) = (u = copy(v); for w in 0:51
        k = week .== w
        any(k) && (u[k] .-= mean(v[k]))
    end; u)
    Ûw = within(Û)
    sd_within = std(Ûw)
    sd_Ueff, sd_logd = std(within(Ueff)), std(within(logd))
    # Atypical seasons: mean Û anomaly over a season vs its attack (incidence summed)
    seas = unique(season)
    full = [s for s in seas if count(==(s), season) ≥ 48]
    anomaly = [mean(Ûw[season .== s]) for s in full]
    attack = [sum(yk[season .== s]) for s in full]
    dev = abs.(log.(attack) .- median(log.(attack)))
    atypical_cor = length(full) > 3 ? cor(anomaly, dev) : NaN
    size_cor = length(full) > 3 ? cor(anomaly, log.(attack)) : NaN        # signed: big vs small

    serialize(joinpath(@__DIR__, "results", "sirs_$tag.jls"),
        (; Z, tk, yk, week, season, epi, clock_rows, Û, Ûw, gpU, gpψ, idx, flux, even, ∇ψ,
            pull, circ, shares, blocks, attack, anomaly, full))
    return (; tag, seed, seasons, m_epi = length(epi), t_fit,
        share_pull = overall[1], share_transport = overall[2], share_circ = overall[3],
        clock_flux, clock_even, clock_D, curl = sqrt(sum(abs2, reduce(hcat, [-e[epi] ./ d for (e, d) in zip(even, d̂)]) -
                                                         reduce(hcat, [gp_predict_grad(gpU, z) for z in P])) /
                                                     sum(abs2, reduce(hcat, [-e[epi] ./ d for (e, d) in zip(even, d̂)]))),
        U_sd_within_week = sd_within, sd_Ueff, sd_logd, atypical_cor, size_cor,
        acf1 = round.(acf1; digits = 2), var_ratio = round.(var_ratio; digits = 2),
        l_U = round.(gpU.l; digits = 2))
end

if abspath(PROGRAM_FILE) == @__FILE__
    runs = [("s1_13", (seed = 1, seasons = 13)), ("s2_13", (seed = 2, seasons = 13)),
        ("s1_26", (seed = 1, seasons = 26)), ("s2_26", (seed = 2, seasons = 26))]
    which = isempty(ARGS) ? eachindex(runs) : parse.(Int, ARGS)
    results = []
    for k in which
        tag, kw = runs[k]
        res = run_sirs(tag; kw...)
        push!(results, res)
        println(res)
        flush(stdout)
    end
    out = isempty(ARGS) ? "stage2_sirs.tsv" : "stage2_sirs_runs_$(join(which, '_')).tsv"
    open(joinpath(@__DIR__, "results", out), "w") do io
        println(io, join(keys(first(results)), '\t'))
        for r in results
            println(io, join((v isa AbstractFloat ? round(v; sigdigits = 3) : v for v in r), '\t'))
        end
    end
end
