# Stage 2, first real embedding: stochastic Lorenz observed through x(t) only.
#
#   dX = f_Lorenz(X) dt + s dW   (σ = 10, ρ = 28, β = 8/3), sampled every Δt = 0.05
#   y = x(t) (+ optional iid observation noise), emb = Embedding(y, 8, 2; PCA to 90%)
#   time-reversal split on emb.z, U by route (b), ψ with U's lengthscales (should be ≈ 0)
#
# No exact answer exists in the embedding coordinates, so this stage reports diagnostics:
# flux/landscape shares of the drift, leftover curl, lag-1 residual autocorrelation (the
# non-Markov check), |∇ψ̂| (no season, so ≈ 0), and stability of Û across fits.
# Fits are cached in results/lorenz_<tag>.jls for figures_lorenz.jl.
#
# Run: julia --project=experiments/quasipotential experiments/quasipotential/stage2_lorenz.jl

include(joinpath(@__DIR__, "stage1d.jl"))      # fields_at, gradgp, stage1 helpers
using Serialization

const LZ = (σ = 10.0, ρ = 28.0, β = 8 / 3)
lorenz(X) = [LZ.σ * (X[2] - X[1]), X[1] * (LZ.ρ - X[3]) - X[2], X[1] * X[2] - LZ.β * X[3]]

function simulate_lorenz(Δt, n; rng, s = 1.0, burn = 50.0)
    f(X, p, t) = lorenz(X)
    g(X, p, t) = fill(s, 3)
    prob = SDEProblem(f, g, [1.0, 1.0, 20.0], (0.0, burn + (n - 1) * Δt))
    sol = solve(prob, EM(); dt = Δt / 100, saveat = burn .+ (0:(n - 1)) .* Δt,
        seed = rand(rng, UInt64))
    return reduce(hcat, sol.u)                 # 3 × n
end

const D_EMB, TAU_EMB, DT = 8, 2, 0.05

function run_lorenz(tag; seed, noise, obs_noise = 0.0, n = 1000, n_sub = 400, d = D_EMB, τ = TAU_EMB,
        chord = false, Δt = DT)
    rng = Xoshiro(seed)
    X = simulate_lorenz(Δt, n + (d - 1) * τ; rng)
    x = X[1, :] .+ obs_noise * std(X[1, :]) .* randn(rng, size(X, 2))
    emb = Embedding(x, d, τ; reduce_delay = PCAReducer(pratio = 0.9))
    Z = Matrix(emb.z)'                         # m̃ × n
    m = size(Z, 1)
    Xs = X[:, (end - size(Z, 2) + 1):end]      # true state aligned with z (window end)

    fwd = row_gps(Propagator(ColVecs(Z); prop_mode = DeltaMode(), Δt = 1, noise))
    bwd = row_gps(Propagator(ColVecs(reverse(Z; dims = 2)); prop_mode = DeltaMode(), Δt = 1, noise))

    idx = sort(randperm(rng, size(Z, 2) - 1)[1:n_sub])
    P = collect(eachcol(Z[:, idx]))
    T = fields_at_m(fwd, bwd, P, Δt)
    if chord
        # Remove the chord (curvature) bias of the even part: (Δt/2)(μ·∇)μ, with μ the
        # forward drift GP mean and its Jacobian by AD
        T = (; T..., even = [e - (Δt / 2) .* (jacobian(z -> drift(fwd, z, Δt), AutoZygote(), z) * drift(fwd, z, Δt))
                             for (e, z) in zip(T.even, P)])
    end
    gpU = fit_gradgp(Z[:, idx], reduce(hcat, [-e ./ mean(d) for (e, d) in zip(T.even, T.D̂)]))
    gpψ = fit_gradgp(Z[:, idx], reduce(hcat, T.flux); fixed_l = gpU.l)

    # Diagnostics at the data points
    μ̂ = [drift(fwd, z, Δt) for z in P]
    share(v) = mean(sum(abs2, x) for x in v) / mean(sum(abs2, x) for x in μ̂)
    Gb = reduce(hcat, [-e ./ mean(d) for (e, d) in zip(T.even, T.D̂)])
    curl = sqrt(sum(abs2, Gb - reduce(hcat, [gp_predict_grad(gpU, z) for z in P])) / sum(abs2, Gb))
    ψrel = sqrt(mean(sum(abs2, gp_predict_grad(gpψ, z)) for z in P) / mean(sum(abs2, f) for f in T.flux))
    # Lag-1 autocorrelation of the one-step residuals, per row, over the whole series
    R = reduce(hcat, [Z[:, t + 1] - Z[:, t] - Δt .* drift(fwd, Z[:, t], Δt) for t in 1:(size(Z, 2) - 1)])
    acf1 = [cor(R[i, 1:(end - 1)], R[i, 2:end]) for i in 1:m]
    # Memory check: variance of a sum of k residuals over k × the one-step variance (1 if white)
    k = 14
    Rk = reduce(hcat, [sum(R[:, t:(t + k - 1)]; dims = 2) for t in 1:(size(R, 2) - k + 1)])
    var_ratio = [var(Rk[i, :]) / (k * var(R[i, :])) for i in 1:m]
    Û = [gp_predict(gpU, z) + log(mean(d)) for (z, d) in
         zip(eachcol(Z), (mean([(diffusion(f, z, Δt) + diffusion(b, z, Δt)) / 2 for (f, b) in zip(fwd, bwd)]) for z in eachcol(Z)))]

    serialize(joinpath(@__DIR__, "results", "lorenz_$tag.jls"),
        (; Z, Xs, x, Û, gpU, gpψ, flux_pts = P, flux = T.flux, even = T.even, m))
    return (; tag, seed, noise = string(nameof(typeof(noise))), obs_noise, m,
        flux_share = share(T.flux), even_share = share(T.even), curl,
        ψ_rel = ψrel, acf1 = round.(acf1; digits = 2), var_ratio14 = round.(var_ratio; digits = 2),
        U_sd = std(Û), d = d, τ = τ, Δt = Δt, l_U = round.(gpU.l; digits = 2))
end

# Reversal fields for all m̃ rows (fields_at in stage1d.jl assumes 2 noisy rows)
function fields_at_m(fwd, bwd, pts, Δt)
    μ̂ = [drift(fwd, x, Δt) for x in pts]
    μ̄ = [drift(bwd, x, Δt) for x in pts]
    D̂ = [[(diffusion(f, x, Δt) + diffusion(b, x, Δt)) / 2 for (f, b) in zip(fwd, bwd)] for x in pts]
    return (; even = [(f + b) / 2 for (f, b) in zip(μ̂, μ̄)], flux = [(f - b) / 2 for (f, b) in zip(μ̂, μ̄)], D̂)
end

if abspath(PROGRAM_FILE) == @__FILE__
    runs = [("het_s1", (seed = 1, noise = ImprovedMLHGP())),
        ("het_s2", (seed = 2, noise = ImprovedMLHGP())),
        ("hom_s1", (seed = 1, noise = Homoscedastic())),
        ("het_s1_obs", (seed = 1, noise = ImprovedMLHGP(), obs_noise = 0.15)),
        ("het_s1_d4t1", (seed = 1, noise = ImprovedMLHGP(), d = 4, τ = 1)),
        ("het_s1_d8t2", (seed = 1, noise = ImprovedMLHGP())),          # baseline rerun with new metrics
        ("het_s1_chord", (seed = 1, noise = ImprovedMLHGP(), chord = true)),
        ("het_s1_fine_chord", (seed = 1, noise = ImprovedMLHGP(), chord = true, Δt = 0.01, τ = 10)),
        ("het_s1_fine", (seed = 1, noise = ImprovedMLHGP(), Δt = 0.01, τ = 10))]
    which = isempty(ARGS) ? eachindex(runs) : parse.(Int, ARGS)
    results = []
    for k in which
        tag, kw = runs[k]
        r = run_lorenz(tag; kw...)
        push!(results, r)
        println(r)
        flush(stdout)
    end
    out = isempty(ARGS) ? "stage2_lorenz.tsv" : "stage2_lorenz_runs_$(join(which, '_')).tsv"
    open(joinpath(@__DIR__, "results", out), "w") do io
        println(io, join(keys(first(results)), '\t'))
        for r in results
            println(io, join((v isa AbstractFloat ? round(v; sigdigits = 3) : v for v in r), '\t'))
        end
    end
end
