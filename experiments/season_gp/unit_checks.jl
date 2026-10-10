# Step 2 unit checks on a small synthetic case (no flu data):
#   1. the M0 fit here matches the package's `fit(AbstractHomoscedasticGP, …)` (same kernel)
#   2. M2 with σ_g → 0 reproduces M0: posterior mean, f variance, and rollout (same RNG;
#      the 1e-9 jitter on each g draw leaves differences of order √1e-9)
#   3. the sequential per-step g draw (`g_step`) matches the joint posterior draw in
#      distribution along a fixed path (mean and covariance, Monte Carlo)
#   4. recovery: data with a persistent η(t) give σ_g > 0 and l_t near the truth
#
# Run: julia --project=experiments/season_gp experiments/season_gp/unit_checks.jl

include(joinpath(@__DIR__, "common.jl"))

# Toy series: inputs x_t ∈ ℝ² (smooth random walk), t = 1..n; Δ = f(x) + η(t) + noise
function toy(; n = 200, ση = 0.0, lη = 6.0, ϵ = 0.1, seed = 3)
    rng = Xoshiro(seed)
    x = cumsum(0.3 .* randn(rng, 2, n); dims = 2)
    x .= sin.(x)
    t = collect(1.0:n)
    η = ση > 0 ? rand(rng, GP(ση^2 * with_lengthscale(Matern52Kernel(), lη))(t, 1.0e-9)) : zeros(n)
    Δ = sin.(2 .* x[1, :]) .+ 0.5 .* cos.(3 .* x[2, :]) .+ η .+ ϵ .* randn(rng, n)
    return vcat(x, t'), Δ
end

function check1()
    X, Δ = toy()
    f0 = fit_arm(:M0, X, Δ)
    pk = DelayDynamics.fit(AbstractHomoscedasticGP, ColVecs(X[1:2, :]), Δ; kernel = Matern52Kernel())
    s = f0.sΔ
    ours = (σ = f0.θ.σ * s, l = f0.θ.l, ϵ = f0.θ.ϵ * s)
    println("1. M0 here:   ", map(x -> round.(x; sigdigits = 4), ours))
    println("   package:   ", map(x -> round.(x; sigdigits = 4), (σ = pk.θ.σ, l = pk.θ.l, ϵ = pk.θ.ϵ)))
    rel = maximum(abs, vcat(ours.σ / pk.θ.σ - 1, ours.l ./ pk.θ.l .- 1, ours.ϵ / pk.θ.ϵ - 1))
    println("   max relative difference: ", round(rel; sigdigits = 2))
    return rel < 1.0e-2
end

function check2()
    X, Δ = toy()
    f0 = fit_arm(:M0, X, Δ)
    f2 = fit_arm(:M2, X, Δ; fixed_θ = (f0.θ..., σ_g = 1.0e-6, l_t = 10.0))
    xs = ColVecs(X[:, 1:20])
    dμ = maximum(abs, mean(f0.post, xs) .- mean(f2.postf, xs))
    dv = maximum(abs, var(f0.post, xs) .- var(f2.postf, xs))
    # g contribution at σ_g = 1e-6 through the sequential sampler
    gp0 = posterior(gprior(f2)(ColVecs(X[:, 150:199]), f2.θ.ϵ^2), f2.ỹ[150:199] .- mean(f2.postf, ColVecs(X[:, 150:199])))
    rng = Xoshiro(1)
    gmax = 0.0
    for _ in 1:200
        post = gp0
        for j in 1:4
            x = vcat(X[1:2, 199 + j - 4], 199.0 + j)
            g, post = g_step(rng, post, x)
            gmax = max(gmax, abs(g))
        end
    end
    println("2. σ_g = 1e-6: max |Δμ_f| = $(round(dμ; sigdigits = 2)), max |Δσ²_f| = $(round(dv; sigdigits = 2)), max |g| = $(round(gmax; sigdigits = 2))")
    return dμ < 1.0e-6 && dv < 1.0e-6 && gmax < 1.0e-3
end

# Full rollout on flu (3 training seasons, d = 2): M2 at σ_g = 1e-6 against M0, same RNGs
function check2b()
    data = flu_data()
    n_tr = findfirst(==("2013-2014"), data.season) - 1
    inp = make_inputs(data, n_tr, 2)
    X, Δ = training_set(inp, data, 2:(n_tr - 1))
    f0 = fit_arm(:M0, X, Δ)
    f2 = fit_arm(:M2, X, Δ; fixed_θ = (f0.θ..., σ_g = 1.0e-6, l_t = 10.0))
    k = n_tr + 20
    U0 = rollout(f0, inp, data, k, 4, 300; rng_ξ = Xoshiro(1), rng_g = Xoshiro(2))
    U2 = rollout(f2, inp, data, k, 4, 300; rng_ξ = Xoshiro(1), rng_g = Xoshiro(2))
    dU = maximum(abs, U0 .- U2)
    println("2b. flu rollout, M2(σ_g = 1e-6) vs M0, 300 × 4 steps: max |Δ log y| = $(round(dU; sigdigits = 2))")
    return dU < 1.0e-3
end

function check3(; nsim = 20_000)
    X, Δ = toy(; ση = 0.3)
    f2 = fit_arm(:M2, X, Δ)
    rows = 150:199
    Xm = ColVecs(X[:, rows])
    r = f2.ỹ[rows] .- mean(f2.postf, Xm)
    gp0 = posterior(gprior(f2)(Xm, f2.θ.ϵ^2), r)
    Xf = hcat([vcat(X[1:2, 199 - 4 + j], 199.0 + j) for j in 1:4]...)
    μJ, ΣJ = AbstractGPs.mean_and_cov(gp0(ColVecs(Xf), 1.0e-9))
    rng = Xoshiro(7)
    G = zeros(4, nsim)
    for s in 1:nsim
        post = gp0
        for j in 1:4
            G[j, s], post = g_step(rng, post, Xf[:, j])
        end
    end
    μS = vec(mean(G; dims = 2))
    ΣS = cov(G; dims = 2)
    seμ = sqrt.(diag(ΣJ) ./ nsim)
    zμ = maximum(abs, (μS .- μJ) ./ seμ)
    relΣ = maximum(abs, ΣS .- ΣJ) / maximum(abs, ΣJ)
    println("3. sequential vs joint ($nsim draws): max |Δmean|/SE = $(round(zμ; digits = 2)), ",
        "max |ΔΣ| / max|Σ| = $(round(relΣ; sigdigits = 2))")
    println("   joint sd = ", round.(sqrt.(diag(ΣJ)); sigdigits = 3), ", corr(1,4) joint ",
        round(ΣJ[1, 4] / sqrt(ΣJ[1, 1] * ΣJ[4, 4]); digits = 3), " sequential ", round(cor(G[1, :], G[4, :]); digits = 3))
    return zμ < 4 && relΣ < 0.05
end

function check4()
    out = []
    for ση in (0.0, 0.3)
        X, Δ = toy(; ση, n = 300)
        f0 = fit_arm(:M0, X, Δ)
        f1 = fit_arm(:M1, X, Δ; θ0 = f0.θ)
        f2 = fit_arm(:M2, X, Δ; θ0 = f0.θ)
        println("4. ση = $ση (true lη = 6, ϵ = 0.1): sΔ = $(round(f0.sΔ; digits = 3)); ",
            "M1 σ_g·sΔ = $(round(f1.θ.σ_g * f1.sΔ; digits = 3)), l_t = $(round(f1.θ.l_t; digits = 1)), ϵ·sΔ = $(round(f1.θ.ϵ * f1.sΔ; digits = 3)); ",
            "M2 σ_g·sΔ = $(round(f2.θ.σ_g * f2.sΔ; digits = 3)), l_t = $(round(f2.θ.l_t; digits = 1)); ",
            "−log post M0/M1/M2 = $(round(f0.nlp; digits = 1))/$(round(f1.nlp; digits = 1))/$(round(f2.nlp; digits = 1))")
        push!(out, (ση, f1.θ.σ_g * f1.sΔ, f1.θ.l_t))
    end
    return out[2][2] > 0.15 && 3 < out[2][3] < 15
end

if abspath(PROGRAM_FILE) == @__FILE__
    ok = [check1(), check2(), check2b(), check3(), check4()]
    println("pass: ", ok)
end
