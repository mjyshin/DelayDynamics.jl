# Stage 1 follow-up: why is the KDE score error 44–70%? No GP fits here.
#
# Compares, on the same systems: Scott's rule vs a leave-one-out (LOO) likelihood bandwidth;
# the autocorrelated series vs independent samples of the same size; and all held-out points
# vs only those inside the true 95% density region.
#
# Run: julia --project=experiments/quasipotential experiments/quasipotential/stage1_score.jl

include(joinpath(@__DIR__, "stage1.jl"))   # systems, simulate, kde_score, relerr

# LOO log-likelihood of an isotropic-in-whitened-space bandwidth H = c²·Σ̂
function loo_loglik(Z, c)
    m, n = size(Z)
    H = Symmetric(c^2 * cov(Z; dims = 2))
    Hinv = inv(H)
    lognorm = -0.5 * (m * log(2π) + logdet(H))
    total = 0.0
    for i in 1:n
        logk = [-0.5 * dot(Z[:, i] - Z[:, j], Hinv * (Z[:, i] - Z[:, j])) for j in 1:n if j != i]
        mx = maximum(logk)
        total += lognorm + mx + log(sum(exp.(logk .- mx)) / (n - 1))
    end
    return total
end

loo_bandwidth(Z; grid = exp.(range(log(0.05), log(1.5), length = 40))) =
    grid[argmax([loo_loglik(Z, c) for c in grid])]

scott(Z) = size(Z, 2)^(-1 / (size(Z, 1) + 4))

score_err(Z, c, pts, sys) = relerr([kde_score(Z, Symmetric(c^2 * cov(Z; dims = 2)), z) for z in pts],
    [sys.score(z) for z in pts])

# Independent stationary samples: thin a long run far beyond the correlation time
iid(sys, n; rng) = simulate(sys, 5.0, n; rng)

function trim_mask(sys, pts; q = 0.95)
    logρ = [log_density(sys, z) for z in pts]
    return logρ .≥ quantile(logρ, 1 - q)
end

# Unnormalized true log density
log_density(sys, z) = sys.name == "rotating OU" ? -sum(abs2, z) / (2sys.D) :
                      (sum(abs2, z) / 2 - sum(abs2, z)^2 / 4) / sys.D   # μ = 1

rng2 = Xoshiro(7)
for sys in (rotating_ou(), stuart_landau()), Δt in (0.12, 0.3)
    Z = simulate(sys, Δt, 500; rng = rng2)
    Zi = iid(sys, 500; rng = rng2)
    pts = collect(eachcol(iid(sys, 500; rng = rng2)))
    keep = trim_mask(sys, pts)
    cs, cl = scott(Z), loo_bandwidth(Z)
    csi, cli = scott(Zi), loo_bandwidth(Zi)
    println((; system = sys.name, Δt,
        c_scott = round(cs; digits = 3), c_loo = round(cl; digits = 3),
        series_scott = round(score_err(Z, cs, pts, sys); digits = 2),
        series_loo = round(score_err(Z, cl, pts, sys); digits = 2),
        series_loo_trim = round(score_err(Z, cl, pts[keep], sys); digits = 2),
        iid_scott = round(score_err(Zi, csi, pts, sys); digits = 2),
        iid_loo = round(score_err(Zi, cli, pts, sys); digits = 2),
        iid_loo_trim = round(score_err(Zi, cli, pts[keep], sys); digits = 2)))
    flush(stdout)
end
