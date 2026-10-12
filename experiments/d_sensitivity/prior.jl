# Log-lengthscale prior test: 2025, PCA, d = 2, value-mode signal GP only. Two starts that
# reach different optima without a prior (h3: start 0 → lml 392.73, start 1 → 397.52). Penalty
# Σ (log lᵢ)² / (2s²) on standardized inputs (log-normal prior, median 1).
# Stop checks: (1) s = Inf must reproduce the two h3 optima; else stop. (2) For each s, the
# prior removes the switch if both starts end at the same lengthscales (max |Δ log l| < 0.1).
# Run: julia --project=experiments/d_sensitivity experiments/d_sensitivity/prior.jl

include(joinpath(@__DIR__, "common.jl"))

gpleaf(dyn, part, role) = getfield(getfield(dyn.propagator, part).propagator.gps_independent[1], role)

function fit_prior(X::AbstractMatrix{T}, y, θ0, s; kernel = Matern52Kernel()) where {T}
    P, n = size(X)
    Xc = ColVecs(X)
    ỹ = (y .- mean(y)) ./ std(y)
    l0 = θ0.l isa Real ? fill(T(θ0.l), P) : T.(θ0.l)
    θi = (σ = positive(T(θ0.σ)), l = positive(l0), ϵ = positive(T(θ0.ϵ)), m = fixed(zero(T)))
    δ = T(1.0e-9)
    pen(θ) = isinf(s) ? zero(T) : sum(abs2, log.(θ.l)) / (2 * T(s)^2)
    θ, res = HGP.optimize_loss(θ -> HGP.loss(kernel, θ, Xc, ỹ, δ) + pen(θ), θi;
        iterations = 1000, g_tol = HGP.default_g_tol(n))
    return (l = θ.l, lml = -HGP.loss(kernel, θ, Xc, ỹ, δ), iters = Optim.iterations(res))
end

function main()
    BLAS.set_num_threads(1)
    data = flu_data()
    g = gpleaf(fit_dyn(data, 2025, 2; reduce_delay = PCAReducer(pratio = 0.9)), :value, :signal)
    starts = [(σ = 1, l = 1, ϵ = 0.1); random_starts(8)[1:1]]
    for s in (Inf, 2.0, 1.0)
        r = [fit_prior(g.X, g.y, θ0, s) for θ0 in starts]
        same = maximum(abs.(log.(r[1].l) .- log.(r[2].l))) < 0.1
        println("s = $s: ", join(["start $(i - 1): l = $(round.(x.l; sigdigits = 3)), lml = $(round(x.lml; digits = 2)), iters = $(x.iters)" for (i, x) in enumerate(r)], "; "), "; same optimum: $same")
        flush(stdout)
        if isinf(s) && !(isapprox(r[1].lml, 392.73; atol = 0.3) && isapprox(r[2].lml, 397.52; atol = 0.3))
            println("STOP: s = Inf does not reproduce the h3 optima"); return
        end
    end
end

main()
