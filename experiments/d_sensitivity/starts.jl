# Deterministic start set {l = 1, l = 0.3}, value-mode signal GP at d = 2 (PCA), 2025 then 2023.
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
    starts = [(σ = 1, l = 1, ϵ = 0.1), (σ = 1, l = 0.3, ϵ = 0.1)]
    for year in (2025, 2023)
        g = gpleaf(fit_dyn(data, year, 2; reduce_delay = PCAReducer(pratio = 0.9)), :value, :signal)
        best = -Inf
        for s in (Inf, 2.0)
            r = [fit_prior(g.X, g.y, θ0, s) for θ0 in starts]
            println("$year s = $s: ", join(["l0 = $(θ0.l): l = $(round.(x.l; sigdigits = 3)), lml = $(round(x.lml; digits = 2))" for (θ0, x) in zip(starts, r)], "; "))
            flush(stdout)
            isinf(s) && (best = r[2].lml - r[1].lml)
        end
        # Stop check: in 2025 the short start must reach the better optimum (≈ 397.5, +4.8)
        if year == 2025 && best < 4.0
            println("STOP: short start does not reach the better optimum in 2025"); return
        end
    end
end

main()
