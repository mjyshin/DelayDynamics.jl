# Stage 1b: step bias and series length, for the time-reversal split.
#
#   Bias: fit lags Δt = [1, 2] forward and backward, then extrapolate the one-step estimates
#         μ ≈ 2μ̂₁ − μ̂₂ (and 𝐃 likewise), which removes the O(Δt) Euler bias.
#   Noise: n ∈ {250, 500, 1000}, i.e. T = nΔt grows 4×.
#
# Run: julia --project=experiments/quasipotential experiments/quasipotential/stage1b.jl

include(joinpath(@__DIR__, "stage1.jl"))   # systems, simulate, drift, diffusion, relerr

# Per-row SO GPs at lag index k (lags sorted, so k = 1 ↔ 1 step, k = 2 ↔ 2 steps)
lag_gps(prop, k) = prop.gps_independent[k].models

# Drift and diagonal diffusion at z: one-step estimates at lags 1 and 2, and their
# Richardson extrapolation 2·f₁ − f₂
function lag_estimates(prop, z, Δt)
    g1, g2 = lag_gps(prop, 1), lag_gps(prop, 2)
    μ1, μ2 = drift(g1, z, Δt), drift(g2, z, 2Δt)
    D1 = [diffusion(gp, z, Δt) for gp in g1]
    D2 = [diffusion(gp, z, 2Δt) for gp in g2]
    divD1 = div_diffusion(g1, z, Δt)
    divD2 = div_diffusion(g2, z, 2Δt)
    return (; μ1, μx = 2μ1 - μ2, D1, Dx = 2D1 - D2, divD1, divDx = 2divD1 - divD2)
end

function run_b(sys, Δt, n; n_eval = 500, rng)
    Z = simulate(sys, Δt, n; rng)
    Z_eval = simulate(sys, Δt, n_eval; rng)
    t_fit = @elapsed begin
        fwd = Propagator(ColVecs(Z); prop_mode = DeltaMode(), Δt = [1, 2])
        bwd = Propagator(ColVecs(reverse(Z; dims = 2)); prop_mode = DeltaMode(), Δt = [1, 2])
    end
    pts = collect(eachcol(Z_eval))
    F = [lag_estimates(fwd, z, Δt) for z in pts]
    B = [lag_estimates(bwd, z, Δt) for z in pts]

    J = [true_flux(sys, z) for z in pts]
    L = [sys.D * sys.score(z) for z in pts]
    flux(μf, μb) = [(f - b) / 2 for (f, b) in zip(μf, μb)]
    land(μf, μb, vf, vb) = [(f + b) / 2 - (x + y) / 2 for (f, b, x, y) in zip(μf, μb, vf, vb)]
    Derr(Ds) = sqrt(mean(abs2, reduce(vcat, Ds) .- sys.D)) / sys.D

    return (; system = sys.name, Δt, n, T = n * Δt, t_fit,
        flux_1 = relerr(flux(getfield.(F, :μ1), getfield.(B, :μ1)), J),
        flux_x = relerr(flux(getfield.(F, :μx), getfield.(B, :μx)), J),
        land_1 = relerr(land(getfield.(F, :μ1), getfield.(B, :μ1),
                getfield.(F, :divD1), getfield.(B, :divD1)), L),
        land_x = relerr(land(getfield.(F, :μx), getfield.(B, :μx),
                getfield.(F, :divDx), getfield.(B, :divDx)), L),
        D_1 = Derr(getfield.(F, :D1)), D_x = Derr(getfield.(F, :Dx)))
end

if abspath(PROGRAM_FILE) == @__FILE__
    results = []
    for seed in (1, 2), sys in (rotating_ou(), stuart_landau()), Δt in (0.12, 0.3),
        n in (250, 500, 1000)

        r = run_b(sys, Δt, n; rng = Xoshiro(1000seed + n))
        r = (; seed, r...)
        push!(results, r)
        println(r)
        flush(stdout)
    end
    open(joinpath(@__DIR__, "results", "stage1b.tsv"), "w") do io
        println(io, join(keys(first(results)), '\t'))
        for r in results
            println(io, join((v isa AbstractFloat ? round(v; sigdigits = 3) : v for v in r), '\t'))
        end
    end
end
