# Stage 1, time-reversal route: split the drift without a density estimate.
#
# A stationary diffusion run backward is a diffusion with drift (Haussmann & Pardoux 1986)
#   μ̄ = −μ + 2𝐃∇log ρ + 2∇·𝐃,
# so, with one phase delta propagator on z_t and one on the reversed series,
#   flux            J/ρ     = (μ − μ̄)/2
#   landscape term  𝐃∇log ρ = (μ + μ̄)/2 − ∇·𝐃.
#
# Run: julia --project=experiments/quasipotential experiments/quasipotential/stage1_reversal.jl

include(joinpath(@__DIR__, "stage1.jl"))   # systems, simulate, drift, diffusion, relerr

function run_reversal(sys, Δt; n = 500, n_eval = 500, rng)
    Z = simulate(sys, Δt, n; rng)
    Z_eval = simulate(sys, Δt, n_eval; rng)
    fwd = row_gps(Propagator(ColVecs(Z); prop_mode = DeltaMode(), Δt = 1))
    bwd = row_gps(Propagator(ColVecs(reverse(Z; dims = 2)); prop_mode = DeltaMode(), Δt = 1))
    pts = collect(eachcol(Z_eval))

    μ̂ = [drift(fwd, z, Δt) for z in pts]
    μ̄ = [drift(bwd, z, Δt) for z in pts]
    # Diffusion from both directions (same 𝐃 in theory); average the two
    ∇D̂ = [(div_diffusion(fwd, z, Δt) + div_diffusion(bwd, z, Δt)) / 2 for z in pts]

    flux = [(f - r) / 2 for (f, r) in zip(μ̂, μ̄)]
    land = [(f + r) / 2 - v for (f, r, v) in zip(μ̂, μ̄, ∇D̂)]

    J = [true_flux(sys, z) for z in pts]
    L = [sys.D * sys.score(z) for z in pts]
    return (; system = sys.name, Δt, drift_fwd = relerr(μ̂, [sys.μ(z) for z in pts]),
        flux = relerr(flux, J), landscape = relerr(land, L))
end

rng = Xoshiro(20261007)    # same seed as stage1.jl, so the same series
results = []
for sys in (rotating_ou(), stuart_landau()), Δt in (0.12, 0.3, 0.6)
    r = run_reversal(sys, Δt; rng)
    push!(results, r)
    println(r)
    flush(stdout)
end

open(joinpath(@__DIR__, "results", "stage1_reversal.tsv"), "w") do io
    println(io, join(keys(first(results)), '\t'))
    for r in results
        println(io, join((v isa AbstractFloat ? round(v; sigdigits = 3) : v for v in r), '\t'))
    end
end
