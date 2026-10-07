# Does the per-direction chord (Itô–Taylor) correction improve the Stage 1 systems?
#
# Raw split:        flux = (μ̂ − μ̄)/2,  landscape = (μ̂ + μ̄)/2 − ∇·𝐃̂
# Corrected split:  the same with μ̂ → μ̂ − (Δt/2)J μ̂ and μ̄ → μ̄ − (Δt/2)J̄ μ̄ (each fit's own Jacobian)
# For the rotating OU, theory says the raw flux shrinks by ≈ (1 − Δt) and the correction removes it.
#
# Run: julia --project=experiments/quasipotential experiments/quasipotential/stage1_chord.jl

include(joinpath(@__DIR__, "stage1d.jl"))   # exact_pull, exact_flux, label, systems

function run_chord(sys, Δt, n; rng, noise, n_eval = 500)
    Z = simulate(sys, Δt, n; rng)
    pts = collect(eachcol(simulate(sys, Δt, n_eval; rng)))
    fwd = row_gps(Propagator(ColVecs(Z); prop_mode = DeltaMode(), Δt = 1, noise))[1:2]
    bwd = row_gps(Propagator(ColVecs(reverse(Z; dims = 2)); prop_mode = DeltaMode(), Δt = 1, noise))[1:2]
    ∇D̂ = [((div_diffusion(fwd, x, Δt) + div_diffusion(bwd, x, Δt)) / 2)[1:2] for x in pts]
    J = [exact_flux(sys, x) for x in pts]
    L = [exact_pull(sys, x) for x in pts]
    out = Dict{Symbol, Float64}()
    known = sys isa Forced ? [1.0] : Float64[]            # raw w advances at 1 per unit time
    for (tag, f) in ((:raw, drift), (:corr, (g, x, Δt) -> drift_corrected(g, x, Δt; known)))
        μf = [f(fwd, x, Δt) for x in pts]
        μb = [f(bwd, x, Δt) for x in pts]
        out[Symbol(:flux_, tag)] = relerr([(a - b) / 2 for (a, b) in zip(μf, μb)], J)
        out[Symbol(:land_, tag)] = relerr([(a + b) / 2 - v for (a, b, v) in zip(μf, μb, ∇D̂)], L)
    end
    return (; system = label(sys), noise = string(nameof(typeof(noise))), n,
        flux_raw = out[:flux_raw], flux_corr = out[:flux_corr],
        land_raw = out[:land_raw], land_corr = out[:land_corr])
end

if abspath(PROGRAM_FILE) == @__FILE__
    cases = [(rotating_ou(), Homoscedastic()), (stuart_landau(), Homoscedastic()),
        (Forced(), Homoscedastic()), (VaryingNoise(), ImprovedMLHGP())]
    results = []
    for seed in (1, 2), (k, (sys, noise)) in enumerate(cases)
        r = (; seed, run_chord(sys, 0.12, 1000; rng = Xoshiro(6000 + 10seed + k), noise)...)
        push!(results, r)
        println(r)
        flush(stdout)
    end
    open(joinpath(@__DIR__, "results", "stage1_chord.tsv"), "w") do io
        println(io, join(keys(first(results)), '\t'))
        for r in results
            println(io, join((v isa AbstractFloat ? round(v; sigdigits = 3) : v for v in r), '\t'))
        end
    end
end
