# Noise model and the ∇·𝐃 term.
#
# Test 1: rerun the Stage 1–1c systems (lag 1, Δt = 0.12) with noise = Homoscedastic().
#         Their true 𝐃 is constant, so ∇·𝐃 = 0; are the earlier landscape errors inflated by
#         a spurious ∇·𝐃̂ from the heteroscedastic noise GP?
# Test 2: a system whose noise varies in space, built from a known answer:
#           ρ = N(0, I),  𝐃 = d(z)·I with d(z) = d₀(1 + |z|²),  flux ωRz,
#           μ = 𝐃∇log ρ + ∇·𝐃 + J/ρ = −d(z)z + 2d₀z + ωRz.
#         ρ is its stationary law by construction. Compare heteroscedastic noise (with and
#         without the ∇·𝐃̂ term) against homoscedastic noise.
#
# Run: julia --project=experiments/quasipotential experiments/quasipotential/stage1_noise.jl

include(joinpath(@__DIR__, "stage1c.jl"))   # stage1.jl too

# Time-reversal fields at the evaluation points. `rows` are the noisy rows (all rows for an
# autonomous system; the z̃ rows for the forced system with raw w).
function reversal_fields(Z, pts, Δt, rows; noise)
    fwd = row_gps(Propagator(ColVecs(Z); prop_mode = DeltaMode(), Δt = 1, noise))[rows]
    bwd = row_gps(Propagator(ColVecs(reverse(Z; dims = 2)); prop_mode = DeltaMode(), Δt = 1, noise))[rows]
    μ̂ = [drift(fwd, x, Δt) for x in pts]
    μ̄ = [drift(bwd, x, Δt) for x in pts]
    ∇D̂ = [((div_diffusion(fwd, x, Δt) + div_diffusion(bwd, x, Δt)) / 2)[rows] for x in pts]
    D̂ = [[(diffusion(f, x, Δt) + diffusion(b, x, Δt)) / 2 for (f, b) in zip(fwd, bwd)] for x in pts]
    flux = [(f - b) / 2 for (f, b) in zip(μ̂, μ̄)]
    even = [(f + b) / 2 for (f, b) in zip(μ̂, μ̄)]
    return (; flux, land = even .- ∇D̂, land_no_div = even, D̂, ∇D̂)
end

## Test 1 ##

function test1(sys, Δt, n; rng, noise = Homoscedastic(), n_eval = 500)
    forced = sys isa Forced
    Z = simulate(sys, Δt, n; rng)
    Ze = simulate(sys, Δt, forced ? 1000 : n_eval; rng)
    pts = collect(eachcol(Ze))
    F = reversal_fields(Z, pts, Δt, 1:2; noise)
    J = forced ? [true_flux(sys, x[1:2], x[3]) for x in pts] : [true_flux(sys, z) for z in pts]
    L = forced ? [true_landscape(sys, x[1:2], x[3]) for x in pts] : [sys.D * sys.score(z) for z in pts]
    return (; system = forced ? "forced (raw w)" : sys.name, Δt, n,
        flux = relerr(F.flux, J), land = relerr(F.land, L))
end

## Test 2: varying noise ##

Base.@kwdef struct VaryingNoise
    ω::Float64 = 1.0
    d₀::Float64 = 0.25
end
dvar(sys::VaryingNoise, z) = sys.d₀ * (1 + sum(abs2, z))
∇dvar(sys::VaryingNoise, z) = 2sys.d₀ * z
true_flux(sys::VaryingNoise, z) = sys.ω * R * z
true_pull(sys::VaryingNoise, z) = -dvar(sys, z) * z                 # 𝐃∇log ρ, ρ = N(0, I)

function simulate(sys::VaryingNoise, Δt, n; rng, burn = 50.0)
    f(z, p, t) = -dvar(sys, z) * z + ∇dvar(sys, z) + sys.ω * R * z
    g(z, p, t) = fill(sqrt(2dvar(sys, z)), 2)
    prob = SDEProblem(f, g, [0.0, 0.0], (0.0, burn + n * Δt))
    sol = solve(prob, EM(); dt = Δt / 50, saveat = burn .+ (0:(n - 1)) .* Δt,
        seed = rand(rng, UInt64))
    return reduce(hcat, sol.u)
end

function test2(Δt, n; rng, noise, n_eval = 500)
    sys = VaryingNoise()
    Z = simulate(sys, Δt, n; rng)
    pts = collect(eachcol(simulate(sys, Δt, n_eval; rng)))
    F = reversal_fields(Z, pts, Δt, 1:2; noise)
    J = [true_flux(sys, z) for z in pts]
    L = [true_pull(sys, z) for z in pts]
    Dtrue = [dvar(sys, z) for z in pts]
    ∇D = [∇dvar(sys, z) for z in pts]
    return (; noise = string(nameof(typeof(noise))), Δt, n,
        var_z = round(mean(var(Z; dims = 2)); digits = 2),       # ≈ 1 if ρ = N(0, I) holds
        flux = relerr(F.flux, J), land = relerr(F.land, L), land_no_div = relerr(F.land_no_div, L),
        D = sqrt(mean(abs2, mean.(F.D̂) .- Dtrue)) / sqrt(mean(abs2, Dtrue)),
        div_D = relerr(F.∇D̂, ∇D))
end

function save_tsv(name, results)
    open(joinpath(@__DIR__, "results", name), "w") do io
        println(io, join(keys(first(results)), '\t'))
        for r in results
            println(io, join((v isa AbstractFloat ? round(v; sigdigits = 3) : v for v in r), '\t'))
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    r1 = []
    for seed in (1, 2), sys in (rotating_ou(), stuart_landau(), Forced()), n in (500, 1000)
        r = (; test = 1, seed, test1(sys, 0.12, n; rng = Xoshiro(3000seed + n))...)
        push!(r1, r)
        println(r)
        flush(stdout)
    end
    save_tsv("stage1_noise_test1.tsv", r1)

    r2 = []
    for seed in (1, 2), n in (500, 1000), noise in (Homoscedastic(), ImprovedMLHGP())
        r = (; test = 2, seed, test2(0.12, n; rng = Xoshiro(4000seed + n), noise)...)
        push!(r2, r)
        println(r)
        flush(stdout)
    end
    save_tsv("stage1_noise_test2.tsv", r2)
end
