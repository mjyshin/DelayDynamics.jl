# Stage 1c: forced (seasonal) linear SDE, with the week w as a raw, noise-free row of z.
#
#   dz̃ = −B(z̃ − c(w)) dt + √(2D) dW,   B = I − ωR,   c(w) = (A cos Ωw, 0),   w = t mod P
#
# Exact answer: ρ(z̃ | w) = N(m(w), D·I), with m(w) the periodic solution of m′ = −B(m − c).
#   landscape pull  𝐃∇log ρ(z̃|w) = −(z̃ − m(w))
#   flux            J/ρ          = m′(w) + ωR(z̃ − m(w))   (moving cloud + rotation about it)
# Estimates use the time-reversal split on z = (z̃, w); the GP for the w row is discarded.
#
# Run: julia --project=experiments/quasipotential experiments/quasipotential/stage1c.jl

include(joinpath(@__DIR__, "stage1.jl"))   # drift, div_diffusion, row_gps, relerr

const P = 52 * 0.12          # season length: 52 steps at Δt = 0.12
const Ω = 2π / P

Base.@kwdef struct Forced
    ω::Float64 = 0.5
    D::Float64 = 0.5
    A::Float64 = 1.5
end

c(sys::Forced, w) = [sys.A * cos(Ω * w), 0.0]

# m(w) and m′(w) in complex form: z ↔ x + iy, R ↔ i, −B ↔ −β with β = 1 − iω.
# For c = (A/2)(e^{iΩw} + e^{−iΩw}): m = Σₛ β(A/2)e^{isΩw}/(β + isΩ), s = ±1.
function centre(sys::Forced, w)
    β = 1 - im * sys.ω
    terms = [(β * sys.A / 2 * cis(s * Ω * w) / (β + im * s * Ω), im * s * Ω) for s in (1, -1)]
    m = sum(t[1] for t in terms)
    dm = sum(t[1] * t[2] for t in terms)
    return [real(m), imag(m)], [real(dm), imag(dm)]
end

true_landscape(sys::Forced, z, w) = -(z - centre(sys, w)[1])
function true_flux(sys::Forced, z, w)
    m, dm = centre(sys, w)
    return dm + sys.ω * R * (z - m)
end

# n samples of (z̃₁, z̃₂, w) at spacing Δt, after burn-in
function simulate(sys::Forced, Δt, n; rng, burn = 10P)
    B = I - sys.ω * R
    f(z, p, t) = -B * (z - c(sys, t))
    g(z, p, t) = fill(sqrt(2sys.D), 2)
    ts = burn .+ (0:(n - 1)) .* Δt
    prob = SDEProblem(f, g, [0.0, 0.0], (0.0, last(ts)))
    sol = solve(prob, EM(); dt = Δt / 50, saveat = ts, seed = rand(rng, UInt64))
    return vcat(reduce(hcat, sol.u), (mod.(ts, P))')
end

function run_c(sys, Δt, n; n_eval = 1000, rng)
    Z = simulate(sys, Δt, n; rng)
    Z_eval = simulate(sys, Δt, n_eval; rng)
    t_fit = @elapsed begin
        fwd = row_gps(Propagator(ColVecs(Z); prop_mode = DeltaMode(), Δt = 1))[1:2]
        bwd = row_gps(Propagator(ColVecs(reverse(Z; dims = 2)); prop_mode = DeltaMode(), Δt = 1))[1:2]
    end
    pts = collect(eachcol(Z_eval))
    μ̂ = [drift(fwd, x, Δt) for x in pts]
    μ̄ = [drift(bwd, x, Δt) for x in pts]
    # (∇·𝐃)ᵢ = ∂ᵢ𝐃ᵢᵢ over the z̃ rows only (w has no noise)
    ∇D̂ = [(div_diffusion(fwd, x, Δt)[1:2] + div_diffusion(bwd, x, Δt)[1:2]) / 2 for x in pts]
    flux = [(f - b) / 2 for (f, b) in zip(μ̂, μ̄)]
    land = [(f + b) / 2 - v for (f, b, v) in zip(μ̂, μ̄, ∇D̂)]

    J = [true_flux(sys, x[1:2], x[3]) for x in pts]
    L = [true_landscape(sys, x[1:2], x[3]) for x in pts]
    inner = [0.1 ≤ x[3] / P ≤ 0.9 for x in pts]      # drop the weeks next to the reset
    # Share of the true flux that is cloud transport m′ (for context)
    transport_share = mean(sum(abs2, centre(sys, x[3])[2]) for x in pts) / mean(sum(abs2, j) for j in J)
    return (; Δt, n, T = n * Δt, seasons = n * Δt / P, t_fit,
        flux = relerr(flux, J), flux_inner = relerr(flux[inner], J[inner]),
        land = relerr(land, L), land_inner = relerr(land[inner], L[inner]),
        transport_share)
end

if abspath(PROGRAM_FILE) == @__FILE__
    sys = Forced()
    results = []
    for seed in (1, 2), n in (500, 1000)
        r = (; seed, run_c(sys, 0.12, n; rng = Xoshiro(2000seed + n))...)
        push!(results, r)
        println(r)
        flush(stdout)
    end
    open(joinpath(@__DIR__, "results", "stage1c.tsv"), "w") do io
        println(io, join(keys(first(results)), '\t'))
        for r in results
            println(io, join((v isa AbstractFloat ? round(v; sigdigits = 3) : v for v in r), '\t'))
        end
    end
end
