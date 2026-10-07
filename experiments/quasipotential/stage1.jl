# Stage 1 (results in notes/quasipotential_log.md): recover the landscape + flux split of known 2-D SDEs
# from a sampled series z_t alone.
#
#   drift μ̂, diffusion 𝐃̂   ← one-lag phase delta propagator on z_t (time order used)
#   score ∇log ρ̂           ← Gaussian KDE of the cloud {z_t} (time order not used)
#   flux  Ĵ/ρ̂ = μ̂ − 𝐃̂∇log ρ̂ − ∇·𝐃̂
#
# Both test systems have flux J/ρ = ωRz exactly, so every term has a closed-form truth.
#
# Run: julia --project=experiments/quasipotential experiments/quasipotential/stage1.jl

using DelayDynamics
using DelayDynamics.HeteroscedasticGPs: _noise_var, _signal_post
using AbstractGPs: ColVecs, mean
using StochasticDiffEq, Distributions, LinearAlgebra, Random, Statistics
using DifferentiationInterface: gradient, jacobian, AutoZygote
import Zygote
BLAS.set_num_threads(1)

const R = [0.0 -1.0; 1.0 0.0]   # 90° rotation

# A test system: drift, true score ∇log ρ, and isotropic diffusion D (𝐃 = D·I)
struct TestSystem{F, S}
    name::String
    μ::F
    score::S
    D::Float64
    ω::Float64
end

# dz = −(I − ωR)z dt + √(2D) dW: ρ = N(0, D·I), so ∇log ρ = −z/D
rotating_ou(; ω = 1.0, D = 0.5) = TestSystem("rotating OU", z -> -(I - ω * R) * z, z -> -z / D, D, ω)

# dz = [(a − |z|²)z + ωRz] dt + √(2D) dW: ρ ∝ exp(−V/D), V = −a|z|²/2 + |z|⁴/4.
# Rz ⟂ ∇V and ∇·(Rz) = 0, so ωRz is the whole flux.
function stuart_landau(; a = 1.0, ω = 1.0, D = 0.1)
    TestSystem("Stuart–Landau", z -> (a - sum(abs2, z)) * z + ω * R * z,
        z -> (a - sum(abs2, z)) * z / D, D, ω)
end

true_flux(sys, z) = sys.ω * R * z

# Sample n points of the stationary series at spacing Δt (EM at dt = Δt/50, after burn-in)
function simulate(sys, Δt, n; rng, burn = 50.0)
    f(z, p, t) = sys.μ(z)
    g(z, p, t) = fill(sqrt(2sys.D), 2)
    prob = SDEProblem(f, g, [1.0, 0.0], (0.0, burn + n * Δt))
    sol = solve(prob, EM(); dt = Δt / 50, saveat = burn .+ (0:(n - 1)) .* Δt,
        seed = rand(rng, UInt64))
    return reduce(hcat, sol.u)
end

## Estimates ##

# Gaussian KDE as an equal-weight Gaussian mixture; Scott's rule H = n^(−2/(m+4))·Σ̂
function kde(Z)
    m, n = size(Z)
    H = Symmetric(n^(-2 / (m + 4)) * cov(Z; dims = 2))
    return MixtureModel([MvNormal(z, H) for z in eachcol(Z)]), H
end

# ∇log ρ̂(z) = H⁻¹(m(z) − z), m(z) the kernel-weighted (mean-shift) mean of the data
function kde_score(Z, H, z)
    Hinv = inv(H)
    logw = [-0.5 * dot(z - zi, Hinv * (z - zi)) for zi in eachcol(Z)]
    w = exp.(logw .- maximum(logw))
    return Hinv * (Z * (w / sum(w)) - z)
end

# Per-row SO GPs of the one-lag phase delta propagator
row_gps(prop) = prop.gps_independent[1].models

drift(gps, z, Δt) = [only(mean(_signal_post(gp)(ColVecs(reshape(z, :, 1))))) for gp in gps] ./ Δt
diffusion(gp, z, Δt) = only(_noise_var(gp, ColVecs(reshape(z, :, 1)))) / (2Δt)

# (∇·𝐃̂)ᵢ = ∂ᵢ𝐃̂ᵢᵢ for diagonal 𝐃̂ (independent GPs)
# One-step drift with the Itô–Taylor (chord) correction: E[Δz | z]/Δt = μ + (Δt/2)(μ·∇)μ + …,
# so μ ≈ μ̂ − (Δt/2) J(μ̂) μ̂, with J the Jacobian of the drift GP mean (AD). Apply it to each
# direction (forward and reversed fits) before splitting into flux and landscape. The
# diffusion part of the second-order term, (Δt/2) 𝐃:∇∇μ, is left out.
# `known`: velocities of input rows that have no GP (e.g. a raw week row, which advances at 1),
# appended after the GP rows so the Jacobian (rows × inputs) multiplies a full velocity.
function drift_corrected(gps, z, Δt; known = Float64[])
    μ = drift(gps, z, Δt)
    return μ - (Δt / 2) .* (jacobian(x -> drift(gps, x, Δt), AutoZygote(), z) * vcat(μ, known))
end

# Zygote returns `nothing` for a constant (homoscedastic) noise: its gradient is 0
function div_diffusion(gps, z, Δt)
    return [something(gradient(x -> diffusion(gp, x, Δt), AutoZygote(), z), zero(z))[i]
            for (i, gp) in enumerate(gps)]
end

# RMS of the error over the points, relative to the RMS of the truth
relerr(est, tru) = sqrt(sum(sum(abs2, e - t) for (e, t) in zip(est, tru)) /
                        sum(sum(abs2, t) for t in tru))

function run(sys, Δt; n = 500, n_eval = 500, rng)
    Z = simulate(sys, Δt, n; rng)
    Z_eval = simulate(sys, Δt, n_eval; rng)        # held-out stationary points
    t_fit = @elapsed prop = Propagator(ColVecs(Z); prop_mode = DeltaMode(), Δt = 1)
    gps = row_gps(prop)
    _, H = kde(Z)
    pts = collect(eachcol(Z_eval))

    μ̂ = [drift(gps, z, Δt) for z in pts]
    D̂ = [[diffusion(gp, z, Δt) for gp in gps] for z in pts]
    ŝ = [kde_score(Z, H, z) for z in pts]
    ∇D̂ = [div_diffusion(gps, z, Δt) for z in pts]
    flux = [μ - d .* s - v for (μ, d, s, v) in zip(μ̂, D̂, ŝ, ∇D̂)]
    # Flux with the true score and D: isolates the drift-fit error
    flux_bonly = [μ - sys.D * sys.score(z) for (μ, z) in zip(μ̂, pts)]

    μ = [sys.μ(z) for z in pts]
    s = [sys.score(z) for z in pts]
    J = [true_flux(sys, z) for z in pts]
    return (; system = sys.name, Δt, t_fit,
        drift = relerr(μ̂, μ),
        diffusion = sqrt(mean(abs2, reduce(vcat, D̂) .- sys.D)) / sys.D,
        score = relerr(ŝ, s),
        div_D = sqrt(mean(sum(abs2, v) for v in ∇D̂)),
        flux = relerr(flux, J),
        flux_true_score = relerr(flux_bonly, J))
end

if abspath(PROGRAM_FILE) == @__FILE__
    rng = Xoshiro(20261007)
    results = []
    for sys in (rotating_ou(), stuart_landau()), Δt in (0.12, 0.3, 0.6)
        r = run(sys, Δt; rng)
        push!(results, r)
        println(r)
        flush(stdout)
    end

    open(joinpath(@__DIR__, "results", "stage1.tsv"), "w") do io
        cols = keys(first(results))
        println(io, join(cols, '\t'))
        for r in results
            println(io, join((v isa AbstractFloat ? round(v; sigdigits = 3) : v for v in r), '\t'))
        end
    end
end
