# A seasonally forced stochastic SIRS model (time in weeks), for Stage 2.
#
#   β(t) = β₀(1 + a cos(2πt/P)),  P = 52
#   dS = [ν(1 − S − I) − β S I − ϵ S] dt − σ β S I dW
#   dI = [β S I + ϵ S − γ I] dt         + σ β S I dW     (environmental noise on transmission)
#
# Simulated in (S, log I) so that I stays positive (Itô: d log I gains −½(σβS)²). The observed
# series is the incidence rate y = β S I + ϵ S (new infections per week), used as log y.

using StochasticDiffEq, Random, Statistics

Base.@kwdef struct SIRS
    β₀::Float64 = 2.8       # R₀ = β₀/γ = 1.6
    a::Float64 = 0.25       # seasonal amplitude of transmission
    γ::Float64 = 1.75       # recovery rate (infectious period ≈ 4 days)
    ν::Float64 = 1 / 78     # waning immunity (≈ 1.5 years)
    ϵ::Float64 = 1e-5       # imported infections
    σ::Float64 = 0.3        # environmental noise on transmission
    P::Float64 = 52.0
end

β(m::SIRS, t) = m.β₀ * (1 + m.a * cos(2π * t / m.P))

# Weekly samples after a burn-in: returns S, I, t, and y = incidence rate
function simulate_sirs(m::SIRS, n_weeks; rng, burn = 52 * 30, dt = 1 / 50)
    function f!(du, u, p, t)
        S, I = u[1], exp(u[2])
        b = β(m, t)
        du[1] = m.ν * (1 - S - I) - b * S * I - m.ϵ * S
        du[2] = b * S - m.γ + m.ϵ * S / I - 0.5 * (m.σ * b * S)^2
    end
    function g!(du, u, p, t)
        S, I = u[1], exp(u[2])
        b = β(m, t)
        du[1, 1] = -m.σ * b * S * I
        du[2, 1] = m.σ * b * S
    end
    ts = burn .+ (0:(n_weeks - 1))
    prob = SDEProblem(f!, g!, [0.6, log(1e-4)], (0.0, last(ts)); noise_rate_prototype = zeros(2, 1))
    sol = solve(prob, EM(); dt, saveat = ts, seed = rand(rng, UInt64))
    S = [u[1] for u in sol.u]
    I = [exp(u[2]) for u in sol.u]
    y = [β(m, t) * s * i + m.ϵ * s for (t, s, i) in zip(ts, S, I)]
    return (; S, I, t = collect(ts), y)
end

if abspath(PROGRAM_FILE) == @__FILE__
    m = SIRS()
    r = simulate_sirs(m, 52 * 13; rng = Xoshiro(1))
    for s in 1:13
        w = ((s - 1) * 52 + 1):(s * 52)
        k = argmax(r.y[w])
        println("season $s: peak week $(k), peak y = $(round(r.y[w][k]; sigdigits = 3)), ",
            "attack ≈ $(round(sum(r.y[w]); sigdigits = 3)), trough y = $(round(minimum(r.y[w]); sigdigits = 3))")
    end
end
