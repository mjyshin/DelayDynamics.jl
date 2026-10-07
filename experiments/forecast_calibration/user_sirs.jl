# The user's SIRS simulation, copied from
# /Users/mjyshin/Projects/pasteur/phase-predict/src/sirs/sirs copy.ipynb
# (cells get_model, sirs!, run_sim, get_data), with the same defaults. Only changes: no
# plotting, `n_seasons` and `noise` exposed for the experiment.
#
#   R₀(t) = R̄₀(1 + A/sinh(p)·(exp(−p cos(2πt/52)) − cosh(p))) + η(t),  η ~ GP(0, σ²·Matern52(l))
#   β(t) = γR₀(t);  deterministic SIRS ODE with imports ι; y = weekly incidence ΔY
#   data: discard the first 10 seasons; log y gets iid noise `noise`·std(log y)

using AbstractGPs, Interpolations, OrdinaryDiffEq, Random, Statistics

function get_model(;
        n_seasons = 20, seed = 42, kernel = Matern52Kernel(), l = 52 / 8, σ = 0.05,
        R̄0 = 1.55, A = 0.1, p = 3, α = 1, γ = 7 / 2.6, ω = 1 / (52 * 2), μ = 0,
        ι = 5e-5, I0 = 0.0005, R0 = 0.35)
    t = 0.0:(52.0 * n_seasons)
    kernel = float(σ)^2 * with_lengthscale(kernel, float(l))
    ρ_η = GP(kernel)
    Random.seed!(seed)
    ηt = rand(ρ_η(t, 1e-9))
    R0t = R̄0 * (1.0 .+ A / sinh(p) * (exp.(-p * cos.(2π * t / 52)) .- cosh(p))) + ηt
    R0t = max.(1e-6, R0t)
    βt = R0t .* γ
    β = cubic_spline_interpolation(t, βt)
    return (t = t, R0 = R0t, x0 = [1 - I0 - R0, I0, R0, 0.0], θ = (α = α, β = β, γ = γ, ω = ω, μ = μ, ι = ι), l = l, σ = σ)
end

function sirs!(du, u, p, t)
    S, I, R, Y = u
    dY = p.β(t) * S * (I + p.ι)^p.α
    du[1] = p.ω * R + p.μ * (1 - S) - dY
    du[2] = dY - (p.γ + p.μ) * I
    du[3] = p.γ * I - (p.ω + p.μ) * R
    du[4] = dY
end

function run_sim(model; x0 = model.x0, θ = model.θ)
    prob = ODEProblem(sirs!, x0, extrema(model.t), θ)
    sol = solve(prob, Rodas5(), saveat = 1.0, abstol = 1e-12, reltol = 1e-9)
    t = sol.t
    w = (t .% 52) .+ 1
    y = [NaN; diff(sol[end, :])]
    x = sol[1:3, :]
    return (sol = sol, t = t, w = w, x = x, logx = log.(x), y = y, model = model)
end

function get_data(sim; discard_seasons = 10, seed = 42, noise = 0.05)
    t0 = 52 * discard_seasons
    t = sim.t[t0:end]
    w = sim.w[t0:end]
    Random.seed!(seed)
    y = log.(sim.y[t0:end])
    ϵ = noise * std(y) * randn(length(y))
    return (t = t, w = w, y = exp.(y .+ ϵ), sim = sim)
end
