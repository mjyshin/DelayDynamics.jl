# DelayDynamics.jl

[![Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://mjyshin.github.io/DelayDynamics.jl/dev/)
[![CI](https://github.com/mjyshin/DelayDynamics.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/mjyshin/DelayDynamics.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/mjyshin/DelayDynamics.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/mjyshin/DelayDynamics.jl)

> [!WARNING]
> This package is experimental: the defaults and API may change between releases.

Probabilistic forecasts from time-series data. The package embeds the data with delay
coordinates, can reduce the result to a low-dimensional phase space, and learns a
stochastic step map with Gaussian processes. It then generates an ensemble of forecast
trajectories, with quantiles and the weighted interval score (WIS).

The package works with the [DynamicalSystems.jl](https://github.com/JuliaDynamics/DynamicalSystems.jl)
(`DynamicalSystem`, `trajectory`) and [SciML](https://sciml.ai) (`DiscreteProblem`,
`EnsembleProblem`, `solve`) interfaces.

Three packages in the `lib/` folder do the numerical work. They do not depend on
DelayDynamics: [DiffusionMaps](lib/DiffusionMaps),
[HeteroscedasticGPs](lib/HeteroscedasticGPs) and
[ManifoldApproximations](lib/ManifoldApproximations).

## Installation

```julia-repl
pkg> add DelayDynamics
```

## Usage

```julia
using DelayDynamics
using DynamicalSystemsBase, Plots, Random
Random.seed!(42)

# Lorenz system
function lorenz!(du, u, p, t)
    x, y, z = u
    σ, ρ, β = p.σ, p.ρ, p.β

    du[1] = σ * (y - x)
    du[2] = x * (ρ - z) - y
    du[3] = x * y - β * z
end
p = (σ = 10, ρ = 28, β = 8/3)
X, t = trajectory(CoupledODEs(lorenz!, [1.0, 1.0, 1.0], p), 25; Δt = 0.05, Ttr = 20)
y = X[:, 1]  # observe x only
noise = 0  # measurement noise
y = StateSpaceSet(y .+ noise * randn(length(y)))

# Train dynamics and forecast
n_train = 400  # train on 400 samples
f = train(DelayMap(Embedding(10), Propagator()), y[1:n_train])
h = 50  # forecast 50 steps
prob = EnsembleProblem(DiscreteProblem(f, y[1:n_train], h))
sol = solve(prob; trajectories=256)

median(sol).y  # median forecast
lo, hi = quantile(sol, 0.05).y, quantile(sol, 0.95).y  # 90% interval
crps(sol(1:h), y[n_train .+ (1:h)])  # CRPS per step (t0 is not scored)
p1 = plot(sol, :z; samples=10, ylims=(-2.8, 2.8))
p2 = plot(sol; samples=10, ylims=(-20, 20))
plot!(0:h, y[n_train:n_train+h, 1]; c=:black, lab="Truth")
plot(p1, p2; size=(800, 300))
```

## License

[MIT](LICENSE)
