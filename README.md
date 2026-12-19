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
using DelayDynamics, DynamicalSystemsBase

# The Lorenz system, observed in x only
function lorenz!(du, u, p, t)
    du[1] = 10(u[2] - u[1])
    du[2] = u[1] * (28 - u[3]) - u[2]
    du[3] = u[1] * u[2] - 8 / 3 * u[3]
    return nothing
end
X, t = trajectory(CoupledODEs(lorenz!, [1.0, 1.0, 1.0]), 25; Δt = 0.05, Ttr = 20)
y = X[:, [1]]   # 501 samples of x

# Train on the first 400 samples, then forecast 50 steps
rule = train(DelayMap(Embedding(3; τ = 3), Propagator()), y[1:400])
prob = DiscreteProblem(rule, y[1:400], 50)
sol = solve(EnsembleProblem(prob); trajectories = 256)

median(sol).y                                         # median forecast
lo, hi = quantile(sol, 0.05).y, quantile(sol, 0.95).y # 90% interval
crps(sol(1:50), y[401:450])                           # CRPS of steps 1–50 (t0 is not scored)
wis(sol(1:50), y[401:450])                            # weighted interval score of steps 1–50
plot(sol)                                             # needs Plots.jl
```

## License

[MIT](LICENSE)
