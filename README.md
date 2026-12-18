# DelayDynamics.jl

[![Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://mjyshin.github.io/DelayDynamics.jl/dev/)
[![CI](https://github.com/mjyshin/DelayDynamics.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/mjyshin/DelayDynamics.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/mjyshin/DelayDynamics.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/mjyshin/DelayDynamics.jl)

Probabilistic forecasts from time-series data. The package embeds the data with delay
coordinates, can reduce the result to a low-dimensional phase space, and learns a
stochastic step map with Gaussian processes. It then generates an ensemble of forecast
trajectories, with quantiles and the weighted interval score (WIS).

The package works with the [DynamicalSystems.jl](https://github.com/JuliaDynamics/DynamicalSystems.jl)
(`DynamicalSystem`, `trajectory`) and [SciML](https://sciml.ai) (`DiscreteProblem`,
`EnsembleProblem`, `solve`) interfaces.

This is a beta release. The API can change.

## Installation

```julia-repl
pkg> add DelayDynamics
```

## Usage

```julia
using DelayDynamics
using Random

Random.seed!(42)
t = 1:300
y = StateSpaceSet(sin.(2π * t / 25) .+ 0.1randn(300))    # one variable, 300 samples

rule = train(DelayMap(Embedding(3), Propagator()), y)   # delay dimension 3
sys = DynamicalSystem(rule, y)                     # start from the end of y
sol = trajectory(sys, 50; trajectories = 256)      # 256 trajectories, 50 steps

median(sol)
lo, hi = quantile(sol, 0.05), quantile(sol, 0.95)  # 90% interval
plot(sol)                                          # needs Plots.jl
```

## License

[MIT](LICENSE)
