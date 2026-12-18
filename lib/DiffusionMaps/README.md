# DiffusionMaps.jl

> [!WARNING]
> This package is experimental: the defaults and API may change between releases.

Diffusion maps with a fixed (`FixedBandwidth`) or variable (`VariableBandwidth`) bandwidth
kernel, and the Nyström extension to new points. The package is in the `lib/` folder of the
[DelayDynamics.jl](https://github.com/mjyshin/DelayDynamics.jl) repository. It does not depend
on DelayDynamics.

## Installation

```julia-repl
pkg> add https://github.com/mjyshin/DelayDynamics.jl:lib/DiffusionMaps
```

## Usage

```julia
using DiffusionMaps, Random

# A noisy helix in 3-D, one point per column
rng = Xoshiro(1)
s = 4π .* rand(rng, 500)
X = vcat(cos.(s)', sin.(s)', 0.2 .* s') .+ 0.02 .* randn(rng, 3, 500)

model = fit(DiffusionMap(; n_components = 2), X[:, 1:400])
Φ = predict(model)                      # diffusion coordinates, 2 × 400
Φ_new = predict(model, X[:, 401:end])   # the Nyström extension to new points
eigvals(model)
```

## License

[MIT](../../LICENSE)
