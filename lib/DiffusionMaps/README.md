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

# A noisy Swiss roll in 3-D, one point per column
rng = Xoshiro(1)
s = 1.5π .* (1 .+ 2 .* rand(rng, 600))
X = vcat((s .* cos.(s))', 20 .* rand(rng, 1, 600), (s .* sin.(s))') .+ 0.1 .* randn(rng, 3, 600)

model = fit(DiffusionMap(; n_components = 2), X[:, 1:500])
Φ = predict(model)                      # diffusion coordinates, 2 × 500
Φ_new = predict(model, X[:, 501:end])   # the Nyström extension to new points
eigvals(model)
```

## License

[MIT](../../LICENSE)
