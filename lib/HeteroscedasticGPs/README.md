# HeteroscedasticGPs.jl

> [!WARNING]
> This package is experimental: the defaults and API may change between releases.

Gaussian process regression with constant (`Homoscedastic`) or input-dependent
(`MLHGP`, `ImprovedMLHGP`) noise, for one output or many. Many outputs are independent
(`Independent`), or have noise coupled by a copula (`ResidualCopula`) or by principal
components (`ResidualPCA`). Load JLD2 to use `save_gp` and `load_gp`. The package is in the
`lib/` folder of the [DelayDynamics.jl](https://github.com/mjyshin/DelayDynamics.jl)
repository. It does not depend on DelayDynamics.

## Installation

```julia-repl
pkg> add https://github.com/mjyshin/DelayDynamics.jl:lib/HeteroscedasticGPs
```

## Usage

```julia
using HeteroscedasticGPs, Random, Statistics

# Noise that grows with x
rng = Xoshiro(1)
x = 10 .* rand(rng, 200)
y = sin.(x) .+ 0.05 .* (1 .+ x) .* randn(rng, 200)

gp = fit(ImprovedMLHGP(), x, y)
fx = gp(range(0, 10; length = 101))
mean(fx), var(fx)   # predictive mean and variance (signal plus noise)
```

## License

[MIT](../../LICENSE)
