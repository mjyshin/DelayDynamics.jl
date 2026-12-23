# ManifoldApproximations.jl

> [!WARNING]
> This package is experimental: the defaults and API may change between releases.

Stochastic manifold approximation and projection methods (`UMAP`, `PaCMAP` and `LocalMAP`),
a `Consensus` of repeated fits by Procrustes alignment, and Nadaraya–Watson kernel regression
(`NadarayaWatson`) to map new points into any embedding. The package is in the `lib/` folder
of the [DelayDynamics.jl](https://github.com/mjyshin/DelayDynamics.jl) repository. It does not
depend on DelayDynamics.

## Installation

```julia-repl
pkg> add https://github.com/mjyshin/DelayDynamics.jl:lib/ManifoldApproximations
```

## Usage

```julia
using ManifoldApproximations, Random

# A noisy Swiss roll in 3-D, one point per column
rng = Xoshiro(1)
s = 1.5π .* (1 .+ 2 .* rand(rng, 600))
X = vcat((s .* cos.(s))', 20 .* rand(rng, 1, 600), (s .* sin.(s))') .+ 0.1 .* randn(rng, 3, 600)

model = fit(UMAP(; n_neighbors = 15), X[:, 1:500]; rng = Xoshiro(42))
E = predict(model)                      # the embedding, 2 × 500
E_new = predict(model, X[:, 501:end])   # new points against the fixed embedding

consensus = fit(Consensus(PaCMAP(; n_neighbors = 10), 5), X[:, 1:500]; rng = Xoshiro(42))
consensus.stability                     # per-point spread of the 5 fits
```

## License

[MIT](../../LICENSE)
