# DiffusionMaps

Diffusion maps with a fixed (`FixedBandwidth`) or variable (`VariableBandwidth`) bandwidth
kernel, and Nyström out-of-sample `predict`. It is a package in the `lib/` folder of the
DelayDynamics repository, which depends on it. It does not depend on DelayDynamics.

```julia
using DiffusionMaps
model = fit(DiffusionMap, X, 3)   # X: variables × samples; 3 coordinates
Z = predict(model, Xnew)
```

## Dependencies

Arpack, LinearAlgebra, MultivariateStats, NearestNeighbors, SparseArrays and Statistics.

## Tests

Run them from this folder with `julia --project -e 'using Pkg; Pkg.test()'`. The parity
fixtures and how they were made are in `test/fixtures/README.md`.
