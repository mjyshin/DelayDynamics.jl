# DiffusionMaps

Diffusion maps with a fixed (`FixedBandwidth`) or variable (`VariableBandwidth`) bandwidth
kernel, and Nyström out-of-sample `predict`. It is a package in the `lib/` folder of the
DelayDynamics repository, which depends on it. It does not depend on DelayDynamics.

```julia
using DiffusionMaps
model = fit(DiffusionMap(; n_components = 3), X)   # X: variables × samples
Z = predict(model)            # the training embedding, 3 × samples
Z_new = predict(model, Xnew)  # the Nyström extension to new points
eigvals(model), eigvecs(model)
model.method                  # the spec, with epsilon, alpha, d and n_neighbors resolved
```

## Dependencies

Arpack, LinearAlgebra, NearestNeighbors, SciMLPublic, SparseArrays, Statistics and StatsAPI.

## Tests

Run them from this folder with `julia --project -e 'using Pkg; Pkg.test()'`. The parity
fixtures and how they were made are in `test/fixtures/README.md`.
