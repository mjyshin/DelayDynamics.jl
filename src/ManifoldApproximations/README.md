# ManifoldApproximations

Stochastic manifold approximation and projection methods, with Procrustes consensus over
repeated fits. It is a submodule of DelayDynamics now. It is self-contained, so that it can
become its own package later.

## Contents

- `PaCMAP`: a fitted PaCMAP model. `fit(PaCMAP, X, n_components; kw...)` fits it, and
  `predict(model, X_new)` embeds new points. The results match the reference `pacmap` 0.9.1.
- `procrustes`, `spatial_median`, `GeometricMedian`, `ArithmeticMean`: generalised
  Procrustes alignment and the consensus statistic for an ensemble of embeddings.

`fit` and `predict` are the StatsAPI functions. The data has one point per column.

## Dependencies

LinearAlgebra, NearestNeighbors, Optimisers, Random, Statistics and StatsAPI only. Nothing
in this folder imports from DelayDynamics or its other submodules.

## Tests

The tests are in `test/subpkg/ManifoldApproximations`, with their own fixtures. Run them
with `GROUP=ManifoldApproximations`. The tests import only from this submodule.

## Plan

Our own UMAP, a shared stage design (`prepare`/`embed`) and a generic consensus come in
later changes.
