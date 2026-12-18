# ManifoldApproximations

Stochastic manifold approximation and projection methods, with Procrustes consensus over
repeated fits. It is a submodule of DelayDynamics now. It is self-contained, so that it can
become its own package later.

## Usage

```julia
model = fit(PaCMAP, X; n_neighbors = 10, rng)               # one fit
model = fit(UMAP, X; n_neighbors = 15, min_dist = 0.1, rng) # UMAP
model = fit(LocalMAP, X; low_dist_thres = 10, rng)          # LocalMAP
model = fit(PaCMAP, X; n_neighbors = 10, n_embeddings = 5, rng)  # consensus of 5 fits
model = fit(Consensus(PaCMAP(; n_neighbors = 10), 5), X; rng)    # the same, explicitly
Y = predict(model)              # training embedding
Y_new = predict(model, X_new)   # new points, by the method's own transform
Y_new = predict(model, X_new, NadarayaWatson(; n_neighbors = 15))  # fast kernel mean
model.stability                 # per-point spread of the consensus members
```

`fit` and `predict` are the StatsAPI functions. The data has one point per column. Every
fit returns a `ManifoldApproximation`.

## Design

Each method splits into two stages:

- `prepare(method, X)`: the deterministic part (preprocessing, k-NN graph, affinities).
- `embed(method, prepared, rng)`: the random part (initialisation, optimisation).

`Consensus` runs `prepare` once and `embed` once per member, then aligns the members by
generalised Procrustes analysis. So the graph is built once for all members.

## Layout

The code is grouped by method. Code that all methods share is at the top level.

```
ManifoldApproximations.jl   module, imports, includes and exports
interface.jl                AbstractMethod, prepare/embed, ManifoldApproximation, fit, predict
init.jl                     start layout specs: SpectralInit, PCAInit, RandomInit, GivenInit, ReferenceInit
backend.jl                  gradient backends
neighbors.jl                exact k-NN (KDTree or BallTree)
nadaraya_watson.jl          NadarayaWatson: a predict algorithm for any method
deprecated.jl               deprecated forms
pacmap/                     the PaCMAP family: PaCMAP and LocalMAP
  types.jl                  AbstractPaCMAP, PaCMAP, LocalMAP, PaCMAPGraph, PaCMAPPairs
  preprocess.jl             scaling and PCA, as the reference does
  pairs.jl                  neighbor, mid-near and further-point pairs
  localmap.jl               LocalMAP's further pairs sampled again near each point
  gradient.jl               loss and gradient kernel
  optimizer.jl              three-phase weight schedule and Adam
  prepare.jl                prepare(::AbstractPaCMAP, X)
  embed.jl                  initialisation, the Adam loop, embed(::AbstractPaCMAP, …)
  fit.jl                    fit(::AbstractPaCMAP, X; pairs, snapshots)
  predict.jl                new points against the frozen embedding
umap/                       UMAP, a port of umap-learn
  types.jl                  UMAP (the method), UMAPGraph
  curve.jl                  the a, b fit of the output kernel
  graph.jl                  σ and ρ, memberships, fuzzy union, epochs per sample
  init.jl                   spectral, PCA and random start layouts
  optimizer.jl              the per-edge SGD with negative sampling
  prepare.jl                prepare(::UMAP, X)
  embed.jl                  embed(::UMAP, …)
  predict.jl                transform of new points against the frozen embedding
consensus/                  consensus over repeated fits
  statistics.jl             AbstractConsensusStatistic, GeometricMedian, ArithmeticMean, medians
  procrustes.jl             generalised Procrustes alignment
  consensus.jl              Consensus(method, n_embeddings)
```

A new method gets its own folder. Code that two methods use moves to the
top level.

## Dependencies

Arpack, LinearAlgebra, NearestNeighbors, Optimisers, Random, SciMLPublic, SparseArrays,
Statistics and StatsAPI only. Nothing
in this folder imports from DelayDynamics or its other submodules.

## Tests

The tests are in `test/subpkg/ManifoldApproximations`, in the same folders as the code.
Each method folder has its own `fixtures/` (numbers from the Python reference) and
`support/`. Run them with `GROUP=ManifoldApproximations`. The tests import only from this
submodule.

## Plan

The main package's reducers use this submodule: `UMAPReducer`, `PaCMAPReducer` and
`DiffusionMapReducer` take `predict = NadarayaWatson(...)`. UMAP.jl, ConsensusMAPs and
`SurrogateReducer` are gone. Open items:

- The default `rng` of UMAP's `predict`: the reference uses a fixed seed, so its transform
  is deterministic. Ours reads `Random.default_rng()`.
- The main package calls the internal `_nadaraya_watson` for `DiffusionMap`. Before this
  submodule becomes its own package, make that entry point public.
