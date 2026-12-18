# DelayDynamics release notes

## Unreleased (breaking)

### Describe, then train

- `Embedding(d; τ, transform, bound, reduce_delay, reduce_phase)`,
  `Propagator(; space, mode, aggregator, dt, …)` and `Decoder(; predict, correlate, …)`
  are descriptions: they hold settings and no data. `train` fits them:
  `train(emb, y)`, `train(prop, emb, y)` (or `train(prop, emb)` for a phase propagator
  that reads no data) and `train(dec, emb, y)`. `train` never changes its arguments.
- The data constructors `Embedding(y, d, τ)`, `Propagator(z, y)`, `Propagator(z)`,
  `Propagator(emb, y)`, `Propagator(emb)`, `Decoder(z, y)` and `Decoder(emb, y)` are
  deprecated and forward to `train`.
- `Propagator`, `Decoder` and `train` throw `DimensionMismatch` when `y` is neither the
  data the embedding was trained on nor its last `length(emb.z)` samples.

### DelayMap replaces Dynamics

- `Dynamics` is renamed `DelayMap`. `DelayMap(Embedding(d), Propagator(; …)[, Decoder(; …)])`
  is a description, and `train(rule, y)` trains every part. `DelayMap(emb, prop[, dec])`
  of trained parts works as before. Descriptions and trained parts do not mix.
- The fitting constructor `Dynamics(y, d, τ; transform, bound, space, predict, embedding,
  propagator, decoder)` and its keyword boxes are removed. `AbstractDynamics` is removed.

### The aggregator is a Propagator setting

- Set it with `Propagator(; aggregator = MomentMatching())`. On a trained propagator,
  `ConstructionBase.setproperties(prop; aggregator)` (or `Accessors.@set`) changes it
  without a refit.
- Only a trained `Propagator` is callable: `prop(z)` pins it at `z` with its aggregator.
  The internal cores (`JointPropagator` and the lag blocks) are no longer callable, and
  `FinitePropagator(core, z, aggregator)` needs the aggregator.
- `solve(prob, aggregator)`, `solve(ensemble_prob, aggregator, ensemble)`, the
  `aggregator` keyword of `DynamicalSystem`, and the per-call `aggregator` keyword of
  `rand`, `mean`, `var` and `mean_and_var` on a `FinitePropagator` are removed. Pin a
  propagator with another aggregator instead: `setproperties(prop; aggregator)(z)`.

### The transform lives only in the Embedding

- A trained `Propagator` or `Decoder` predicts in the transformed units `u = f(y / s)` of
  its embedding, not in raw `y` units as in 0.1. A data propagator with a DeltaMode part
  also takes its `y` history in `u`. A `DelayMap` rollout still takes and returns raw `y`.
- `TransformedPropagator` and `TransformedDecoder` are removed. The deprecated `(z, y)`
  part constructors throw on `transform` and `bound`: set them on `Embedding`.
- Raw-unit forecast moments come from an ensemble solve: `mean`, `var` and `quantile` of
  `solve(EnsembleProblem(DiscreteProblem(rule, y0, 1)); trajectories)` replace the Monte
  Carlo `mean_and_var` of the removed wrappers. They differ from 0.1 in three ways: a `yt`
  value of a predicted row replaces the draw; Seasonal clock rows are not drawn; and a
  stochastic reducer, or `NaN` in `y0`, re-encodes the start per trajectory, so the moments
  also integrate over that randomness. Raw moments at a given `z` are no longer offered.
- `DelayMap(emb, prop[, dec])` no longer checks that the parts were trained with the
  embedding's transform. Train every part on the same embedding.

### Dependencies and saved files

- Requires SciMLBase 3, Optim 2 and QuasiMonteCarlo 0.5. `DiscreteProblem` and
  `EnsembleProblem` follow SciMLBase 3.
- Seeded quasi-Monte Carlo rollouts differ from 0.1 (QuasiMonteCarlo 0.5 changed its
  Owen scrambling).
- UMAP.jl is replaced by the `ManifoldApproximations` submodule (UMAP, PaCMAP, LocalMAP).
  `SurrogateReducer` is removed: pass `predict = NadarayaWatson(…)` to a reducer.
- Files saved with JLD2 from 0.1 that hold a `Dynamics`, `Propagator` or `Decoder` do not
  load: their types changed.
