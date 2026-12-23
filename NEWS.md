# DelayDynamics release notes

## 0.2.0 (unreleased, breaking)

- `LocalMAPReducer` is new: LocalMAP (PaCMAP with a local graph adjustment, from
  ManifoldApproximations) as a reducer, with the keywords of `PaCMAPReducer`. `LocalMAP` is
  exported.

### Scores follow ScoringRules.jl

- `interval_score(lower, upper, y, level)`, `wis(lower, upper, median, y, levels)`,
  `wis(q_levels, q_forecasts, y)`, `decompose(score, …)` (dispersion, overprediction,
  underprediction) and `crps(samples, y)` take the arguments of the ScoringRules.jl functions
  of the same name and give the same values, so that package can replace them later.
- `wis(median, intervals, y)` and `decompose(wis, median, intervals, y)` take the intervals
  as pairs `level => (lower, upper)`. ScoringRules.jl does not have this form yet.
  `wis(sol, y_true; intervals)` scores through it.
- `pit(samples, y)`, `pit(sol, y_true)`, `coverage(lower, upper, y)` and
  `coverage(sol, y_true; intervals)` are new calibration checks. They return one value per
  outcome; pool them over many forecasts for a PIT histogram or a coverage curve.
- `crps(sol, y_true)` is new. `wis(sol, y_true)` and `crps(sol, y_true)` need one outcome per
  saved time of `sol` and throw `DimensionMismatch` otherwise. `sol` includes its start time,
  which must not be scored: pass `sol(1:h)` for the forecast steps 1 to `h`. Before, shorter
  outcomes were scored from the start time, one step out of line.
- `wis(quantiles::Vector{<:Pair}, y)`, `wis(Array(sol), y_true)` and the one-variable matrix
  form are removed: use `wis(q_levels, q_forecasts, y)` or `wis(sol(1:h), y_true)`.
- Until DelayDynamics uses ScoringRules, loading both makes these names ambiguous: call
  `ScoringRules.wis` or `DelayDynamics.wis` by its full name.

### The decoder is optional, and exact where it can be

- `DelayMap(emb, Propagator(; space = PhaseSpace()))` uses `Decoder()`. Before, it threw.
- `train(Decoder(), emb, y)` fits no GP when the phase point keeps the newest value of every
  decoded row (for example with no reduction, or PCA that keeps every component): it decodes
  with the exact linear map. Forecasts of such models change, as the decoder adds no noise. `save_predictive = true` throws for
  them, since the decoder then has no uncertainty of its own.

### The signal count sets `n_components`

- With `n_components` and `pratio` both unset (the new default), every reducer keeps as
  many components as its input has singular values above Gavish and Donoho's optimal hard
  threshold for an unknown noise level (IEEE Trans. Inf. Theory 60, 2014): the number of
  linear directions where the signal stands above white noise. Before, `pratio = 0.9` chose them.
  Pass `pratio = 0.9` for the old rule. Models that relied on the default change.
- `min_components` is removed. A signal count of 0 keeps 1 component, with a warning; set
  `n_components` to keep more.
- QuadGK is a new dependency (it was already loaded through Distributions).

### Estimated delays

- `Embedding(nothing; τ = nothing)` estimates `d` and `τ` for each row in `train`, with
  DelayEmbeddings.jl: `τ` from the first minimum of the self mutual information, `d` from
  Kennel's false nearest neighbours at that `τ`. Either one alone can be `nothing`; the
  other is then given. With both `nothing` the values are those of DelayEmbeddings'
  `optimal_separated_de(s, "fnn", "mi_min")`. `τ = 1` stays the default. The fitted values
  are in `emb.encoder.d` and `emb.encoder.τ`.
- DelayEmbeddings.jl 2.9 is a new dependency. The delay windows of DelayDynamics are tested
  bit-identical to its `genembed`.

### One `reduce` keyword

- `Embedding(d; reduce)` replaces `reduce_delay` and `reduce_phase`. A bare reducer reduces
  each delayed row alone, as `reduce_delay` did, and is the default (`PCAReducer()`). A pair
  `i => r` reduces row `i` alone. A pair `rows => r` with two or more rows reduces the
  stacked delay windows of those rows as one group, as a `reduce_phase` group did. A vector
  of pairs mixes both: `reduce = [1:2 => UMAPReducer(), 3 => PCAReducer()]`. A row is in one
  pair at most.
- Translate `reduce_delay = r` to `reduce = r`. Translate `reduce_delay = nothing,
  reduce_phase = r` to `reduce = rows => r`, with the data rows written out (a bare
  `reduce_phase` reducer took every row but the clock). `reduce_delay = nothing` alone is
  `reduce = nothing`.
- A reduction in two steps (a row alone, then the same row in a group) is removed: a row is
  reduced once. In our tests on Lorenz systems and flu data, the second step did not improve
  forecasts.
- Bare rows without a reducer (`reduce_delay = [1, 3]`, `reduce_phase = [1, 2]`) are
  removed: write the reducer. Nested groups with one reducer (`[[1, 2], [3]] => r`) are
  removed: write one pair for each group. A one-row group is now that row alone, not a
  warning; on a row with `d = 1` it is now an error.
- A group reads the standardized delay windows directly. Before, with a `Seasonal` row and
  no per-row reducer, each window coordinate was first given unit variance; such models
  change. `Encoder` has no `std_delay` field any more.
- For other settings that reduce in one step, the fitted encoder is bit-identical to the
  old one.
- The `Embedding` field `reduce` replaces `reduce_delay` and `reduce_phase`.

### A consensus of two embeddings is symmetric

- `procrustes` and `Consensus` of exactly two embeddings use the joint method for three or
  more. Before, the second was fitted to the first, so the result took the size of the first
  and changed with their order, and it shrank more when the two disagreed. A member that is a
  single point now throws a `DomainError`, as for three or more.

### Propagators couple their outputs

- The default `correlate` of `Propagator` is `ResidualCopula()`, not `nothing`. In phase space
  one new data value moves every phase coordinate at once, and independent draws made the
  forecast of `y` too narrow. Seeded forecasts of several data rows change. Set
  `correlate = nothing` for independent GPs. The default of `Decoder` is still `nothing`.

### Describe, then train

- `Embedding(d; τ, transform, bound, reduce)`,
  `Propagator(; space, mode, aggregator, dt, …)` and `Decoder(; predict, correlate, …)`
  are descriptions: they hold settings and no data. `train` fits them:
  `train(emb, y)`, `train(prop, emb, y)` (or `train(prop, emb)` for a phase propagator
  that reads no data) and `train(dec, emb, y)`. `train` never changes its arguments.
- The data constructors `Embedding(y, d, τ)`, `Propagator(z, y)`, `Propagator(z)`,
  `Propagator(emb, y)`, `Propagator(emb)`, `Decoder(z, y)` and `Decoder(emb, y)` are
  removed. A part trains only on a trained `Embedding`.
- `Propagator`, `Decoder` and `train` throw `DimensionMismatch` when `y` is neither the
  data the embedding was trained on nor its last `length(emb.z)` samples.
  Either form trains without a warning: the samples that only fill the first delay
  window are dropped silently.

### DelayMap replaces Dynamics

- `Dynamics` is renamed `DelayMap`. `DelayMap(Embedding(d), Propagator(; …)[, Decoder(; …)])`
  is a description, and `train(rule, y)` trains every part. `DelayMap(emb, prop[, dec])`
  of trained parts works as before. Descriptions and trained parts do not mix.
- The fitting constructor `Dynamics(y, d, τ; transform, bound, space, predict, embedding,
  propagator, decoder)` and its keyword boxes are removed. `AbstractDynamics` is removed.

### DynamicalSystems and SciML each follow their parent API

- `DynamicalSystem(rule, y0; z0, filter_phase, yt, t0, rng)` returns a
  `DelayDynamicalSystem <: DiscreteTimeDynamicalSystem` of one trajectory. Its state is the
  phase point: `current_state(ds)` is `z`, and `trajectory(ds, T[, u0]; Δt, Ttr, save_idxs,
  t0)` returns `(Z::StateSpaceSet, t)` of `z`, from the initial condition.
  `reinit!(ds[, y0]; t0, rng)` restarts it. `set_state!` and `ParallelDynamicalSystem`
  throw. Its docstring lists which analyses of `z` are valid.
- Forecasts of `y`, and ensembles, come only from SciML: `solve(DiscreteProblem(…))` and
  `solve(EnsembleProblem(…); trajectories, sampler, save_predictive, …)`. The
  `trajectories`, `ensemble` and `sampler` keywords of `DynamicalSystem`, and
  `current_state(ds).y`, are removed.
- Time is absolute: a rollout from `t0` steps at times `t0 + 1, t0 + 2, …`, and column `t`
  of `yt` is time `t`. Errors name the time, not the step.
- A data history is a `Matrix` or `StateSpaceSet`; a `Vector` is a phase point `z`. The
  flat-vector `y0` is removed. `z0` starts only a `filter_phase = false` system (the
  `NaN`-pattern `z0` override is removed); there, a `Vector` `z0` now works.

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
- `TransformedPropagator` and `TransformedDecoder` are removed. Set `transform` and `bound`
  on `Embedding`.
- Raw-unit forecast moments come from an ensemble solve: `mean`, `var` and `quantile` of
  `solve(EnsembleProblem(DiscreteProblem(rule, y0, 1)); trajectories)` replace the Monte
  Carlo `mean_and_var` of the removed wrappers. They differ from 0.1 in three ways: a `yt`
  value of a predicted row replaces the draw; Seasonal clock rows are not drawn; and a
  stochastic reducer, or `NaN` in `y0`, re-encodes the start per trajectory, so the moments
  also integrate over that randomness. Raw moments at a given `z` are no longer offered.
- `DelayMap(emb, prop[, dec])` no longer checks that the parts were trained with the
  embedding's transform. Train every part on the same embedding.

### Public names

- `fit(PaCMAP, X, n_components)`, `AbstractPaCMAPInit` and `AbstractConsensus` are removed:
  use `fit(PaCMAP(; n_components), X)`, `AbstractInit` and `AbstractConsensusStatistic`.
- These internal names are no longer public: `Encoder`, `JointPropagator`,
  `FinitePropagator`, `FiniteDecoder`, `FiniteMOGP`, `Predictor`, `PhaseInput`,
  `ExtendedInput`, `DataOutput`, `PhaseOutput`, `EnsembleDelaySummary`,
  `AbstractPropagator`, `AbstractDecoder`, `predict_step`, `predict_step!`,
  `make_step_cache`, `PaCMAPPairs`, `PaCMAPGraph`, `sample_pairs`, `SerialBackend`,
  `spatial_median`, `build_prior`, `build_post` and `build_het_post`. They stay public in
  their submodules where they belong to one.

### Dependencies and saved files

- Requires Julia 1.11 (and so does HeteroscedasticGPs). On Julia 1.10 the resolver
  installs Copulas 0.1, whose Gaussian copula fit fails when few points remain for it;
  HeteroscedasticGPs now requires Copulas 1.
- Requires SciMLBase 3 and QuasiMonteCarlo 0.5 (and Optim 2, through HeteroscedasticGPs). `DiscreteProblem` and
  `EnsembleProblem` follow SciMLBase 3.
- Seeded quasi-Monte Carlo rollouts differ from 0.1 (QuasiMonteCarlo 0.5 changed its
  Owen scrambling).
- UMAP.jl is replaced by `ManifoldApproximations` (UMAP, PaCMAP, LocalMAP).
- The former submodules `HeteroscedasticGPs`, `DiffusionMaps` and `ManifoldApproximations` are
  packages in `lib/` of this repository. Each loads alone (`using DiffusionMaps`), exports
  `fit`, and `DelayDynamics.DiffusionMaps` (and so on) still names it. DelayDynamics no
  longer depends directly on the packages only they use (Optim, Zygote, JLD2, …).
- `SurrogateReducer` is removed: pass `predict = NadarayaWatson(…)` to a reducer.
- `indim` and `outdim` of a `ManifoldApproximation` are removed: use `size(model)`.
- Files saved with JLD2 from 0.1 that hold a `Dynamics`, `Propagator` or `Decoder` do not
  load: their types changed.

### HeteroscedasticGPs

- `ImprovedMLHGP(; l_min = 0.5)` bounds each noise-GP lengthscale below by `l_min` times
  the median pairwise input spacing (also for `ResidualPCA`'s PC noise GPs), and its noise
  std is at least 1 % of the noise GP's global level. Without a user `l`, each lengthscale
  starts at its input's std. Numbers change: held-out log scores were not worse in any
  test case, and the dependence on the optimizer start mostly went away. Saved files keep
  `l_min`; files without it load with `l_min = 0`.
- `size(gp)` is `(P, D)`, the input and output dimensions, and replaces `indim`/`outdim`
  (also on `FiniteMOGP`, which has no `size`). HeteroscedasticGPs takes `fit` from StatsAPI.
- `build_prior`, `build_post` and `build_het_post` are no longer exported, and
  `default_optimizer`, `default_options`, `default_autodiff`, `default_sample_δmax` and
  `default_epistemic_δmax` are internal. Results are unchanged.
- A spec says how to fit. `fit(noise, X, y)` fits one output with a noise spec:
  `Homoscedastic`, `MLHGP` or `ImprovedMLHGP`. `fit(coupling, X, Y)` fits many outputs
  with a coupling spec: `Independent`, `ResidualPCA` or `ResidualCopula`. The noise spec
  holds the GP options (`kernel`, `init_params`, `jitter`, `max_jitter`, `optimizer`,
  `autodiff`, `iterations`, `g_tol`, `show_trace`) and checks them when it is built. A
  coupling spec holds its noise spec in `noise`; `nothing` gives `ImprovedMLHGP()`.
  `ResidualCopula(; family)` takes a copula type, such as `TCopula`.
- The forms `fit(HomoscedasticGP, …)`, `fit(HeteroscedasticGP, …; noise)`,
  `fit(IndependentMOGP, …)` and the `fit` keywords are removed. Results are unchanged.
- `Propagator` and `Decoder` take one `noise` spec in place of the nine GP keywords. The
  default is `ImprovedMLHGP(; kernel = Matern52Kernel())`, as before. For example,
  `Propagator(; iterations = 5)` is now
  `Propagator(; noise = ImprovedMLHGP(; kernel = Matern52Kernel(), iterations = 5))`. A
  `correlate` spec without its own `noise` uses this one; one with its own keeps it.
  `rows => Independent(; noise)` throws, because it cannot set the noise of some rows only.
- The noise and coupling specs are parametric types, and `Homoscedastic` is no longer a
  singleton: write `HeteroscedasticGP{T,P,<:MLHGP}`, not `HeteroscedasticGP{T,P,MLHGP}`.
  `MLHGP` checks `tol ≥ 0` and `ResidualPCA` checks `0 < pratio ≤ 1`.
- One input form, AbstractGPs' own: a vector of points (`ColVecs`, `RowVecs`, a vector of
  vectors, or a vector of reals for one-dimensional points), for `fit` and for `gp(x)`.
  One point `z` is `gp([z])`. Raw matrices, the point forms `gp(z)` and `gp(0.5)`, and
  `Normal(gp, z)` are removed. `FiniteMOGP` holds its points as `fgp.x::ColVecs`, not
  `fgp.X`.
- `marginals(gp(x))` of a multi-output GP gives the law of the `D` outputs at each point:
  a diagonal `MvNormal` (`IndependentMOGP`), an `MvNormal` (`ResidualPCAGP`), or a
  copula `Sampleable` (`ResidualCopulaGP`). Each has `mean`, `var`, `std`, `cov` and
  `rand`. Before, `marginals` gave the outputs at the first point only. `cov` and
  `mean_and_cov` on a `FiniteMOGP` are removed: use `cov.(marginals(fgp))`.
  HeteroscedasticGPs exports `marginals`. `FiniteMOGP` has a third type parameter, the
  type of its points.
- `Propagator` and `Decoder` fit a multi-output GP for every part; a part with one row is a
  one-model `IndependentMOGP`. Draws of parts with two or more rows are unchanged. Draws
  of one-row parts change at the last bit: a `Normal` draw used a fused multiply-add, and
  a one-row decoder fit summed its targets in another order. The second change is in the
  fit, so in rare cases the optimizer could reach another optimum; the checks found none. Models saved by an earlier
  version can hold single-output GPs: train them again.
- HeteroscedasticGPs no longer depends on MultivariateStats. `ResidualPCA` computes its PCA
  from the eigendecomposition of the residual covariance, with the same results. With at
  least as many outputs as kept residual points, MultivariateStats used an SVD instead.
  There, the results can differ at rounding level, and a loading can change sign: draws
  from a fixed seed then differ, but their distribution is the same.
- The `signal` of a `HeteroscedasticGP` is an internal posterior with the fields `ρ`, `θ`,
  `lml`, `kernel`, `X` and `y`, not a `HomoscedasticGP`.
- `save_gp` and `load_gp` are in a JLD2 package extension: load JLD2 (`using JLD2`) to use
  them. `load_gp` no longer reads files in the first storage format; fit those models again.

### DiffusionMaps fits one spec

- `fit(DiffusionMap(; n_components, bandwidth, alpha, t, n_neighbors, maxiter, tol, sigma),
  X)` returns a `DiffusionMapModel`. `DiffusionMap` is now the spec, not the fitted model;
  `fit(DiffusionMap, X; kwargs...)` is short for `fit(DiffusionMap(; kwargs...), X)`. The
  positional `n_components` and the `fit` keywords are removed.
- The kernel specs hold their bandwidth: `FixedBandwidth(; epsilon)` and
  `VariableBandwidth(; k0, beta, d, epsilon)`. They and `DiffusionMap` check their values
  when they are built.
- A `DiffusionMapModel` has `predict`, `size`, `eigvals` and `eigvecs`. `model.method` is
  the spec with every default resolved (`epsilon`, `alpha`, `d`, `n_neighbors`). `indim`,
  `outdim` and `eltype` are removed, and so are the fields `X`, `epsilon`, `alpha`,
  `bandwidth` and `state`: the options are in `model.method`, and `state` is now `pilot`
  (without `q0`). Use `eigvals`/`eigvecs` for `λ`/`Ψ`. DiffusionMaps no longer depends on
  MultivariateStats.
- `DiffusionMapReducer`'s `kwargs` are fields of `DiffusionMap`; `epsilon` goes in its
  `bandwidth`. Results are unchanged.

### ManifoldApproximations fits one spec

- `predict(model, X_new)` defaults to `rng = Xoshiro(42)`, a new one per call, in place of
  the global RNG. UMAP's `predict` on new points is now repeatable and no longer advances the
  global RNG; its numbers change once. (The seed is umap-learn's default `transform_seed`,
  not its random stream.) The other methods do not read `rng`.
- `fit(spec, X; rng)` fits a method, and `fit(Consensus(method, n; statistic, threaded), X;
  rng)` fits a consensus. `fit(M, X; kwargs...)` is short for `fit(M(; kwargs...), X)`, and
  its keywords are only fields of `M`. `fit` no longer takes `n_embeddings`, `statistic` or
  `threaded`, and PaCMAP's `pairs` and `snapshots` go only to `fit(PaCMAP(; …), X; …)`.
- `fit(NadarayaWatson(; n_neighbors, bandwidth), X, Y)` returns a `NadarayaWatsonModel`, and
  `predict(model, X_new)` evaluates it. `predict(model, X_new, NadarayaWatson())` and
  `NadarayaWatson(model)` are removed. The kernel mean works in the space of `X`: for a
  PaCMAP reducer this is now the raw delay windows, not PaCMAP's preprocessed space, so
  seeded results with `predict = NadarayaWatson(…)` on a PaCMAP reducer change slightly.
- `UMAPReducer`, `PaCMAPReducer` and `DiffusionMapReducer` now default to
  `predict = NadarayaWatson()`: new points get the kernel mean of the training embedding,
  fast and deterministic. Pass `predict = nothing` for the method's own map (UMAP's
  transform, PaCMAP's `predict`, the Nyström extension). Seeded results of these reducers
  change. In a 7-dataset forecast benchmark (2026-10), the kernel mean matched UMAP's and
  PaCMAP's own maps in accuracy at 70–500× faster encoding, and was mixed against Nyström.
- The `backend` and `distance` keywords of `PaCMAP` and `LocalMAP`, `SerialBackend`,
  `AbstractGradientBackend` (also from DelayDynamics' public names) and
  `eltype(::ManifoldApproximation)` are removed.
- `spatial_median` and `frobenius_median` are removed; the consensus uses one internal
  geometric median. Results are unchanged.
- `sample_pairs(m, X; rng)` takes the method and the raw data, and draws the pairs a fit of
  `m` on `X` optimizes; the old form took preprocessed data and pair counts. With `PCAInit`,
  `fit(m, X; pairs = sample_pairs(m, X; rng = copy(r)), rng = r)` equals `fit(m, X; rng = r)`
  (LocalMAP also draws from the `rng` of `fit`).
- `PaCMAPGraph` holds its preprocessing in one field, `preprocess`, in place of `center`,
  `xmin`, `xmax`, `basis` and `proj`, and has a type parameter for it.
