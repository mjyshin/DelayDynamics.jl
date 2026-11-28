# Usage

This package stores a time series as a matrix $Y \in \mathbb{R}^{M \times N}$. Each column
is one time sample. Wrap it in a `StateSpaceSet` from
[`DynamicalSystems.jl`](https://github.com/JuliaDynamics/DynamicalSystems.jl):

```julia
y = StateSpaceSet(Y')    # transpose: each row of Y becomes one sample
```

## Missing data

A gap in `Y` is standardized to `NaN` at ingestion — pass it either as `NaN` directly, or
as `missing` (e.g. `Y = Matrix(df[:, vars])` from a `DataFrame`, which correctly uses
`missing` for gaps). Every entry point (`Embedding`, `Propagator`, `Decoder`, `Dynamics`)
accepts a `missing`-eltype matrix/`ColVecs`/`RowVecs`/vector-of-vectors and converts it
internally; `StateSpaceSet` itself has no such conversion, so build it from already-clean
data only. `nothing` is not a supported sentinel — use `missing` or `NaN`.

`NaN`-containing delay points are excluded from `reduce_delay`/`reduce_phase` fitting
(and come out as `NaN` phase coordinates); `NaN`-containing training pairs are excluded
from `Propagator`/`Decoder` GP fitting. For a multi-output fit, this exclusion is
complete-case *per output group* (independent vs. correlated) — a `NaN` confined to one
group's outputs doesn't cost the other group any training data, since the two groups fit
and are queried as separate GPs with no correctness reason to share training rows. Within
a group, exclusion is still joint across its outputs; a per-output refinement there is a
possible future improvement ([#12](https://github.com/mjyshin/DelayDynamics.jl/issues/12)).

At forecast time, a `NaN` lag in the initial condition degrades gracefully — the
propagator combines whichever lags remain informative, with one `@warn`, not an error. But
once a rollout step has no usable lag left for a given output variable, `trajectory`/
`step!` throws, naming that variable — a `NaN` written into the rolling buffer does not
clear on its own and can force every later step NaN too, so this is reported immediately
rather than silently propagated. This is checked per output, not only when every output is
simultaneously stuck, since a non-default aggregator (`MomentMatching`/`Wasserstein`) can
degrade one output independently of the others. A `yt` override supplying real data for
that step avoids the throw.

A variable left out of `predict` (see [`idxs_predicted`](@ref)) is not forecast. Its future
values come from `yt` only, so `yt` must give a finite value for it at every forecast step, or
the forecast throws. If such a variable can be unknown at some future step, keep it in
`predict`, and give its known values in `yt`; the model samples the rest.

This complete-case handling assumes gaps are ignorable (not systematically tied to the
state itself). A sensor that drops out specifically during extreme excursions violates
that assumption — the reducer and GP fits then never see that region of phase space, and
the heteroscedastic noise model can under-report predictive uncertainty there.

## Data transforms

Give the raw data to every constructor. Use the `transform` keyword of `Embedding` (or of the
from-data `Dynamics`) to choose a transform for each variable:

```julia
emb = Embedding(y, d; transform = log)                        # every variable
emb = Embedding(y, d; transform = 2 => log)                   # variable 2 only
emb = Embedding(y, d; transform = [[1, 3] => asinh, 2 => log])
```

The grammar is the same as for `reduce_delay`. Variable `i` becomes `f(y / sᵢ)`, where `sᵢ`
is the standard deviation of its training data. This puts a transform with its own scale,
such as `asinh`, at the scale of the data, in any units. It changes nothing for `log` or a
power. For data with zeros, use `asinh`, not `log`.

`Propagator(emb, y)` and `Decoder(emb, y)` use the transform of `emb`. A `Dynamics` built
from them takes raw `y0` and `yt`, and returns forecasts in raw units. To fit a decoder, or a
propagator on a contiguous series, from your own `(z, y)`, pass `transform = emb.encoder.transform`: the
fit reuses that transform, and a `Dynamics` with `emb` accepts it. Quantiles, the
median and `wis` of a raw forecast are exact. Compute a raw mean or variance from the
samples, not by mapping a transformed mean back.

A function must be finite and increasing or decreasing on the training data. To
invert it, the package uses the inverse that
[InverseFunctions.jl](https://github.com/JuliaMath/InverseFunctions.jl) knows (for `log`,
`asinh`, `sqrt`, …), or one you give with `setinverse(f, finv)`. For any other function,
such as `x -> asinh(10x)`, it finds the inverse numerically. A forecast value outside the
range of the function becomes `NaN`, with a warning.

Use `bound` for data with known limits, such as counts (`≥ 0`) or proportions (`0` to `1`):

```julia
emb = Embedding(y, d; transform = asinh, bound = 0)            # every variable ≥ 0
emb = Embedding(y, d; bound = [1:3 => 0, 4 => (0, 1)])          # no transform needed
```

A number is a lower bound and `(lo, hi)` gives both. Every forecast sample is clamped to
the bounds inside the rollout, so a bounded variable never goes past them. This is
censoring: the probability past a bound becomes a point mass at it. Quantiles, the median
and `wis` stay exact. Training data, `y0` and `yt` outside a bound throw an error. A
`transform` also clamps at the edge of its own domain (for example `sqrt` at 0), so a
forecast stays where it can be mapped back to raw units.

### Seasonal clocks

A clock row, such as the day or week number, enters as known seasonal covariates. Mark it
with `Seasonal`:

```julia
emb = Embedding(y, d; transform = [1 => log, 2 => Seasonal([7, 365.25])])  # daily t
emb = Embedding(y, d; transform = 2 => Seasonal(365.25 / 7))               # weekly t
```

Each period `T` turns `t` into `cos(2πt/T)` and `sin(2πt/T)` (with `harmonics = K`, also
the multiples `2πkt/T` up to `K`). Use a uniform clock in the units of `period`; for dates,
`t = Dates.value.(dates .- origin)` gives days. The clock row takes no delay and no bound,
and it is never forecast: `Propagator(emb, y)` and `Decoder(emb, y)` leave it out, and each
rollout step adds `increment` (default 1) to it. You do not need to give it in `yt`. A
finite `yt` value for the row resets the clock, and it continues from there.

## Training the encoder

```julia
emb = Embedding(y, d, τ)
enc = emb.encoder
z = emb.z
```

`d` is the delay dimension. `τ` is the delay interval; it defaults to 1. Each takes one
`Int` for every variable, one `Int` per variable, or `variables => k` pairs. Variables that
the pairs do not name get 1, and a variable with `d = 1` is not delayed:

```julia
emb = Embedding(y, 3)                         # every variable, d = 3
emb = Embedding(y, [2, 2, 1, 5])              # one d per variable
emb = Embedding(y, [1:2 => 2, 4 => 5])        # the same as [2, 2, 1, 5]
emb = Embedding(y, 3, [1:2 => 2])             # τ = 2 for variables 1 and 2
```

Encoding runs two stages:

- `reduce_delay` reduces each delay-embedded variable on its own.
- `reduce_phase` then pools variables into a shared phase space. It is off by default.

Defaults: `reduce_delay=PCAReducer()`, `reduce_phase=nothing`. Set either to `nothing` to
skip that stage. Each takes a reducer (all variables), a list of variables (reduced with
`PCAReducer()`), or `variables => reducer`. Use `DiffusionMapReducer()` or `UMAPReducer()` instead
of `PCAReducer()` to reduce with diffusion maps or UMAP.

`reduce_delay` reduces each listed variable separately:

- `reduce_delay=[1, 3]` reduces variables 1 and 3, each with `PCAReducer()`.
- `reduce_delay=[1 => UMAPReducer(), 3 => PCAReducer()]` gives each variable its own reducer.

`reduce_phase` pools variables into groups:

- A flat list, e.g. `reduce_phase=[1,3]` or `1:3`, pools those variables into **one** group.
- A nested list, e.g. `reduce_phase=[[1,2],[3,4],[5],[6]]`, makes independent groups.
  `reduce_phase=[1:2, 3:4, 5, 6]` is shorthand for the same thing.
- `reduce_phase=[[1,2] => PCAReducer(pratio=0.9), [3,4] => PCAReducer(pratio=0.7)]` gives
  each group its own reducer, and `reduce_phase=[[1,2],[3,4]] => DiffusionMapReducer()` gives the
  groups one shared reducer.

**Caution:** `reduce_phase=[5,6]` is one group of two variables, not two groups. Use
`reduce_phase=[[5],[6]]` for two groups. The same pair, `[5,6] => r`, means two separate
reductions in `reduce_delay` but one pooled group in `reduce_phase`.

`emb.z` holds the phase-space time series. It comes from applying `enc` to `y`:

```julia
z = predict(enc, y)
```

**Caution:** UMAP is stochastic. Each call to `predict` gives a different result, even with
the same encoder.

UMAP and PaCMAP place each new point by optimization, so `predict` is slow, and a UMAP
encoder is not safe with `ensemble = EnsembleThreads()` (see `uses_umap`).
`SurrogateReducer(UMAPReducer(n_transforms = 5))` embeds the training windows once, at fit
time. After that, `predict` is a weighted mean of the embeddings of the nearest training
windows: fast, deterministic, safe to run on threads, and always inside the convex hull of
the training embeddings. It works with any reducer.

## Training the propagator

```julia
prop = Propagator(z, y)
dyn = Dynamics(emb, prop)
```

`y` must have at least as many samples as `z`. `Propagator` keeps only the samples of `y`
needed to match `z`'s length.

`Dynamics` combines a propagator and an encoder. You can also fit both at once:

```julia
dyn = Dynamics(y, d, τ)
```

## Solving via DynamicalSystems.jl

```julia
sys = DynamicalSystem(dyn, y)
sys = DynamicalSystem(dyn, y; z0=z)
sol = trajectory(sys, h; trajectories=n_traj)
```

## Solving via SciML

The SciML API gives the same result.

```julia
prob_disc = DiscreteProblem(dyn, y, (0, h); z0=z)
prob_ens = EnsembleProblem(prob_disc)
sol = solve(prob_ens; trajectories=n_traj)
```

## Fewer trajectories: quasi-Monte Carlo

Two keywords reach a given accuracy of the forecast bands with fewer trajectories. They
work alone or together.

| Keyword | Method | What it changes |
|---|---|---|
| `sampler` (in `DynamicalSystem`, `trajectory`, `solve`) | randomized quasi-Monte Carlo | how the trajectories draw their random numbers |
| `save_predictive = true` (in `trajectory`, `solve`) | conditional Monte Carlo | how the bands of `y` come from the trajectories |

`sampler` takes a QuasiMonteCarlo.jl sampler. The default is Owen-scrambled Sobol points,
a randomized quasi-Monte Carlo set: trajectory `k` takes its draws from point `k` of the
set, which covers the draws more evenly than i.i.d. draws, most of all at short horizons.
A power-of-2 number of trajectories gives the best accuracy. The point set has at most 2^18
entries, points × coordinates (about 250 MB and 0.25 s per call), or one coordinate when
there are more points, and at most 21201 coordinates for Sobol. So a large ensemble takes it
for its first draws only; later draws are i.i.d., which keeps the bands unbiased.
`RandomSample()` draws i.i.d. from `rng`. DelayDynamics exports `RandomSample`,
`SobolSample` and `OwenScramble`; load QuasiMonteCarlo for its other samplers, which take the number of trajectories as it is (for
`FaureSample`, it must be a multiple of a power of its base).

```julia
sys = DynamicalSystem(dyn, y; rng = Xoshiro(1))                            # scrambled Sobol
sol = trajectory(sys, h; trajectories = 1024)
sol = trajectory(sys, h; trajectories = 1024, sampler = RandomSample())   # i.i.d. this once
sol = solve(prob_ens; trajectories = 1024, rng = Xoshiro(1))
```

`rng` seeds everything, including the scrambling when the sampler's own `rng` is left at
its default, so the same seeded `rng` replays a rollout. `step!` without `trajectory` draws
i.i.d. Draws that need raw bits (for example a Student-t copula with `ν < 2`) come from the
trajectory's own rng: they stay unbiased but take no part in the point set.

With `save_predictive = true`, each trajectory also keeps the Normals it draws each forecast
row from at each step. `quantile`, `median`, `wis` and `plot` then take the bands of `y` from
the mixture of these over trajectories: exact at the first step when all trajectories start
from one state (no `NaN` in `y0`, a deterministic encoder), and with fewer trajectories for
a given accuracy later. `mean`, `var` and the bands of `z` still use the trajectories'
values. Each step then predicts every `Mixture` candidate, not only the drawn one, and the
solution stores components × forecast rows × saved times × trajectories means and standard
deviations (about 12 MB for 2048 trajectories, 20 steps, 3 rows and 6 components), so use
it with the smaller trajectory counts it allows. It pays most at short horizons with few
`Mixture` candidates; at long horizons with many candidates, a `sampler` alone can be faster
for the same accuracy.

```julia
sol = trajectory(sys, h; trajectories = 256, save_predictive = true)
quantile(sol, 0.05)
wis(sol, y_true)                    # WIS in data units
wis(sol, y_true; transform = log)   # on the log scale: relative errors (must be monotone)
```

## Plotting

With Plots.jl loaded, `plot` draws a solution or an embedding. All other Plots
keywords pass through.

```julia
using Plots
plot(sol)                                  # y: median and 50%/90% quantile bands
plot(sol, :z; idxs=(1, 2), samples=20)     # phase coordinates, with 20 trajectories
plot(sol; intervals=0.9, transform=log)    # one band, on a log scale
plot(emb; idxs=1)                          # z₁ against t, last sample at t = 0
plot(emb; idxs=(1, 2), tgrad=:viridis)     # 2D phase path, coloured by t
plot(emb; tgrad=true, talpha=true)         # 3D phase path, coloured and faded by t
plot(emb; idxs=(1, 2), tarrow=0.1)         # 2D phase path, arrowheads on 10% of segments
```

| Keyword | `plot(sol)` | `plot(emb)` |
|:--|:--|:--|
| `idxs` | variables to plot (default all) | 1, 2 or 3 phase coordinates |
| `t0` | time of the first saved step | time of the last sample |
| `intervals` | coverages of the quantile bands, default `(0.5, 0.9)` | |
| `samples` | number of trajectories to draw | |
| `transform` | map applied to each trajectory before the quantiles | |
| `tgrad` | | colour by time; `true` or a gradient |
| `talpha` | | fade from transparent to opaque in time |
| `tarrow` | | share of segments with an arrowhead in the direction of time (2D or 3D); `true` is all, or a number from 0 to 1 |

A forecast starts at `t = 0`, so with the same `t0`, `plot!(sol, :z)` continues
`plot(emb; idxs=1)`. Overlay observed data with `plot!`. For pair plots of the embedding,
use StatsPlots.jl:

```julia
using StatsPlots
cornerplot(Matrix(emb.z); label=["z₁", "z₂", "z₃"])
```

The full keyword lists are in the docstrings: `?DelayDynamics.RecipesBase.apply_recipe`.
