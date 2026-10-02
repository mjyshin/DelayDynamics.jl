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

A variable left out of the propagator's `prop` rows (the decoder's `decode` rows, for
`PhaseDynamics`) is not forecast. Its future values come from `yt` only, so `yt` must give a
finite value for it at every forecast step, or the forecast throws. If such a variable can be
unknown at some future step, keep it in `prop` (or `decode`), and give its known values in
`yt`; the model samples the rest.

This complete-case handling assumes gaps are ignorable (not systematically tied to the
state itself). A sensor that drops out specifically during extreme excursions violates
that assumption — the reducer and GP fits then never see that region of phase space, and
the heteroscedastic noise model can under-report predictive uncertainty there.

## Training the encoder

```julia
emb = Embedding(y, d, τ)
enc = emb.encoder
z = emb.z
```

`d` is the delay dimension. `τ` is the delay interval; it defaults to 1.

Encoding runs two stages:

- `reduce_delay` reduces each delay-embedded variable on its own.
- `reduce_phase` then pools variables into a shared phase space. It is off by default.

Defaults: `reduce_delay=PCAReducer()`, `reduce_phase=nothing`. Set either to `nothing` to
skip that stage. Each takes a reducer (all variables), a list of variables (reduced with
`PCAReducer()`), or `variables => reducer`. Use `DMapsReducer()` or `UMAPReducer()` instead
of `PCAReducer()` to reduce with diffusion maps or UMAP.

`reduce_delay` reduces each listed variable separately:

- `reduce_delay=[1, 3]` reduces variables 1 and 3, each with `PCAReducer()`.
- `reduce_delay=[1 => UMAPReducer(), 3 => PCAReducer()]` gives each variable its own reducer.

`reduce_phase` pools variables into groups:

- A flat list, e.g. `reduce_phase=[1,3]` or `1:3`, pools those variables into **one** group.
- A nested list, e.g. `reduce_phase=[[1,2],[3,4],[5],[6]]`, makes independent groups.
  `reduce_phase=[1:2, 3:4, 5, 6]` is shorthand for the same thing.
- `reduce_phase=[[1,2] => PCAReducer(pratio=0.9), [3,4] => PCAReducer(pratio=0.7)]` gives
  each group its own reducer, and `reduce_phase=[[1,2],[3,4]] => DMapsReducer()` gives the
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
