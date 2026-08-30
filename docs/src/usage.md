# Usage

This package stores a time series as a matrix $Y \in \mathbb{R}^{M \times N}$. Each column
is one time sample. Wrap it in a `StateSpaceSet` from
[`DynamicalSystems.jl`](https://github.com/JuliaDynamics/DynamicalSystems.jl):

```julia
y = StateSpaceSet(Y')    # transpose: each row of Y becomes one sample
```

## Training the encoder

```julia
emb = Embedding(y, d, τ)
enc = emb.encoder
z = emb.z
```

`d` is the delay dimension. `τ` is the delay interval; it defaults to 1.

Encoding runs two stages:

- `reducer_delay` reduces each delay-embedded variable on its own.
- `reducer_phase` then pools variables into a shared phase space. It is off by default.

Defaults: `reducer_delay=PCAReducer()`, `reducer_phase=nothing`. Set either to `nothing` to
skip that stage. Use `DMapsReducer()` or `UMAPReducer()` instead of `PCAReducer()` to reduce
with diffusion maps or UMAP.

To pool variables, pass `vars_phase`:

- A flat list, e.g. `vars_phase=[1,3]` or `1:3`, pools those variables into **one** group.
- A nested list, e.g. `vars_phase=[[1,2],[3,4],[5],[6]]`, makes independent groups.
  `vars_phase=[1:2, 3:4, 5, 6]` is shorthand for the same thing.

**Caution:** `vars_phase=[5,6]` is one group of two variables, not two groups. Use
`vars_phase=[[5],[6]]` for two groups.

Pass one reducer per group to `reducer_phase`, e.g.
`[PCAReducer(pratio=0.9), PCAReducer(pratio=0.7)]`. Or pass a single reducer to use for
every group.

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
