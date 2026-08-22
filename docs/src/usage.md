# Usage

Julia matrices are column-major. This package stores the time series $\mathbf{y}_{1:N}$ as
a data matrix $Y \in \mathbb{R}^{M \times N}$, where each *column* is one sample in time.
You can work directly with this matrix. We recommend that you instead wrap the data in a
`StateSpaceSet` from [`DynamicalSystems.jl`](https://github.com/JuliaDynamics/DynamicalSystems.jl),
because this reduces ambiguity and avoids a runtime warning:

```julia
y = StateSpaceSet(Y')    # note the transpose
```

Now `y` is clearly a time series of length $N$, where each element has dimension $M$.

## Training the encoder

To learn the embedding into phase space, feed the data into an `Embedding` constructor.
Specify the delay embedding hyperparameters $d$ and $\tau$:

```julia
emb = Embedding(y, d, τ)
enc = emb.encoder
z = emb.z
```

The delay interval `τ` is optional. Its default value is 1.

There are two dimensionality-reduction stages. `reducer_delay` reduces each delay-embedded
variable independently; it fits one reducer per variable. `reducer_phase` then optionally
pools variables together into a shared phase space.

By default, `reducer_delay=PCAReducer()` (per-variable PCA) and `reducer_phase=nothing` (no
cross-variable pooling). Delay embedding is meant to reach *high* dimension for forecast
accuracy. Keeping each variable's phase space separate by default tends to give more
accurate forecasts than pooling everything into one global reduction. You can change
`reducer_delay` and `reducer_phase` to diffusion maps (`DMapReducer()`) or UMAP
(`UMAPReducer()`). You can also turn off either stage: set `reducer_delay=nothing` or
`reducer_phase=nothing`.

To pool specific variables together in `reducer_phase`, pass `vars_phase`. A flat vector or
range, for example `vars_phase=[1,3]` or `vars_phase=1:3`, pools those variables into
**one** group with one reducer.

To pool multiple *independent* groups at once, nest the groups. For example, if variables
1–2 correlate, 3–4 correlate, and 5 and 6 do not correlate with anything, write
`vars_phase=[[1,2],[3,4],[5],[6]]`. The shorthand `vars_phase=[1:2, 3:4, 5, 6]` means the
same thing; bare integers become singleton groups.

Pair each group with its own reducer. Pass a matching list, for example
`reducer_phase=[PCAReducer(pratio=0.9), PCAReducer(pratio=0.7)]`. Or pass a single reducer
spec to apply it to every group.

**Caution:** the flat-vs-nested distinction is silent; it does not raise an error.
`vars_phase=[5,6]` means one pooled group of two variables. It does not mean two
independent singleton groups. To get two independent singleton groups, write
`vars_phase=[[5],[6]]`.

The output `emb` is an `Embedding` with `.encoder` and `.z` fields. The `.z` field holds the
time series $\mathbf{z}_{1:n}$ in phase space. This is the result of applying the encoder
`enc` to the training data `y`:

```julia
z = predict(enc, y)
```

The result is a time series of length $n < N$, where each element has dimension $m$.

**Caution:** UMAP is a *stochastic* algorithm. Each call to `predict` gives different
results, even with a fixed encoder.

## Training the propagator

To train the propagator, feed the phase-space time series `z` and the raw series `y` to
the `Propagator` constructor. If `z` and `y` have different lengths, `y` must have at least
as many samples as `z`. The constructor keeps only the final samples of `y` needed to match
`z`'s length, and throws an error if `y` is shorter than `z`.

```julia
prop = Propagator(z, y)
dyn = Dynamics(emb, prop)
```

The dynamics are the composition of a propagator and an encoder:

```julia
dyn = Dynamics(y, d, τ)
```

## Solving via DynamicalSystems.jl API

```julia
sys = DynamicalSystem(dyn, y)
```

```julia
sys = DynamicalSystem(dyn, y; z0=z)
```

```julia
sol = trajectory(sys, h; trajectories=n_traj)
```

## Solving via SciML API

You can also solve this method with the `Problem` and `Solution` structures from
[`OrdinaryDiffEq.jl`](https://github.com/SciML/OrdinaryDiffEq.jl) and the wider SciML
ecosystem, instead of the `DynamicalSystems.jl` API. Both APIs give the same solution.

```julia
prob_disc = DiscreteProblem(dyn, y, (0, h); z0=z)
```

```julia
prob_ens = EnsembleProblem(prob_disc)
```

```julia
sol = solve(prob_ens; trajectories=n_traj)
```
