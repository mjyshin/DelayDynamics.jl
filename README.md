# DelayDynamics

[![Build Status](https://github.com/mjyshin/DelayDynamics.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/mjyshin/DelayDynamics.jl/actions/workflows/CI.yml?query=branch%3Amain)

This Julia package generates an ensemble of forecast trajectories from time-series data.

## 1&ensp;Installation

First, install [Julia](https://julialang.org/). You can use [`juliaup`](https://github.com/JuliaLang/juliaup) to do this.

Then, install this package from the Julia REPL. Use one of these two methods.

**Method 1:** Use the Pkg REPL.

1. Press `]` to open the Pkg REPL. You can first activate your project-specific Julia environment.
2. Run the `dev` command. Do not use `add`, because this package is not registered.

```julia
(myenv) pkg> dev /path/to/DelayDynamics
```

**Method 2:** Run this script directly from the Julia REPL.

```julia
using Pkg
Pkg.develop("/path/to/DelayDynamics")
```

For both methods, replace `/path/to/` with the actual path to this repository on your machine. If you place the package in `~/.julia/dev/`, you can drop the `/path/to/` prefix. You only need to do this once per project environment. After that, load the package with `using DelayDynamics`, the same as any other Julia package.

## 2&ensp;Background

This package produces an ensemble of trajectories that match the "geometry" in past data. It does this in two steps: **(1)** encode the data into phase space, and **(2)** propagate the data within phase space.

### 2.1&ensp;Encoding

#### 2.1.1&ensp;Delay embedding

This method centers on a process called **delay embedding**, based on [Takens' embedding theorem](https://link.springer.com/chapter/10.1007/BFb0091924). Start with an $M$-dimensional, uniformly-spaced time series of length $N$ in the "data space" $\mathcal{D} \subseteq \mathbb{R}^M$:

$$\mathbf{y}_{1:N} := \\{\mathbf{y}(t)\\}_{t=1}^N.$$

Delay embed $\mathbf{y}_{1:N}$ with this algorithm:

$$\mathbf{x}(t) \equiv \mathbf{x}[\mathbf{y}_{1:t}] = [\mathbf{y}(t-(d-1)\tau), \dots, \mathbf{y}(t-2\tau), \mathbf{y}(t-\tau), \mathbf{y}(t)] \in \mathcal{D}^d \subseteq \mathbb{R}^{Md},$$

Here, $d$ is the delay dimension and $\tau$ is the delay interval. The result is a shorter time series of length $n < N$ and dimension $Md$, in the "delay space":

$$\mathbf{x}_{1:n} := \\{\mathbf{x}(t+(d-1)\tau)\\}_{t=1}^n.$$

#### 2.1.2&ensp;Dimensionality reduction

Most of the $Md$ dimensions are likely correlated with each other and redundant. To reduce them, train an unsupervised manifold learning model. This model reduces the dimensions of any point in the delay space:

$$\mathbf{z}(t) = \texttt{reduce}(\mathbf{x}(t) \vert \mathbf{x}_{1:n}) \in \mathcal{P} \subseteq \mathbb{R}^m$$

This package implements three reduction methods: principal component analysis (PCA), uniform manifold approximation and projection (UMAP), and diffusion maps.

### 2.2&ensp;Propagation

The propagator is:

$$\begin{aligned}
\hat{y}_i(t+1) \text{ and/or } \Delta\hat{y}_i(t) &= f_i(\mathbf{z}(t)) + \epsilon_i(\mathbf{z}(t)),\quad \text{for all } i=1, \dots, M, \\\\
\hat{\mathbf{z}}(t) &= \texttt{encode}(\hat{\mathbf{y}}(t) \vert \hat{\mathbf{y}}_{1:t-1}, \mathbf{x}_{1:n}),
\end{aligned}$$

Here, the encoder runs two steps: **(1)** delay embedding, then **(2)** dimensionality reduction:

$$\begin{aligned}
\hat{\mathbf{x}}(t) &= \mathbf{x}[\hat{\mathbf{y}}_{1:t}], \\\\
\hat{\mathbf{z}}(t) &= \texttt{reduce}(\hat{\mathbf{x}}(t) \vert \mathbf{x}_{1:n}).
\end{aligned}$$

This algorithm samples trajectories from the stochastic dynamics in phase space:

$$\Delta\mathbf{z}(t) = \mathbf{g}(\mathbf{z}(t)) + \Delta\mathbf{w}(\mathbf{z}(t)).$$

## 3&ensp;Implementation

Julia matrices are column-major. This package stores the time series $\mathbf{y}_{1:N}$ as a data matrix $Y \in \mathbb{R}^{M \times N}$, where each *column* is one sample in time. You can work directly with this matrix. We recommend that you instead wrap the data in a `StateSpaceSet` from [`DynamicalSystems.jl`](https://github.com/JuliaDynamics/DynamicalSystems.jl), because this reduces ambiguity and avoids a runtime warning:

```julia
y = StateSpaceSet(Y')    # note the transpose
```

Now `y` is clearly a time series of length $N$, where each element has dimension $M$.

### 3.1&ensp;Training the encoder

To learn the embedding into phase space, feed the data into an `Embedding` constructor. Specify the delay embedding hyperparameters $d$ and $\tau$:

```julia
emb = Embedding(y, d, τ)
enc = emb.encoder
z = emb.z
```

The delay interval `τ` is optional. Its default value is 1.

There are two dimensionality-reduction stages. `reducer_delay` reduces each delay-embedded variable independently; it fits one reducer per variable. `reducer_phase` then optionally pools variables together into a shared phase space.

By default, `reducer_delay=PCAReducer()` (per-variable PCA) and `reducer_phase=nothing` (no cross-variable pooling). Delay embedding is meant to reach *high* dimension for forecast accuracy. Keeping each variable's phase space separate by default tends to give more accurate forecasts than pooling everything into one global reduction. You can change `reducer_delay` and `reducer_phase` to diffusion maps (`DMapReducer()`) or UMAP (`UMAPReducer()`). You can also turn off either stage: set `reducer_delay=nothing` or `reducer_phase=nothing`.

To pool specific variables together in `reducer_phase`, pass `vars_phase`. A flat vector or range, for example `vars_phase=[1,3]` or `vars_phase=1:3`, pools those variables into **one** group with one reducer.

To pool multiple *independent* groups at once, nest the groups. For example, if variables 1–2 correlate, 3–4 correlate, and 5 and 6 do not correlate with anything, write `vars_phase=[[1,2],[3,4],[5],[6]]`. The shorthand `vars_phase=[1:2, 3:4, 5, 6]` means the same thing; bare integers become singleton groups.

Pair each group with its own reducer. Pass a matching list, for example `reducer_phase=[PCAReducer(pratio=0.9), PCAReducer(pratio=0.7)]`. Or pass a single reducer spec to apply it to every group.

**Caution:** the flat-vs-nested distinction is silent; it does not raise an error. `vars_phase=[5,6]` means one pooled group of two variables. It does not mean two independent singleton groups. To get two independent singleton groups, write `vars_phase=[[5],[6]]`.

The output `emb` is an `Embedding` with `.encoder` and `.z` fields. The `.z` field holds the time series $\mathbf{z}_{1:n}$ in phase space. This is the result of applying the encoder `enc` to the training data `y`:

```julia
z = predict(enc, y)
```

The result is a time series of length $n < N$, where each element has dimension $m$.

**Caution:** UMAP is a *stochastic* algorithm. Each call to `predict` gives different results, even with a fixed encoder.

### 3.2&ensp;Training the propagator

To train the propagator, feed the phase-space time series `z` and the raw series `y` to the `Propagator` constructor. If `z` and `y` have different lengths, `y` must have at least as many samples as `z`. The constructor keeps only the final samples of `y` needed to match `z`'s length, and throws an error if `y` is shorter than `z`.

```julia
prop = Propagator(z, y)
dyn = Dynamics(emb, prop)
```

The dynamics are the composition of a propagator and an encoder:

```julia
dyn = Dynamics(y, d, τ)
```

### 3.3&ensp;Solving via DynamicalSystems.jl API

```julia
sys = DynamicalSystem(dyn, y)
```

```julia
sys = DynamicalSystem(dyn, y; z0=z)
```

```julia
sol = trajectory(sys, h; trajectories=n_traj)
```

### 3.4&ensp;Solving via SciML API

You can also solve this method with the `Problem` and `Solution` structures from [`OrdinaryDiffEq.jl`](https://github.com/SciML/OrdinaryDiffEq.jl) and the wider SciML ecosystem, instead of the `DynamicalSystems.jl` API. Both APIs give the same solution.

```julia
prob_disc = DiscreteProblem(dyn, y, (0, h); z0=z)
```

```julia
prob_ens = EnsembleProblem(prob_disc)
```

```julia
sol = solve(prob_ens; trajectories=n_traj)
```
