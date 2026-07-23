# DelayDynamics

[![Build Status](https://github.com/mjyshin/DelayForecasts.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/mjyshin/DelayForecasts.jl/actions/workflows/CI.yml?query=branch%3Amain)

This Julia package 


## 1&ensp;Installation

Once you have installed [Julia](https://julialang.org/) (e.g., using [`juliaup`](https://github.com/JuliaLang/juliaup)), you can install this package from the Julia REPL by:

1. Pressing `]` to get to the Pkg REPL (and, optionally, activating your project-specific Julia environment)
2. Using the `dev` command (instead of `add` for registered packages)

```julia
(myenv) pkg> dev /path/to/DelayDynamics
```

You can alternatively run the following short script directly from the Julia REPL:

```julia
using Pkg
Pkg.develop("/path/to/DelayDynamics")
```

In both methods, *remember to replace the* `/path/to/` *with the actual path to this repository on your machine*! (You can drop the `/path/to/` if you place the package within `~/.julia/dev/`.) Also, you only have to do the above steps once (per project environment), after which you can use `using DelayDynamics` to load it, as with any other Julia package.


## 2&ensp;Background

One of the main products of our package is an *ensemble of trajectories* that are consistent with the "geometry" inherent in the past data. This is done in two steps, **(1)** encoding into phase space and **(2)** propagation within phase space.

### 2.1&ensp;Encoding

#### 2.1.1&ensp;Delay embedding

Our method is centered around a process called **delay embedding**, based on [Takens' embedding theorem](https://link.springer.com/chapter/10.1007/BFb0091924). We start with an $M$-dimensional, uniformly-spaced time series of length $N$, $\mathbf y_{1:N} \coloneqq \{\mathbf y(t)\}_{t=1}^N$ in the "data space" $\mathcal D \subseteq \mathbb R^M$. We delay embed $\mathbf y_{1:N}$ via the algorithm

$$\mathbf x(t) \equiv \mathbf x[\mathbf y_{1:t}] = [\mathbf y(t-(d-1)\tau), \dots, \mathbf y(t-2\tau), \mathbf y(t-\tau), \mathbf y(t)] \in \mathcal D^d \subseteq \mathbb R^{Md},$$

where $d$ is the delay dimension and $\tau$ is the delay interval. This results in a shorter (length $n < N$), $Md$-dimensional time series $\mathbf x_{1:n} \coloneqq \{\mathbf x(t+(d-1)\tau)\}_{t=1}^n$ in the "delay space".

#### 2.1.2&ensp;Dimensionality reduction

We hypothesize that most of the $Md$ dimensions are correlated and attempt to model noise. We therefore train an unsupervised manifold learning model to reduce the dimensions of an arbitrary point in the delay space:

$$\mathbf z(t) = \texttt{reduce}(\mathbf x(t) \vert \mathbf x_{1:n}) \in \mathcal P \subseteq \mathbb R^m$$

This package implements principal component analysis (PCA), uniform manifold approximation and projection (UMAP) and diffusion maps.

### 2.2&ensp;Propagation

The propagator 

$$\begin{aligned}
\hat y_i(t+1) \text{ and/or } \Delta\hat y_i(t) &= f_i(\mathbf z(t)) + \epsilon_i(\mathbf z(t)),\quad \text{for all } i=1, \dots, M, \\
\hat{\mathbf z}(t) &= \texttt{encode}(\hat{\mathbf y}(t) \vert \hat{\mathbf y}_{1:t-1}, \mathbf x_{1:n}),
\end{aligned}$$

where the encoder runs **(1)** delay embedding $\hat{\mathbf x}(t) = \mathbf x[\hat{\mathbf y}_{1:t}]$ then **(2)** dimensionality reduction $\hat{\mathbf z}(t) = \texttt{reduce}(\hat{\mathbf x}(t) \vert \mathbf x_{1:n})$.

This algorithm samples trajectories from the stochastic dynamics in phase space

$$\Delta\mathbf z(t) = \mathbf g(\mathbf z(t)) + \Delta\mathbf w(\mathbf z(t)).$$


## 3&ensp;Implementation

As Julia matrices are column-major, we will assume that the time series $\mathbf y_{1:N}$ are stored in the form of a data matrix $Y \in \mathbb R^{M \times N}$, where each *column* is a sample in time. While it is possible to keep working in this form, we strongly advise wrapping the data in a `StateSpaceSet` from [`DynamicalSystems.jl`](https://github.com/JuliaDynamics/DynamicalSystems.jl) to reduce ambiguitity:

```julia
y = StateSpaceSet(Y')    # note the transpose
```

Now, it is clear that `y` is a time series of length $N$, where each element is $M$-dimensional.

### 3.1&ensp;Training the encoder

To learn the embedding on to phase space, we simply feed the data into an `Embedding` constructor and specify the delay embedding hyperparameters $d$ and $\tau$:

```julia
emb = Embedding(y, d, τ)
enc = emb.encoder
z = emb.z
```

The delay interval `τ` is optional, with a default value of 1. There are two dimensionality-reduction stages: `reducer_delay` reduces each delay-embedded variable independently (one fitted reducer per variable), and `reducer_phase` optionally pools variables together into a shared phase space afterward. By default, `reducer_delay=PCAReducer()` (per-variable PCA) and `reducer_phase=nothing` (no cross-variable pooling) — delay embedding is meant to go to *high* dimension for forecast accuracy, and keeping each variable's phase space separate by default tends to give more accurate forecasts than pooling everything into one global reduction. We can change `reducer_delay`/`reducer_phase` to diffusion maps (`DMapReducer()`) or UMAP (`UMAPReducer()`), or turn either stage off with `reducer_delay=nothing`/`reducer_phase=nothing`.

To pool specific variables together in `reducer_phase`, pass `vars_phase`. A flat vector or range — `vars_phase=[1,3]`, `vars_phase=1:3` — pools those variables into **one** group with one reducer. To pool multiple *independent* groups at once (e.g. variables 1–2 correlate, 3–4 correlate, 5 and 6 don't), nest the groups: `vars_phase=[[1,2],[3,4],[5],[6]]`, or the equivalent shorthand `vars_phase=[1:2, 3:4, 5, 6]` (bare integers become singleton groups). Pair each group with its own reducer via a matching `reducer_phase=[PCAReducer(pratio=0.9), PCAReducer(pratio=0.7)]`, or pass a single reducer spec to broadcast it across every group. Note the flat-vs-nested distinction is silent, not an error: `vars_phase=[5,6]` is one pooled group of two variables, not two independent singleton groups — write `vars_phase=[[5],[6]]` for that.

The output `emb` is an `Embedding` with an `.encoder` and `.z` fields. The latter, the time series $\mathbf z_{1:n}$ in phase space, is effectively the result of applying the encoder `enc` on the training data `y`:

```julia
z = predict(enc, y)
```

which is a time series of length $n < N$ and each element is $m$-dimensional.

**NB:** UMAP is an inherently *stochastic* algorithm, which means every instance of `predict` will yield different results, even with a fixed encoder.

### 3.2&ensp;Training the propagator

To train the propagator, we feed the phase-space time series `z` and their associated raw series `y` (if they are of different lengths, we take the final elements) to the `Propagator` constructor.

```julia
prop = Propagator(z, y)
dyn = Dynamics(prop, enc)
```

The dynamics are simply the composition of a propagator and an encoder.

```julia
dyn = Dynamics(y, d, τ)
```

### 3.4&ensp;Solving via DynamicalSystems.jl API

```julia
sys = DynamicalSystem(dyn, y)
```

```julia
sys = DynamicalSystem(dyn, y; z0=z)
```

```julia
sol = trajectories(sys, h; trajectories=n_traj)
```

### 3.3&ensp;Solving via SciML API

Instead of using the `DynamicalSystems.jl` API, we can instead solve our method with the `Problem` and `Solution` structures familiar in [`OrdinaryDiffEq.jl`](https://github.com/SciML/OrdinaryDiffEq.jl) and the greater SciML ecosystem. In the end, they result in the same solution.

```julia
prob_disc = DiscreteProblem(dyn, y, (0, h); z0=z)
```

```julia
prob_ens = EnsembleProblem(prob_disc; trajectories=n_traj)
```

```julia
sol = solve(prob_ens)
```
