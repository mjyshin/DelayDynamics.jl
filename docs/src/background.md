# Background

This package produces an ensemble of trajectories that match the "geometry" in past data.
It does this in two steps: **(1)** encode the data into phase space, and **(2)** propagate
the data within phase space.

## Encoding into phase space

### Delay embedding

This method centers on a process called **delay embedding**, based on
[Takens' embedding theorem](https://link.springer.com/chapter/10.1007/BFb0091924). Start
with an $M$-dimensional, uniformly-spaced time series of length $N$,
$\mathbf{y}_{1:N} := \{\mathbf{y}(t)\}_{t=1}^N$, in the "data space"
$\mathcal{D} \subseteq \mathbb{R}^M$. Delay embed $\mathbf{y}_{1:N}$ with this algorithm:

$$\mathbf{x}(t) \equiv \mathbf{x}[\mathbf{y}_{1:t}] = [\mathbf{y}(t-(d-1)\tau), \dots, \mathbf{y}(t-2\tau), \mathbf{y}(t-\tau), \mathbf{y}(t)] \in \mathcal{D}^d \subseteq \mathbb{R}^{Md},$$

Here, $d$ is the delay dimension and $\tau$ is the delay interval. The result is a shorter
time series, $\mathbf{x}_{1:n} := \{\mathbf{x}(t+(d-1)\tau)\}_{t=1}^n$, of length $n < N$
and dimension $Md$, in the "delay space".

### Dimensionality reduction

Most of the $Md$ dimensions are likely correlated with each other and redundant. To reduce
them, train an unsupervised manifold learning model. This model reduces the dimensions of
any point in the delay space:

$$\mathbf{z}(t) = \texttt{reduce}(\mathbf{x}(t) \vert \mathbf{x}_{1:n}) \in \mathcal{P} \subseteq \mathbb{R}^m$$

This package implements three reduction methods: principal component analysis (PCA),
uniform manifold approximation and projection (UMAP), and diffusion maps.

## Propagating trajectories

The propagator is:

$$\begin{aligned}
\hat{y}_i(t+1) \text{ and/or } \Delta\hat{y}_i(t) &= f_i(\mathbf{z}(t)) + \epsilon_i(\mathbf{z}(t)),\quad \text{for all } i=1, \dots, M, \\
\hat{\mathbf{z}}(t) &= \texttt{encode}(\hat{\mathbf{y}}(t) \vert \hat{\mathbf{y}}_{1:t-1}, \mathbf{x}_{1:n}),
\end{aligned}$$

Here, the encoder runs two steps: **(1)** delay embedding,
$\hat{\mathbf{x}}(t) = \mathbf{x}[\hat{\mathbf{y}}_{1:t}]$, then **(2)** dimensionality
reduction, $\hat{\mathbf{z}}(t) = \texttt{reduce}(\hat{\mathbf{x}}(t) \vert \mathbf{x}_{1:n})$.

This algorithm samples trajectories from the stochastic dynamics in phase space:

$$\Delta\mathbf{z}(t) = \mathbf{g}(\mathbf{z}(t)) + \Delta\mathbf{w}(\mathbf{z}(t)).$$
