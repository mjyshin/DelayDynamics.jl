# Background

This package builds an ensemble of forecast trajectories from a time series. It works in
two steps: **(1)** encode the data into phase space, and **(2)** propagate the data forward
in phase space.

## Encoding into phase space

### Delay embedding

Delay embedding follows
[Takens' embedding theorem](https://link.springer.com/chapter/10.1007/BFb0091924). Take a
time series $\mathbf{y}_{1:N} := \{\mathbf{y}(t)\}_{t=1}^N$ of length $N$ and dimension $M$,
in the "data space" $\mathcal{D} \subseteq \mathbb{R}^M$. Build the delay-embedded series:

$$\mathbf{x}(t) \equiv \mathbf{x}[\mathbf{y}_{1:t}] = [\mathbf{y}(t-(d-1)\tau), \dots, \mathbf{y}(t-2\tau), \mathbf{y}(t-\tau), \mathbf{y}(t)] \in \mathcal{D}^d \subseteq \mathbb{R}^{Md},$$

$d$ is the delay dimension. $\tau$ is the delay interval. The result,
$\mathbf{x}_{1:n} := \{\mathbf{x}(t+(d-1)\tau)\}_{t=1}^n$, is a shorter time series: length
$n < N$, dimension $Md$, in the "delay space".

### Dimensionality reduction

The $Md$ delay-space dimensions are usually correlated and redundant. Fit an unsupervised
manifold-learning model to reduce them:

$$\mathbf{z}(t) = \texttt{reduce}(\mathbf{x}(t) \vert \mathbf{x}_{1:n}) \in \mathcal{P} \subseteq \mathbb{R}^m$$

This package supports three reduction methods: PCA, UMAP, and diffusion maps.

## Propagating trajectories

The propagator predicts each variable's next value, or its next change:

$$\begin{aligned}
\hat{y}_i(t+1) \text{ or } \Delta\hat{y}_i(t) &= f_i(\mathbf{z}(t)) + \epsilon_i(\mathbf{z}(t)), \quad \text{for each } i=1, \dots, M, \\
\hat{\mathbf{z}}(t) &= \texttt{encode}(\hat{\mathbf{y}}(t) \vert \hat{\mathbf{y}}_{1:t-1}, \mathbf{x}_{1:n}),
\end{aligned}$$

The encoder re-runs its two steps on this forecast: delay embedding, then dimensionality
reduction. Each step samples one trajectory from the stochastic dynamics in phase space:

$$\Delta\mathbf{z}(t) = \mathbf{g}(\mathbf{z}(t)) + \Delta\mathbf{w}(\mathbf{z}(t)).$$
