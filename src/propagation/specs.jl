## Aggregator strategies ##
# Typed singleton strategy objects controlling how multiple delay-lag predictive
# Gaussians combine into one sample — similar to SciML algorithm objects (`Tsit5()`).
# `AbstractGaussianAggregator` marks strategies that collapse the K per-lag Normals into
# one; `Mixture` instead samples natively/jointly from each GP, to keep cross-dimension
# correlation (see predict.jl's `_sample_at_lag`/`_gp_sample`).

abstract type AbstractAggregator end
abstract type AbstractGaussianAggregator <: AbstractAggregator end

struct Mixture <: AbstractAggregator end
struct MomentMatching <: AbstractGaussianAggregator end
struct Wasserstein <: AbstractGaussianAggregator end
