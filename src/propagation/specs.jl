## Aggregator strategies ##
#
# Typed singleton strategy objects. They control how multiple delay-lag
# predictive Gaussians combine into one sample. This is similar to SciML
# algorithm objects (e.g. `Tsit5()`).
#
# `AbstractGaussianAggregator` marks strategies that collapse the K per-lag
# marginal Normals into a single Normal per output dimension. This differs
# from `Mixture`, which samples natively/jointly from each GP to preserve
# cross-dimension correlation (see predict.jl's joint GP sampler section, around
# `_sample_at_lag`/`_gp_sample`). All `_rand_*` methods
# dispatch on this shared abstract type. This avoids duplicating one method
# per concrete collapsed-Gaussian strategy.

abstract type AbstractAggregator end
abstract type AbstractGaussianAggregator <: AbstractAggregator end

struct Mixture <: AbstractAggregator end
struct MomentMatching <: AbstractGaussianAggregator end
struct Wasserstein <: AbstractGaussianAggregator end
