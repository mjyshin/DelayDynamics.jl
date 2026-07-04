## Aggregator strategies ##
#
# Typed singleton strategy objects controlling how multiple delay-lag
# predictive Gaussians are combined into one sample. Analogous to SciML
# algorithm objects (e.g. `Tsit5()`).
#
# `AbstractGaussianAggregator` marks strategies that collapse the K per-lag
# marginal Normals into a single Normal per output dimension (as opposed to
# `Mixture`, which samples natively/jointly from each GP to preserve
# cross-dimension correlation — see sample.jl:85-88). All `_rand_*` dispatch
# on this shared abstract type instead of duplicating one method per concrete
# collapsed-Gaussian strategy.

abstract type AbstractAggregator end
abstract type AbstractGaussianAggregator <: AbstractAggregator end

struct Mixture <: AbstractAggregator end
struct MomentMatching <: AbstractGaussianAggregator end
struct Wasserstein <: AbstractGaussianAggregator end
