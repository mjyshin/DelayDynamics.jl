## Aggregator strategies ##
#
# Typed singleton strategy objects controlling how multiple delay-lag
# predictive Gaussians are combined into one sample. Analogous to SciML
# algorithm objects (e.g. `Tsit5()`).

abstract type AbstractAggregator end
struct GaussianMixtureModel <: AbstractAggregator end
struct MomentMatchedGaussian <: AbstractAggregator end
