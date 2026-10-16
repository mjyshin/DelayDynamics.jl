## Aggregator strategies ##
# Typed singleton strategy objects controlling how multiple delay-lag predictive
# Gaussians combine into one sample — similar to SciML algorithm objects (`Tsit5()`).
# `AbstractGaussianAggregator` marks strategies that collapse the K per-lag Normals into
# one; `Mixture` instead samples natively/jointly from each GP, to keep cross-dimension
# correlation (see predict.jl's `_rand_vec`).

"""
    AbstractAggregator

Supertype of the rules that combine a propagator's per-lag forecasts into one, passed as
`solve(prob, aggregator)` or `aggregator=…`: [`Mixture`](@ref), [`MomentMatching`](@ref),
[`Wasserstein`](@ref).
"""
abstract type AbstractAggregator end

"""
    AbstractGaussianAggregator <: AbstractAggregator

Supertype of the aggregators that collapse the per-lag predictive Normals of each row into
one Normal.
"""
abstract type AbstractGaussianAggregator <: AbstractAggregator end

"""
    Mixture()

Draw from the uniform mixture of the per-lag predictive distributions: one usable lag at
random, sampled jointly across rows. The default.
"""
struct Mixture <: AbstractAggregator end

"""
    MomentMatching()

The Normal with the mean and variance of the uniform per-lag mixture, per row.
"""
struct MomentMatching <: AbstractGaussianAggregator end

"""
    Wasserstein()

The Wasserstein-2 barycenter of the per-lag Normals, per row: mean of the means, mean of the
standard deviations (Agueh & Carlier 2011).
"""
struct Wasserstein <: AbstractGaussianAggregator end
