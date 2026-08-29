# DelayDynamics.jl

DelayDynamics.jl generates an ensemble of forecast trajectories from a time series.

- [Background](@ref): the delay-embedding and phase-space propagation model.
- [Usage](@ref): how to train the encoder and propagator, and solve with the
  DynamicalSystems.jl or SciML APIs.

The rest of this manual documents the public API, grouped by pipeline stage:

- [Encoding](@ref): delay embedding and dimensionality reduction.
- [Propagation](@ref): stochastic forward-stepping in phase/data space.
- [Decoding](@ref): mapping phase-space coordinates back to ambient data.
- [Dynamics](@ref): the stateful simulation engine and SciML/DynamicalSystems.jl interop.
- [Evaluation](@ref): forecast scoring (Weighted Interval Score).
- [Utilities](@ref): shared helpers.
- [DiffusionMaps](@ref), [ConsensusMAPs](@ref), [PaCMAPs](@ref), [HeteroscedasticGPs](@ref):
  the standalone subpackages.
