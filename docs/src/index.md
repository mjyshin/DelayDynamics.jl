# DelayDynamics.jl

Documentation for DelayDynamics.jl, a package for generating an ensemble of forecast
trajectories from time-series data. See the README for a full walkthrough of the
pipeline (delay embedding, dimensionality reduction, propagation, decoding, and solving).

The rest of this manual documents the public API, grouped by pipeline stage:

- [Encoding](@ref): delay embedding and dimensionality reduction.
- [Propagation](@ref): stochastic forward-stepping in phase/data space.
- [Decoding](@ref): mapping phase-space coordinates back to ambient data.
- [Dynamics](@ref): the stateful simulation engine and SciML/DynamicalSystems.jl interop.
- [Evaluation](@ref): forecast scoring (Weighted Interval Score).
- [Utilities](@ref): shared helpers.
- [DiffusionMaps](@ref), [ConsensusUMAPs](@ref), [HeteroscedasticGPs](@ref): the three
  standalone subpackages.
