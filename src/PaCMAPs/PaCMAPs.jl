module PaCMAPs

using LinearAlgebra
using NearestNeighbors
using Optimisers
using Random
using Statistics

# `import` (not `using`) for functions we are *extending* with new methods.
import MultivariateStats: fit, predict, indim, outdim

include("types.jl")
include("rng.jl")
include("gradient.jl")
include("adam.jl")
include("pairs.jl")

export PaCMAPPairs
export PaCMAPInit, PCAInit, RandomInit, GivenInit, ReferenceInit
export GradientBackend, SerialBackend, ThreadedBackend
export sample_pairs

# `NumpyLegacyMT19937` and its draw functions are deliberately NOT exported. They are a
# parity/validation tool reached only via `random_state=` on `fit(PaCMAP, ...)` or directly
# in tests (`DelayDynamics.PaCMAPs.NumpyLegacyMT19937`) — see its docstring for why this is
# not the package's recommended RNG.
#
# `_pacmap_grad!`, `_phase_weights`, `_adam_state`/`_adam_step!`, `_preprocess`, and the
# individual sampler internals are also not yet exported — they are internal, reachable in
# tests via qualified names, until `fit` itself lands (see the module docstring / plan
# sequencing).

end  # module PaCMAPs
