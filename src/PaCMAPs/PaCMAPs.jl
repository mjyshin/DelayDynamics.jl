module PaCMAPs

using LinearAlgebra
using NearestNeighbors
using Random
using Statistics

# `import` (not `using`) for functions we are *extending* with new methods.
import MultivariateStats: fit, predict, indim, outdim

include("rng.jl")

# `NumpyLegacyMT19937` and its draw functions are deliberately NOT exported. They are a
# parity/validation tool reached only via `random_state=` on `fit(PaCMAP, ...)` or directly
# in tests (`DelayDynamics.PaCMAPs.NumpyLegacyMT19937`) — see its docstring for why this is
# not the package's recommended RNG.

end  # module PaCMAPs
