module PaCMAPs

using LinearAlgebra
using NearestNeighbors
using Optimisers
using Random
using Statistics

# `import` (not `using`) for functions we are *extending* with new methods.
import MultivariateStats: fit, predict, indim, outdim

include("types.jl")
include("gradient.jl")
include("adam.jl")
include("pairs.jl")
include("fit.jl")
include("predict.jl")

export PaCMAP
export PaCMAPPairs
export PaCMAPInit, PCAInit, RandomInit, GivenInit, ReferenceInit
export GradientBackend, SerialBackend
export sample_pairs

# `_pacmap_grad!`, `_phase_weights`, `_adam_state`/`_adam_step!`, `_preprocess`, `_randint1`,
# and the individual sampler internals are also not exported — internal, reachable in tests
# via qualified names. `_randint1` has one method defined outside this module: a
# `NumpyLegacyMT19937` overload lives in `test/subpkg/support/pacmap_python_parity_rng.jl`,
# the reference-package-bit-exact validation path that lives entirely in test code — see that
# file's header comment for why nothing under `src/` needs a Python-parity RNG.

end  # module PaCMAPs
