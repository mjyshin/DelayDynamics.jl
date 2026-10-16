module PaCMAPs

using LinearAlgebra: LinearAlgebra, Diagonal, svd
using NearestNeighbors: NearestNeighbors, BallTree, KDTree, allknn, knn
using Optimisers: Optimisers
using Random: Random, AbstractRNG
using Statistics: Statistics, mean, std

import MultivariateStats: fit, predict, indim, outdim

include("types.jl")
include("gradient.jl")
include("adam.jl")
include("pairs.jl")
include("fit.jl")
include("predict.jl")

export PaCMAP
export PaCMAPPairs
export AbstractPaCMAPInit, PCAInit, RandomInit, GivenInit, ReferenceInit
export AbstractGradientBackend, SerialBackend
export sample_pairs

# `_randint1` gets one more method in test/subpkg/support/pacmap_python_parity_rng.jl.

end  # module PaCMAPs
