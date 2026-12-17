module ManifoldApproximations

using LinearAlgebra: LinearAlgebra, Diagonal, Symmetric, dot, eigen, norm, svd
using NearestNeighbors: NearestNeighbors, BallTree, KDTree, allknn, knn
using Optimisers: Optimisers
using Random: Random, AbstractRNG
using Statistics: Statistics, mean, std

# `import` (not `using`) for functions we extend with new methods.
import StatsAPI: fit, predict

include("types.jl")
include("gradient.jl")
include("adam.jl")
include("pairs.jl")
include("fit.jl")
include("predict.jl")
include("procrustes.jl")

export PaCMAP
export PaCMAPPairs
export AbstractPaCMAPInit, PCAInit, RandomInit, GivenInit, ReferenceInit
export AbstractGradientBackend, SerialBackend
export sample_pairs
export procrustes, spatial_median
export AbstractConsensus, GeometricMedian, ArithmeticMean

# `_randint1` gets one more method in
# test/subpkg/ManifoldApproximations/support/pacmap_python_parity_rng.jl.

end  # module ManifoldApproximations
