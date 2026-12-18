module DiffusionMaps

using Arpack: Arpack, eigs
using LinearAlgebra: LinearAlgebra, Diagonal, Symmetric, norm
using NearestNeighbors: NearestNeighbors, KDTree, allknn, knn
using SparseArrays: SparseArrays, sparse
using Statistics: Statistics, mean, median!

# `import` (not `using`) for functions we are *extending* with new methods.
import MultivariateStats: fit, predict, indim, outdim

include("types.jl")
include("fit.jl")
include("predict.jl")

export fit, predict, indim, outdim
export DiffusionMap
export AbstractBandwidth, FixedBandwidth, VariableBandwidth

end  # module DiffusionMaps
