module DiffusionMaps

using Arpack
using LinearAlgebra
using NearestNeighbors
using SparseArrays
using Statistics

# `import` (not `using`) for functions we are *extending* with new methods.
import MultivariateStats: fit, predict, indim, outdim

include("types.jl")
include("fit.jl")
include("predict.jl")

export DiffusionMap            # abstract type + convenience fit dispatcher
export FixedBwDiffusionMap
export VariableBwDiffusionMap
export DiffusionKernel, FixedBandwidth, VariableBandwidth

end  # module DiffusionMaps
