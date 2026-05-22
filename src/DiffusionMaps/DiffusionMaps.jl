module DiffusionMaps

using Arpack
using LinearAlgebra
using MultivariateStats
using NearestNeighbors
using SparseArrays
using Statistics

include("types.jl")
include("fit.jl")

export DiffusionMap
export fit_diffusion_map
export transform

end  # module
