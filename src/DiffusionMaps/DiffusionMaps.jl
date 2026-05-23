module DiffusionMaps

using Arpack
using LinearAlgebra
using NearestNeighbors
using SparseArrays
using Statistics

# `import` (not `using`) for functions we are *extending* with new methods.
# `using` only brings the names into scope; `import` is required to add methods.
import MultivariateStats: fit, predict, indim, outdim

include("dmap.jl")
include("fit.jl")

export DiffusionMap
export fit_diffusion_map
export transform
export indim, outdim

end  # module DiffusionMaps
