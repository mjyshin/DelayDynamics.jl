module ConsensusUMAPs

using LinearAlgebra
using Statistics
using UMAP

# `import` (not `using`) for functions we are *extending* with new methods.
import MultivariateStats: fit, predict, indim, outdim

include("procrustes.jl")
include("types.jl")
include("fit.jl")
include("predict.jl")

export ConsensusUMAP
export spatial_median
export ConsensusMetric, GeometricMedian, ArithmeticMean

end  # module ConsensusUMAPs
