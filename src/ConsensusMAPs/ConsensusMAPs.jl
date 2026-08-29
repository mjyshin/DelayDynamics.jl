module ConsensusMAPs

using LinearAlgebra
using Statistics
using UMAP

# Sibling submodule — `..` reaches DelayDynamics's scope, where `PaCMAPs` was already
# `include`d (see DelayDynamics.jl: PaCMAPs must load before ConsensusMAPs).
using ..PaCMAPs: PaCMAP

# `import` (not `using`) for functions we are *extending* with new methods.
import MultivariateStats: fit, predict, indim, outdim

include("procrustes.jl")
include("types.jl")
include("fit.jl")
include("predict.jl")

export ConsensusUMAP, ConsensusPaCMAP
export spatial_median
export ConsensusMetric, GeometricMedian, ArithmeticMean, PointwiseMedian

end  # module ConsensusMAPs
