module ConsensusMAPs

using Statistics: Statistics, mean, median
using UMAP: UMAP

# Sibling submodule: the Procrustes consensus lives in ManifoldApproximations. `..` reaches
# DelayDynamics's scope, where ManifoldApproximations was already `include`d.
using ..ManifoldApproximations: procrustes, spatial_median, AbstractConsensusStatistic,
                                GeometricMedian, ArithmeticMean

# `import` (not `using`) for functions we are *extending* with new methods.
import MultivariateStats: fit, predict, indim, outdim

include("types.jl")
include("fit.jl")
include("predict.jl")

export ConsensusUMAP
export spatial_median
export AbstractConsensusStatistic, GeometricMedian, ArithmeticMean

end  # module ConsensusMAPs
