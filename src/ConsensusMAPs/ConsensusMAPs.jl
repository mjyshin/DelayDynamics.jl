module ConsensusMAPs

using Statistics: Statistics, mean, median
using UMAP: UMAP

# Sibling submodule. `..` reaches DelayDynamics's scope, where `ManifoldApproximations` was
# already `include`d (see DelayDynamics.jl: it must load before ConsensusMAPs). `import` (not
# only `using`) brings the module itself into scope, so that the internal seam
# `ManifoldApproximations._pacmap_graph_prep`/`_pacmap_optimize` is reachable by qualified
# name. `fit(ConsensusPaCMAP, ...; n_embeddings>1)` uses it to build the (deterministic,
# RNG-free) neighbor graph once and reuse it across all `n_embeddings` fits (see
# `ConsensusMAPs/fit.jl`).
import ..ManifoldApproximations
using ..ManifoldApproximations: PaCMAP, procrustes, spatial_median, AbstractConsensus,
                                GeometricMedian, ArithmeticMean

# `import` (not `using`) for functions we are *extending* with new methods.
import MultivariateStats: fit, predict, indim, outdim

# ManifoldApproximations uses StatsAPI only and has no `indim`/`outdim`. These two methods
# keep `indim(::PaCMAP)`/`outdim(::PaCMAP)` working until `PaCMAP` becomes a method spec.
indim(model::PaCMAP) = size(model, 1)
outdim(model::PaCMAP) = size(model, 2)

include("types.jl")
include("fit.jl")
include("predict.jl")

export ConsensusUMAP, ConsensusPaCMAP
export spatial_median
export AbstractConsensus, GeometricMedian, ArithmeticMean

end  # module ConsensusMAPs
