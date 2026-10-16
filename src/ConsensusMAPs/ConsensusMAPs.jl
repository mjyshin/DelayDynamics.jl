module ConsensusMAPs

using LinearAlgebra: LinearAlgebra, Symmetric, dot, eigen, norm, svd
using Statistics: Statistics, mean, median
using UMAP: UMAP

# Sibling submodule — `..` reaches DelayDynamics's scope, where `PaCMAPs` was already
# `include`d (see DelayDynamics.jl: PaCMAPs must load before ConsensusMAPs). `import` (not
# just `using ..PaCMAPs: PaCMAP`) brings the module itself into scope, needed to reach
# `PaCMAPs._pacmap_graph_prep`/`_pacmap_optimize` by qualified name — the internal seam
# `fit(ConsensusPaCMAP, ...; n_embeddings>1)` uses to build the (deterministic, RNG-free)
# neighbor graph once and reuse it across all `n_embeddings` fits, rather than paying for
# full graph construction `n_embeddings` times over (see `ConsensusMAPs/fit.jl`).
import ..PaCMAPs
using ..PaCMAPs: PaCMAP

# `import` (not `using`) for functions we are *extending* with new methods.
import MultivariateStats: fit, predict, indim, outdim

include("procrustes.jl")
include("types.jl")
include("fit.jl")
include("predict.jl")

export ConsensusUMAP, ConsensusPaCMAP
export spatial_median
export AbstractConsensus, GeometricMedian, ArithmeticMean

end  # module ConsensusMAPs
