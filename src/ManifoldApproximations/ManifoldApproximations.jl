module ManifoldApproximations

using Arpack: Arpack, eigs
using LinearAlgebra: LinearAlgebra, Diagonal, Symmetric, diag, dot, eigen, norm, svd
using NearestNeighbors: NearestNeighbors, BallTree, KDTree, allknn, knn
using Optimisers: Optimisers
using Random: Random, AbstractRNG
using Statistics: Statistics, mean, median, std
using SciMLPublic: @public
using SparseArrays: SparseArrays, SparseMatrixCSC, dropzeros!, nnz, nonzeros, nzrange,
                    rowvals, sparse

# `import` (not `using`) for functions we extend with new methods.
import StatsAPI: fit, predict

# Shared by all methods
include("interface.jl")
include("init.jl")
include("backend.jl")
include("neighbors.jl")

# PaCMAP
include("pacmap/types.jl")
include("pacmap/preprocess.jl")
include("pacmap/pairs.jl")
include("pacmap/localmap.jl")
include("pacmap/gradient.jl")
include("pacmap/optimizer.jl")
include("pacmap/prepare.jl")
include("pacmap/embed.jl")
include("pacmap/fit.jl")
include("pacmap/predict.jl")

# UMAP
include("umap/types.jl")
include("umap/curve.jl")
include("umap/graph.jl")
include("umap/init.jl")
include("umap/optimizer.jl")
include("umap/prepare.jl")
include("umap/embed.jl")
include("umap/predict.jl")

# Consensus over repeated fits
include("consensus/statistics.jl")
include("consensus/procrustes.jl")
include("consensus/consensus.jl")

include("nadaraya_watson.jl")

include("deprecated.jl")

export ManifoldApproximation, Consensus
export PaCMAP, LocalMAP
export PaCMAPPairs, PaCMAPGraph
@public UMAPGraph
export AbstractInit, PCAInit, RandomInit, GivenInit, ReferenceInit, SpectralInit
export AbstractGradientBackend, SerialBackend
export sample_pairs
export procrustes, spatial_median
export AbstractConsensusStatistic, GeometricMedian, ArithmeticMean

@public AbstractMethod, AbstractPaCMAP, prepare, embed

# Not exported until the main package drops UMAP.jl (its `UMAP` module would clash).
@public UMAP
# Not exported until the main package drops its own `NadarayaWatson` (they would clash).
@public NadarayaWatson

# `_randint1` gets one more method in
# test/subpkg/ManifoldApproximations/pacmap/support/pacmap_python_parity_rng.jl.

end  # module ManifoldApproximations
