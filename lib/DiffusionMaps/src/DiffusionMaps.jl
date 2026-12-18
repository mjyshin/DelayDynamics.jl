module DiffusionMaps

using Arpack: Arpack, eigs
using LinearAlgebra: LinearAlgebra, Diagonal, Symmetric, eigvals, eigvecs, norm
using NearestNeighbors: NearestNeighbors, KDTree, allknn, knn
using SparseArrays: SparseArrays, sparse
using Statistics: Statistics, mean, median!

using SciMLPublic: @public
import StatsAPI: fit, predict

include("types.jl")
include("fit.jl")
include("predict.jl")

export fit, predict, eigvals, eigvecs
export DiffusionMap, FixedBandwidth, VariableBandwidth
@public AbstractBandwidth, DiffusionMapModel

end  # module DiffusionMaps
