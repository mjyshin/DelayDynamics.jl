module DelayForecasts

#============#
#= Packages =#
#============#

using Arpack
using DifferentiationInterface
using Distances
using Distributions
# using Enzyme    # currently too buggy
using LinearAlgebra
# using Mooncake    # currently too slow
using MultivariateStats
using NearestNeighbors
using Optim
using ParameterHandling
using ProgressMeter
using Reexport
@reexport using AbstractGPs    # to be able to choose kernel
using SparseArrays
using SpecialFunctions
using Statistics
using StatsBase
using UMAP
using Zygote


#===========#
#= Structs =#
#===========#

include("structs/dmap.jl")
export DiffusionMap

include("structs/encoder.jl")
export Encoder

include("structs/embedding.jl")
export Embedding

include("structs/predictor.jl")
export Predictor
export HomoscedasticGP
export HeteroscedasticGP

include("structs/propagator.jl")
export Propagator
export DataPropagator
export DataDeltaPropagator
export DataValuePropagator
export JointDataPropagator
export PhasePropagator
export PhaseDeltaPropagator
export PhaseValuePropagator
export JointPhasePropagator

include("structs/decoder.jl")
export Decoder

include("structs/dynamics.jl")
export Dynamics
export DataDynamics
export SimpleDataDynamics
export ExtendedDataDynamics
export PhaseDynamics

include("structs/stats.jl")
export Stats

include("structs/forecast.jl")
export Forecast

include("structs/utils.jl")


#=============#
#= Functions =#
#=============#

include("delay.jl")
# hidden to user

include("umap.jl")
# hidden to user

include("dmap.jl")
# hidden to user

include("encoding.jl")
export embed
export encode

include("gps.jl")
# hidden to user

include("hgps.jl")
export mean_and_std
export normalize

include("predictors.jl")
export train_predictor
export train_propagator
export train_decoder

include("propagation.jl")
export propagate

include("decoding.jl")
export decode

include("forecasting.jl")
export forecast

include("evaluation.jl")
export wis

end
