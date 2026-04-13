module DelayForecasts

#============#
#= Packages =#
#============#

using DifferentiationInterface
using Distributions
# using Enzyme    # currently too buggy
# using Mooncake    # currently too slow
using MultivariateStats
using Optim
using ParameterHandling
using ProgressMeter
using Reexport
@reexport using AbstractGPs    # to be able to choose kernel
using Statistics
using StatsBase
using UMAP
using Zygote


#===========#
#= Structs =#
#===========#

include("structs/embedding.jl")
export Embedding
export PhaseEmbedding
export EnsembleEmbedding

include("structs/space.jl")
export Space
export PhaseSpace
export EnsembleSpace

include("structs/propagator.jl")
export Propagator
export DeltaPropagator
export DataPropagator
export JointPropagator
export EnsemblePropagator

include("structs/dynamics.jl")
export Dynamics
export PhaseDynamics
export EnsembleDynamics

include("structs/stats.jl")
export Stats

include("structs/forecast.jl")
export Forecast

include("structs/utils.jl")


#=============#
#= Functions =#
#=============#

include("delay.jl")
export delay

include("umap.jl")
# hidden to user

include("embedding.jl")
export embed

include("encoding.jl")
export encode

include("gps.jl")
# hidden to user

include("training.jl")
export train_propagator

include("propagation.jl")
# hidden to user

include("forecasting.jl")
export forecast

include("evaluation.jl")
export wis

end
