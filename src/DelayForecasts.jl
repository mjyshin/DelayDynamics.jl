module DelayForecasts

#============#
#= Packages =#
#============#

using DifferentiationInterface
using Distributions
# using Enzyme    # currently too buggy
using LinearAlgebra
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

include("structs/encoder.jl")
export Encoder

include("structs/embedding.jl")
export Embedding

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

include("encoding.jl")
export embed

include("gps.jl")
# hidden to user

include("predictors.jl")
export train_propagator
export train_decoder

include("propagation.jl")
# hidden to user

include("decoding.jl")
# hidden to user

include("forecasting.jl")
export forecast

include("evaluation.jl")
export wis

end
