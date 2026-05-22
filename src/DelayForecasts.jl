module DelayForecasts

#================#
#= Dependencies =#
#================#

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


#=======================#
#= Internal submodules =#
#=======================#

include("DiffusionMaps/DiffusionMaps.jl")
using .DiffusionMaps
export DiffusionMap
export fit_diffusion_map


#======================#
#= Stage 1: encoding =#
#======================#

include("encoding/encoder.jl")
export Encoder

include("encoding/embedding.jl")
export Embedding

include("encoding/delay.jl")
include("encoding/umap.jl")

include("encoding/embed.jl")
export embed
export encode


#=========================================#
#= Stage 2: predictors (shared GP layer) =#
#=========================================#

include("predictors/predictor.jl")
export Predictor
export HomoscedasticGP
export HeteroscedasticGP

include("predictors/homoscedastic.jl")
include("predictors/heteroscedastic.jl")
export mean_and_std
export normalize

include("predictors/train.jl")
export train_predictor


#=========================#
#= Stage 3: propagation =#
#=========================#

include("propagation/propagator.jl")
export Propagator
export DataPropagator
export DataDeltaPropagator
export DataValuePropagator
export JointDataPropagator
export PhasePropagator
export PhaseDeltaPropagator
export PhaseValuePropagator
export JointPhasePropagator
export DeltaPropagator
export ValuePropagator
export JointPropagator

include("propagation/propagate.jl")
export propagate

include("propagation/train.jl")
export train_propagator


#======================#
#= Stage 4: decoding =#
#======================#

include("decoding/decoder.jl")
export Decoder

include("decoding/decode.jl")
export decode

include("decoding/train.jl")
export train_decoder


#======================#
#= Stage 5: dynamics =#
#======================#

include("dynamics/dynamics.jl")
export Dynamics
export DataDynamics
export SimpleDataDynamics
export ExtendedDataDynamics
export PhaseDynamics


#=========================#
#= Stage 6: forecasting =#
#=========================#

include("forecasting/forecast.jl")
export Stats
export Forecast

include("forecasting/rollout.jl")
export forecast


#=========================#
#= Stage 7: evaluation   =#
#=========================#

include("evaluation/wis.jl")
export wis

end  # module
