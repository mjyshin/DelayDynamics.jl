module DelayForecasts

#================#
#= Dependencies =#
#================#

using Reexport    # must come before any @reexport
using Arpack
using DifferentiationInterface
using Distances
using Distributions
# using Enzyme    # currently too buggy
using LinearAlgebra
# using Mooncake    # currently too slow
@reexport using MultivariateStats    # to expose fit/predict/indim/outdim
using NearestNeighbors
using Optim
using ParameterHandling
using ProgressMeter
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


#======================#
#= Stage 1: encoding =#
#======================#

include("encoding/encoder.jl")
export Encoder
export NoStage
export VarReducer
export PhaseReducer
export delay_rows
export delay_window

include("encoding/embedding.jl")
export Embedding

include("encoding/umap.jl")
export ConsensusUMAP
export fit_consensus_umap
export spatial_median

include("encoding/apply.jl")
include("encoding/encode.jl")
export encode
export encode!
export encode_extended!
export encode_step
export encode_step!
export encode_step_extended!
export EncoderCache
export make_cache
export make_step_cache

include("encoding/embed.jl")
export embed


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


#========================#
#= Stage 3: propagation =#
#========================#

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

include("forecasting/cast.jl")
export Stats
export Forecast

include("forecasting/forecast.jl")
export forecast


#=========================#
#= Stage 7: evaluation   =#
#=========================#

include("evaluation/wis.jl")
export wis

end  # module
