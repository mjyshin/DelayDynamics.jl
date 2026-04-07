module DelayForecasts

using Distributions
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

include("structs.jl")

include("delay.jl")
export delay_embed

include("umap.jl")

include("embedding.jl")
export Embedding
export encode

include("gps.jl")

include("training.jl")
export Propagator
export DeltaPropagator
export DataPropagator
export train_propagator

export JointPropagator
export Dynamics

include("propagation.jl")

include("statistics.jl")
export Stats

include("forecasting.jl")
export Forecast
export forecast

include("evaluation.jl")
export wis

end
