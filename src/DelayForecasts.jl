module DelayForecasts

using Distributions
using MultivariateStats
using Optim
using ParameterHandling
using ProgressMeter
using Reexport
@reexport using AbstractGPs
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

include("propagator.jl")
export Propagator
export train_propagator

include("filter.jl")
export Filter
export train_filter

export PhaseDynamics
export FilteredDynamics

include("statistics.jl")
export Stats

include("forecasting.jl")
export Forecast
export forecast

include("evaluation.jl")
export wis

end
