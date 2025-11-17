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
using Zygote

include("embedding.jl")
export Embedding
export delay_embed
export detrend
export retrend
export encode
export decode

include("gps.jl")

include("training.jl")
export train_propagator
export train_filter

include("sampling.jl")
export propagate
export sample_phase
export sample_data

include("analysis.jl")
export get_stats
export wis

end
