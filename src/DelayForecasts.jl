module DelayForecasts

using MultivariateStats
using Optim
using ParameterHandling
using ProgressMeter
using Reexport
@reexport using AbstractGPs
using Statistics
using Zygote

include("embedding.jl")
export delay_embed
export encode
export decode

include("gps.jl")

include("training.jl")
export train_dynamics
export train_magnitude
export train_filter

include("sampling.jl")
export propagate
export sample_phase

include("analysis.jl")
export get_stats

end
