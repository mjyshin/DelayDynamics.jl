module HeteroscedasticGPs

using AbstractGPs
using DifferentiationInterface
using Distributions
using JLD2
using LinearAlgebra
using Optim
using ParameterHandling
using SpecialFunctions
using Statistics
using StatsBase
using Zygote

# `import` (not `using`) for functions we are *extending* with new methods.
import MultivariateStats: fit, indim, outdim

include("homoscedastic.jl")
include("heteroscedastic.jl")
include("mlhgp.jl")
include("improved_mlhgp.jl")
include("statistics.jl")
include("distributions.jl")
include("io.jl")
include("fit.jl")    # must be last — depends on all concrete types

# Public surface
export GaussianProcess
export HomoscedasticGP
export HeteroscedasticGP, MLHGP, ImprovedMLHGP
export save_gp, load_gp

# Helpers that downstream Predictor + tests reach for
export build_prior, build_post, build_het_post

end  # module HeteroscedasticGPs
