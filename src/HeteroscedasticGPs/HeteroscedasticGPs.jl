module HeteroscedasticGPs

using AbstractGPs
using DifferentiationInterface
using Distributions
using JLD2
using LinearAlgebra
using Optim
using ParameterHandling
using Random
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
include("indep.jl")     # MIMOGaussianProcess, FiniteMIMOGP, Indep* types
include("pca.jl")       # AbstractPCAMIMOGP, PCA* types
include("io.jl")
include("fit.jl")       # must be last — depends on all concrete types

# Public surface — abstract hierarchy
export GaussianProcess, MISOGaussianProcess
# MISO concrete types
export HomoscedasticGP
export HeteroscedasticGP, MLHGP, ImprovedMLHGP

# Public surface — MIMO
export MIMOGaussianProcess, FiniteMIMOGP
export AbstractIndepMIMOGP
export IndepHomoscedasticGP, IndepMLHGP, IndepImprovedMLHGP
export AbstractPCAMIMOGP
export PCAHomoscedasticGP, PCAMLHGP, PCAImprovedMLHGP
export variance_explained

# I/O
export save_gp, load_gp

# Helpers that downstream code and tests reach for
export build_prior, build_post, build_het_post

end  # module HeteroscedasticGPs
