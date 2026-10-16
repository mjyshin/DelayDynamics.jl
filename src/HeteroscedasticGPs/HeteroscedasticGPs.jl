module HeteroscedasticGPs

using AbstractGPs
using Copulas: Copulas, GaussianCopula, TCopula
using DifferentiationInterface
using Distributions
using JLD2
using LinearAlgebra
using Optim
using ParameterHandling
using QuadGK: quadgk
using Random
using SpecialFunctions
using Statistics
using StatsBase
using Zygote

# `import` (not `using`) for functions we are *extending* with new methods.
# Bare `import MultivariateStats` is needed for qualified access (MultivariateStats.PCA etc.) in fit.jl.
import MultivariateStats
import MultivariateStats: fit, indim, outdim

include("core.jl")              # AbstractPredictiveGP, input handling, GP primitives, LBFGS
include("heteroscedastic.jl")   # shared heteroscedastic-noise primitives
include("specs.jl")             # AbstractNoiseModel / AbstractMultiOutput algorithm specs

include("single/types.jl")      # HomoscedasticGP, HeteroscedasticGP, latent
include("single/fit.jl")        # fit(HomoscedasticGP | HeteroscedasticGP, …), _fit per noise spec
include("single/predict.jl")    # single-output callable interface
include("single/io.jl")         # per-model save/load helpers; _GP_FORMAT_VERSION

include("multi/types.jl")       # FiniteMOGP, IndependentMOGP, ResidualCopulaGP, ResidualPCAGP
include("multi/fit.jl")         # fit(IndependentMOGP | ResidualCopulaGP | ResidualPCAGP, …)
include("multi/predict.jl")     # multi-output statistics
include("multi/io.jl")          # multi-output save_gp

include("io.jl")                # load_gp, formats 1 and 2
include("fit.jl")               # _fit_gp, the spec-driven router for the system layer

## GP types ##
export AbstractPredictiveGP
export HomoscedasticGP, HeteroscedasticGP
export IndependentMOGP, ResidualCopulaGP, ResidualPCAGP, FiniteMOGP
export latent

## Algorithm specs (noise + output coupling) ##
export AbstractNoiseModel, Homoscedastic, MLHGP, ImprovedMLHGP, Heteroscedastic
export AbstractMultiOutput, Independent, ResidualPCA, ResidualCopula
# Copula families accepted by `ResidualCopula(; family)`
export GaussianCopula, TCopula

## I/O ##
export save_gp, load_gp

## Helpers that downstream code and tests reach for ##
export build_prior, build_post, build_het_post

end  # module HeteroscedasticGPs
