module HeteroscedasticGPs

using AbstractGPs: AbstractGPs, GP, posterior
using KernelFunctions: KernelFunctions, ColVecs, Kernel, LinearKernel, RowVecs, SEKernel, with_lengthscale
using Copulas: Copulas, GaussianCopula, TCopula
using DifferentiationInterface: DifferentiationInterface, AutoZygote
using Distributions: Distributions, Continuous, Multivariate, MvNormal, Normal, Sampleable,
                     logpdf, params
using JLD2: JLD2
using LinearAlgebra: LinearAlgebra, Diagonal, I, Symmetric, diag, norm
using Optim: Optim, LBFGS, optimize
using ParameterHandling: ParameterHandling, deferred, fixed, positive
using NearestNeighbors: NearestNeighbors
using QuadGK: quadgk
using Random: Random
using SpecialFunctions: SpecialFunctions, gamma
using Statistics: Statistics
using StatsBase: StatsBase, cor, mean, mean_and_cov, mean_and_std, mean_and_var, quantile,
                 std, var
using Zygote: Zygote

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
export AbstractNoiseModel, Homoscedastic, MLHGP, ImprovedMLHGP
export AbstractMultiOutput, Independent, ResidualPCA, ResidualCopula
# Copula families accepted by `ResidualCopula(; family)`
export GaussianCopula, TCopula

## I/O ##
export save_gp, load_gp

## Helpers that downstream code and tests reach for ##
export build_prior, build_post, build_het_post

end  # module HeteroscedasticGPs
