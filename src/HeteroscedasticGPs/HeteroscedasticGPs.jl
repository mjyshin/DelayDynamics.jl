module HeteroscedasticGPs

using AbstractGPs
using Copulas: Copulas, GaussianCopula, TCopula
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
# Bare `import MultivariateStats` is needed for qualified access (MultivariateStats.PCA etc.) in fit.jl.
import MultivariateStats
import MultivariateStats: fit, indim, outdim

include("core.jl")              # GaussianProcess, AbstractHomoscedasticGP, _GPInput, input normalization,
# GP-building primitives, hyperparameter optimization — shared by single/ and multi/
include("heteroscedastic.jl")   # AbstractHeteroscedasticGP (abstract) + shared het-noise primitives
include("specs.jl")              # NoiseModel / MultiOutput algorithm specs — before single/multi fit dispatch

include("single/types.jl")       # AbstractMLHGP/AbstractImprovedMLHGP, SOHomoscedasticGP/SOMLHGP/SOImprovedMLHGP, SOGaussianProcess Union
include("single/fit.jl")         # fit(AbstractHomoscedasticGP|AbstractMLHGP|AbstractImprovedMLHGP, ...), _fit_so
include("single/predict.jl")     # SO callable interface (uses SOGaussianProcess Union)
include("single/io.jl")          # SO save_gp/load_gp helpers; _GP_FORMAT_VERSION

include("multi/types.jl")        # AbstractMOHomoscedasticGP/AbstractMOMLHGP/AbstractMOImprovedMLHGP, FiniteMOGP,
# Independent*/ResidualPCA*/DualPCA* concrete types, MOGaussianProcess Union
include("multi/fit.jl")          # _fit_independent_mo, _fit_residual_pca_*_mo, _fit_dual_pca_*_mo, _fit_coupled, _fit_mo_dispatch
include("multi/predict.jl")      # Independent*/ResidualPCA*/DualPCA* statistics
include("multi/io.jl")           # MO save_gp/_load_*_mo functions (built on single/io.jl's per-model helpers)

include("io.jl")                 # top-level load_gp dispatcher
include("fit.jl")                # must be last — the 2 public fit(::Type{GaussianProcess}, ...) entry points

## Abstract hierarchy ##
export GaussianProcess
# Family abstract types (dispatch targets for fit and isa checks)
export AbstractHomoscedasticGP, AbstractHeteroscedasticGP, AbstractMLHGP,
       AbstractImprovedMLHGP

## SO concrete types ##
export SOHomoscedasticGP, SOMLHGP, SOImprovedMLHGP
# Union alias: covers all SO concrete types
export SOGaussianProcess

## MO abstract family types ##
export AbstractMOHomoscedasticGP, AbstractMOMLHGP, AbstractMOImprovedMLHGP
# Union alias: covers all MO types
export MOGaussianProcess

## MO concrete types ##
export FiniteMOGP
export IndependentHomoscedasticGP, IndependentMLHGP, IndependentImprovedMLHGP
export ResidualPCAImprovedMLHGP, ResidualPCAMLHGP, DualPCAImprovedMLHGP
export DualPCAMLHGP, ResidualPCAHomoscedasticGP, DualPCAHomoscedasticGP
export ResidualCopulaGP, ResidualPCAGP

## Algorithm specs (noise + output coupling) ##
export NoiseModel, Homoscedastic, MLHGP, ImprovedMLHGP, Heteroscedastic
export MultiOutput, Independent, DualPCA, ResidualPCA, ResidualCopula
# Copula families accepted by `ResidualCopula(; family)`
export GaussianCopula, TCopula
export _as_multioutput

## I/O ##
export save_gp, load_gp

## Helpers that downstream code and tests reach for ##
export build_prior, build_post, build_het_post

end  # module HeteroscedasticGPs
