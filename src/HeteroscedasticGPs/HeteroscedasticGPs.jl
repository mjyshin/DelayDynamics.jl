module HeteroscedasticGPs

using AbstractGPs
using DifferentiationInterface
using Distributions
using ForwardDiff
using JLD2
using LinearAlgebra
using Optim
using Random
using SpecialFunctions
using Statistics
using StatsBase

# `import` (not `using`) for functions we are *extending* with new methods.
# Bare `import MultivariateStats` is needed for qualified access (MultivariateStats.PCA etc.) in fit.jl.
import MultivariateStats
import MultivariateStats: fit, indim, outdim

include("paramhandling.jl")    # eltype-generic ParameterHandling drop-in (positive/fixed/value_flatten)
include("homoscedastic.jl")    # GaussianProcess, AbstractHomoscedasticGP (abstract), SOHomoscedasticGP, AbstractMOHomoscedasticGP
include("heteroscedastic.jl")  # AbstractHeteroscedasticGP (abstract)
include("mlhgp.jl")            # AbstractMLHGP (abstract), SOMLHGP, AbstractMOMLHGP
include("improved_mlhgp.jl")   # AbstractImprovedMLHGP (abstract), SOImprovedMLHGP, AbstractMOImprovedMLHGP; SOGaussianProcess Union
include("statistics.jl")       # SO callable interface (uses SOGaussianProcess Union)
include("indep.jl")            # FiniteMOGP, Independent* concrete types
include("residual_pca.jl")     # ResidualPCAImprovedMLHGP, ResidualPCAMLHGP, ResidualPCAHomoscedasticGP
include("dual_pca.jl")         # DualPCAImprovedMLHGP, DualPCAMLHGP, DualPCAHomoscedasticGP; MOGaussianProcess Union
include("io.jl")
include("specs.jl")            # NoiseModel / MultiOutput algorithm specs
include("fit.jl")              # must be last — depends on all concrete types

## Abstract hierarchy ##
export GaussianProcess
# Family abstract types (dispatch targets for fit and isa checks)
export AbstractHomoscedasticGP, AbstractHeteroscedasticGP, AbstractMLHGP, AbstractImprovedMLHGP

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

## Algorithm specs (noise + output coupling) ##
export NoiseModel, Homoscedastic, MLHGP, ImprovedMLHGP, Heteroscedastic
export MultiOutput, Independent, DualPCA, ResidualPCA
export _as_multioutput

## I/O ##
export save_gp, load_gp

## Helpers that downstream code and tests reach for ##
export build_prior, build_post, build_het_post

end  # module HeteroscedasticGPs
