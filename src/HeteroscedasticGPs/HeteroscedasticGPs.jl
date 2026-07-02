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
# Bare `import MultivariateStats` is needed for qualified access (MultivariateStats.PCA etc.) in fit.jl.
import MultivariateStats
import MultivariateStats: fit, indim, outdim

include("homoscedastic.jl")    # GaussianProcess, HomoscedasticGP (abstract), SOHomoscedasticGP, MOHomoscedasticGP
include("heteroscedastic.jl")  # HeteroscedasticGP (abstract)
include("mlhgp.jl")            # MLHGP (abstract), SOMLHGP, MOMLHGP
include("improved_mlhgp.jl")   # ImprovedMLHGP (abstract), SOImprovedMLHGP, MOImprovedMLHGP; SOGaussianProcess Union
include("statistics.jl")       # SO callable interface (uses SOGaussianProcess Union)
include("indep.jl")            # FiniteMOGP, Independent* concrete types
include("residual_pca.jl")     # ResidualPCAImprovedMLHGP, ResidualPCAMLHGP, DualPCAImprovedMLHGP
include("io.jl")
include("fit.jl")              # must be last — depends on all concrete types

## Abstract hierarchy ##
export GaussianProcess
# Family abstract types (dispatch targets for fit and isa checks)
export HomoscedasticGP, HeteroscedasticGP, MLHGP, ImprovedMLHGP

## SO concrete types ##
export SOHomoscedasticGP, SOMLHGP, SOImprovedMLHGP
# Union alias: covers all SO concrete types
export SOGaussianProcess

## MO abstract family types ##
export MOHomoscedasticGP, MOMLHGP, MOImprovedMLHGP
# Union alias: covers all MO types
export MOGaussianProcess

## MO concrete types ##
export FiniteMOGP
export IndependentHomoscedasticGP, IndependentMLHGP, IndependentImprovedMLHGP
export ResidualPCAImprovedMLHGP, ResidualPCAMLHGP, DualPCAImprovedMLHGP
export DualPCAMLHGP, ResidualPCAHomoscedasticGP, DualPCAHomoscedasticGP

## I/O ##
export save_gp, load_gp

## Helpers that downstream code and tests reach for ##
export build_prior, build_post, build_het_post

end  # module HeteroscedasticGPs
