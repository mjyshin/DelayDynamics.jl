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

include("homoscedastic.jl")    # GaussianProcess, HomoscedasticGP (abstract), MISOHomoscedasticGP, MIMOHomoscedasticGP
include("heteroscedastic.jl")  # HeteroscedasticGP (abstract)
include("mlhgp.jl")            # MLHGP (abstract), MISOMLHGP, MIMOMLHGP
include("improved_mlhgp.jl")   # ImprovedMLHGP (abstract), MISOImprovedMLHGP, MIMOImprovedMLHGP; MISOGaussianProcess Union
include("statistics.jl")       # MISO callable interface (uses MISOGaussianProcess Union)
include("indep.jl")            # FiniteMIMOGP, Independent* concrete types, backward-compat Indep* aliases
include("pca.jl")              # PCA* concrete types, variance_explained; MIMOGaussianProcess Union
include("residual_pca.jl")     # ResidualPCAImprovedMLHGP — multivariate IMLHGP via noise-PCA
include("cholesky.jl")         # CholeskyHetGP — correlated heteroscedastic noise (Method A); cov() API
include("io.jl")
include("fit.jl")              # must be last — depends on all concrete types

## Abstract hierarchy ##
export GaussianProcess
# Family abstract types (dispatch targets for fit and isa checks)
export HomoscedasticGP, HeteroscedasticGP, MLHGP, ImprovedMLHGP

## MISO concrete types ##
export MISOHomoscedasticGP, MISOMLHGP, MISOImprovedMLHGP
# Union alias: covers all MISO concrete types
export MISOGaussianProcess

## MIMO abstract family types ##
export MIMOHomoscedasticGP, MIMOMLHGP, MIMOImprovedMLHGP
# Union alias: covers all MIMO types
export MIMOGaussianProcess

## MIMO concrete types (new canonical names) ##
export FiniteMIMOGP
export IndependentHomoscedasticGP, IndependentMLHGP, IndependentImprovedMLHGP
export PCAHomoscedasticGP, PCAMLHGP, PCAImprovedMLHGP
export ResidualPCAImprovedMLHGP
export CholeskyHetGP
export variance_explained

## Backward-compat aliases for Independent* (to be removed in a future cleanup PR) ##
export IndepHomoscedasticGP, IndepMLHGP, IndepImprovedMLHGP

## I/O ##
export save_gp, load_gp

## Helpers that downstream code and tests reach for ##
export build_prior, build_post, build_het_post

end  # module HeteroscedasticGPs
