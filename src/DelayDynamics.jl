module DelayDynamics

## Dependencies ##

using ComponentArrays: ComponentArrays, ComponentArray
using ConstructionBase: setproperties
using Distributions: Distributions, MixtureModel, Normal
using DelayEmbeddings: DelayEmbeddings    # `d = nothing`, `τ = nothing`
import DynamicalSystemsBase: StateSpaceSet    # extended in preproc/types.jl
using DynamicalSystemsBase: DynamicalSystemsBase, DynamicalSystem, StateSpaceSets
# `import` (not `using`) lets us add methods to these without shadowing.
import DynamicalSystemsBase: trajectory, step!, reinit!,
                             current_state, current_time, initial_state, initial_time,
                             isdiscretetime, isdeterministic, dynamic_rule,
                             current_parameters, initial_parameters, set_state!,
                             ParallelDynamicalSystem
using DynamicalSystemsBase: DiscreteTimeDynamicalSystem
import DynamicalSystemsBase.StateSpaceSets: dimension
using MultivariateStats: MultivariateStats, PCA, transform
import MultivariateStats: fit, predict, indim, outdim  # `import` so all submodule extensions share the same function object
using QuasiMonteCarlo: QuasiMonteCarlo, NoRand, OwenScramble, RandomizationMethod,
                       RandomSample, SamplingAlgorithm, SobolSample, sample
using Random: Random
using Logging: Logging
using LoggingExtras: MinLevelLogger
import LinearAlgebra
using RecipesBase: RecipesBase, @recipe, @series
using AbstractGPs: AbstractGPs
using KernelFunctions: KernelFunctions, ColVecs, Matern12Kernel, Matern32Kernel,
                       Matern52Kernel, Matern72Kernel, MaternKernel, RowVecs, SEKernel,
                       with_lengthscale
using SciMLBase: SciMLBase, DiscreteProblem, EnsembleProblem, EnsembleSerial,
                 EnsembleSummary, EnsembleThreads, remake, solve
using SciMLPublic: @public
import BracketingNonlinearSolve          # ITP root finder for `transform`'s numerical inverse
import InverseFunctions                  # `inverse`/`setinverse` for `transform`
import QuadGK                            # the Marchenko–Pastur median of the signal count
using InverseFunctions: setinverse
using Statistics: Statistics
using StatsBase: StatsBase, ZScoreTransform, cov, mean, mean_and_std, mean_and_var, median,
                 mode, quantile, std, var

## Input preprocessing ##
# These load before every submodule and depend on none, so ingestion/masking code cannot
# reach a submodule type.

include("preproc/missing.jl")
include("preproc/types.jl")
include("preproc/standardize.jl")

## Internal submodules ##

# The packages in lib/
using DiffusionMaps: DiffusionMaps, AbstractBandwidth, DiffusionMap, FixedBandwidth,
                     VariableBandwidth

using ManifoldApproximations: ManifoldApproximations, AbstractConsensusStatistic,
                              AbstractInit, ArithmeticMean,
                              Consensus, GeometricMedian, GivenInit, ManifoldApproximation,
                              LocalMAP, NadarayaWatson, PCAInit, PaCMAP,
                              RandomInit, ReferenceInit,
                              UMAP

using HeteroscedasticGPs: HeteroscedasticGPs, AbstractMultiOutput, AbstractNoiseModel,
                          AbstractPredictiveGP, GaussianCopula,
                          HeteroscedasticGP, Homoscedastic, HomoscedasticGP, ImprovedMLHGP,
                          Independent, IndependentMOGP, MLHGP, ResidualCopula,
                          ResidualCopulaGP, ResidualPCA, ResidualPCAGP, TCopula, latent,
                          load_gp, marginals, save_gp
# Algorithm specs (noise + output coupling)

# utils.jl needs the AbstractMultiOutput specs above in scope (for `_parse_correlate`)
include("utils.jl")

"""
    train(description, data...) -> trained

Fit a description (such as an [`Embedding`](@ref)) to data and return the trained object.
`train` never changes its arguments. ReservoirComputing.jl also has a `train`; write
`DelayDynamics.train` when you load both.
"""
function train end

include("logging.jl")

## Stage 1: encoding ##

include("encoding/types.jl")

# Needs `NoStage` from encoding/types.jl; the encoder, propagators and decoders all use it.
include("preproc/transform.jl")
include("preproc/seasonal.jl")

include("encoding/apply.jl")     # shared stage-application primitives (used by both fit and predict below)
include("encoding/predict.jl")
include("encoding/signal_count.jl")
include("encoding/fit.jl")

## Stage 2: propagation ##

include("propagation/specs.jl")

include("propagation/types.jl")

include("propagation/predict.jl")

include("propagation/fit.jl")

## Stage 3: decoding ##

include("decoding/types.jl")

include("decoding/predict.jl")

include("decoding/fit.jl")

## Stage 4: dynamics ##

include("dynamics/types.jl")

include("dynamics/step.jl")
include("dynamics/sampling.jl")  # the per-trajectory stream of a `sampler`

include("dynamics/solution.jl")   # All solution types — must precede sciml.jl and dynsys.jl

include("dynamics/sciml.jl")    # DelayStepParams + DiscreteProblem/EnsembleProblem + solve

include("dynamics/dynsys.jl")   # DelayDynamicalSystem + trajectory()

include("dynamics/plotting.jl")

## Stage 5: evaluation ##

include("evaluation/scores.jl")

## Public API ##

# Data, statistics and kernels from the ecosystems this package builds on
export StateSpaceSet, dimension, ColVecs, RowVecs
export mean, var, std, median, quantile, cov, mean_and_var, mean_and_std
export fit, predict, indim, outdim
export SEKernel, MaternKernel, Matern12Kernel, Matern32Kernel, Matern52Kernel,
       Matern72Kernel
export with_lengthscale

# Embedding, propagation, decoding, dynamics
export train
export Embedding, Seasonal, PCAReducer, UMAPReducer, DiffusionMapReducer, PaCMAPReducer,
       LocalMAPReducer, NadarayaWatson
export Propagator, DeltaMode, ValueMode, JointMode, DataSpace, PhaseSpace
export Mixture, MomentMatching, Wasserstein
export RandomSample, SobolSample, OwenScramble     # QuasiMonteCarlo.jl samplers for `sampler`
export Decoder
export idxs_predicted, idxs_extended
export DelayMap
export DelaySolution, EnsembleDelaySolution

# DynamicalSystems and SciML interfaces
export DynamicalSystem, trajectory, step!, reinit!, current_state, current_time
export initial_state, initial_time, isdiscretetime
export DiscreteProblem, EnsembleProblem, solve, remake, EnsembleSummary
export EnsembleSerial, EnsembleThreads

# Estimators and their specs
export HomoscedasticGP, HeteroscedasticGP, IndependentMOGP, ResidualCopulaGP, ResidualPCAGP
export latent, save_gp, load_gp
export Homoscedastic, MLHGP, ImprovedMLHGP, Independent, ResidualCopula, ResidualPCA
export GaussianCopula, TCopula
export DiffusionMap, FixedBandwidth, VariableBandwidth
export UMAP, PaCMAP, LocalMAP, PCAInit, RandomInit, GivenInit, ReferenceInit
export Consensus, GeometricMedian, ArithmeticMean

# Evaluation and utilities
export wis, crps, interval_score, decompose, pit, coverage, quietly, @quietly, setinverse

# Public, not exported: the supertypes a new reducer, aggregator, mode, space, noise model or
# initializer subtypes; the DynamicalSystem wrapper type; the window length; the fitted type
# of `fit(UMAP, …)`/`fit(PaCMAP, …)`.
@public AbstractReducer, AbstractAggregator, AbstractGaussianAggregator, AbstractPropMode,
AbstractPropSpace, AbstractDelaySolution, AbstractPredictiveGP, AbstractNoiseModel,
AbstractMultiOutput, AbstractBandwidth, AbstractInit,
AbstractConsensusStatistic
@public DelayDynamicalSystem, delay_window, ManifoldApproximation

end  # module
