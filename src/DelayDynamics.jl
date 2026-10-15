module DelayDynamics

## Dependencies ##

using Reexport    # must come before any @reexport
using ComponentArrays
using Distributions
import DynamicalSystemsBase: StateSpaceSet    # import before @reexport to allow constructor extension in preproc/types.jl
@reexport using DynamicalSystemsBase  # StateSpaceSet, trajectory, step!, dimension, ...
# `import` (not `using`) lets us add methods to these without shadowing.
import DynamicalSystemsBase: trajectory, step!, reinit!,
                             current_state, current_time, initial_state, initial_time,
                             isdiscretetime
import DynamicalSystemsBase.StateSpaceSets: dimension
using MultivariateStats                              # NOT @reexport: avoids pulling in MultivariateStats names we don't need
import MultivariateStats: fit, predict, indim, outdim  # `import` so all submodule extensions share the same function object
export indim, outdim                                 # exposed here because StatsBase doesn't export them
using OrdinaryDiffEq                      # provides FunctionMap solver for DiscreteProblem
using ProgressMeter
using Random
using Logging
using LoggingExtras: MinLevelLogger
import LinearAlgebra
using RecipesBase
import AbstractGPs: ColVecs, RowVecs    # import before @reexport to allow constructor extension in preproc/types.jl
@reexport using AbstractGPs             # to expose kernel types and `Kernel`
using SciMLBase
import BracketingNonlinearSolve          # ITP root finder for `transform`'s numerical inverse
import InverseFunctions                  # `inverse`/`setinverse` for `transform`
using InverseFunctions: setinverse
export setinverse
# Re-export SciML problem types under DelayDynamics.
# We extend `DiscreteProblem` and `solve` with qualified `SciMLBase.foo(...)`
# definitions in dynamics/sciml.jl. We do not use `import`. `using` already
# brings these into scope for calls and re-export, so there is no shadowing.
export DiscreteProblem, EnsembleProblem, EnsembleSolution, EnsembleSummary, solve, remake
export EnsembleSerial, EnsembleThreads
@reexport using Statistics
@reexport using StatsBase
using UMAP

## Input preprocessing ##
# None of these depend on any submodule below, so they load first — this makes it
# structurally impossible for ingestion/masking code to ever reach into a submodule type,
# reinforcing the contract that every submodule is Real-only and free to error on its own
# terms if that contract is ever violated. `standardize.jl` (z-scoring/target-warp fitting)
# is grouped here on the same "no submodule dependency, needed before encoding/fit.jl"
# basis, not because all of it is missing-data code — only `_fit_std` actually gained
# NaN-awareness (preproc/missing.jl has the rest of that boundary).

include("preproc/missing.jl")
include("preproc/types.jl")
include("preproc/standardize.jl")

## Internal submodules ##

include("DiffusionMaps/DiffusionMaps.jl")
using .DiffusionMaps
export DiffusionMap
export DiffusionKernel, FixedBandwidth, VariableBandwidth

include("PaCMAPs/PaCMAPs.jl")
using .PaCMAPs
export PaCMAP
export PaCMAPPairs
export PaCMAPInit, PCAInit, RandomInit, GivenInit, ReferenceInit
export GradientBackend, SerialBackend
export sample_pairs

# Must load after PaCMAPs — ConsensusMAPs's `ConsensusPaCMAP` wraps `PaCMAP`.
include("ConsensusMAPs/ConsensusMAPs.jl")
using .ConsensusMAPs
export ConsensusUMAP, ConsensusPaCMAP
export spatial_median
export ConsensusMetric, GeometricMedian, ArithmeticMean

include("HeteroscedasticGPs/HeteroscedasticGPs.jl")
using .HeteroscedasticGPs
# GP type hierarchy
export GaussianProcess, SOGaussianProcess
# Abstract family types (fit dispatch targets / isa checks)
export AbstractHomoscedasticGP
export AbstractHeteroscedasticGP, AbstractMLHGP, AbstractImprovedMLHGP
# SO concrete types
export SOHomoscedasticGP, SOMLHGP, SOImprovedMLHGP
# MO GP types
export MOGaussianProcess, FiniteMOGP
export IndependentHomoscedasticGP, IndependentMLHGP, IndependentImprovedMLHGP
export ResidualCopulaGP, ResidualPCAGP
# Algorithm specs (noise + output coupling)
export NoiseModel, Homoscedastic, MLHGP, ImprovedMLHGP, Heteroscedastic
export MultiOutput, Independent, ResidualPCA, ResidualCopula
export GaussianCopula, TCopula
export save_gp, load_gp

# utils.jl needs the MultiOutput specs above in scope (for `_parse_correlate`).
# The HeteroscedasticGPs submodule above is self-contained. It does not need utils.jl.
include("utils.jl")

include("logging.jl")
export quietly, @quietly

## Stage 1: encoding ##

include("encoding/types.jl")
export Encoder
export Embedding
export delay_window, uses_umap

# Needs `NoStage` from encoding/types.jl; the encoder, propagators and decoders all use it.
include("preproc/transform.jl")
include("preproc/seasonal.jl")
export Seasonal

include("encoding/apply.jl")     # shared stage-application primitives (used by both fit and predict below)
include("encoding/predict.jl")
export predict_step, predict_step!, make_step_cache
include("encoding/fit.jl")
export Reducer, PCAReducer, UMAPReducer, DMapsReducer, PaCMAPReducer

## Stage 2: propagation ##

include("propagation/specs.jl")
export AbstractAggregator, AbstractGaussianAggregator, Mixture, MomentMatching, Wasserstein

include("propagation/types.jl")
export Propagator
export PropMode, DeltaMode, ValueMode, JointMode
export AbstractDataPropagator, AbstractPhasePropagator
# Concrete data propagators
export DataDeltaPropagator, DataValuePropagator, JointDataPropagator
export ExtendedDataDeltaPropagator, ExtendedDataValuePropagator, JointExtendedDataPropagator
export TransformedDataPropagator
# Concrete phase propagators
export PhaseDeltaPropagator, PhaseValuePropagator, JointPhasePropagator
# Finite (evaluated) propagators
export FiniteDataPropagator, FinitePhasePropagator

include("propagation/predict.jl")

include("propagation/fit.jl")

## Stage 3: decoding ##

include("decoding/types.jl")
export AbstractDecoder
export Decoder
export TransformedDecoder
export FiniteDecoder

include("decoding/predict.jl")

include("decoding/fit.jl")

## Stage 4: dynamics ##

include("dynamics/types.jl")
export Dynamics
export PropSpace, DataSpace, PhaseSpace
export DataDynamics
export ExtendedDataDynamics
export PhaseDynamics

include("dynamics/step.jl")

include("dynamics/solution.jl")   # All solution types — must precede sciml.jl and dynsys.jl
# Abstract solution base types
export DelaySolution, DataSolution, PhaseSolution
# Concrete solution types
export DiscreteDelaySolution, EnsembleDelaySolution
export DiscreteDataSolution, EnsembleDataSolution
export DiscretePhaseSolution, EnsemblePhaseSolution
export DelayEnsembleStatistic, DelayEnsembleSummary, DelaySummaryStatistics

include("dynamics/sciml.jl")    # DelayStepParams + DiscreteProblem/EnsembleProblem + solve

include("dynamics/dynsys.jl")   # DelayDynamicalSystem + trajectory()
export DelayDynamicalSystem

include("dynamics/plotting.jl")
# `step!`/`trajectory`/etc. are already re-exported via `@reexport using
# DynamicalSystemsBase` above; do not export them again here, or this clashes with
# `using DynamicalSystems`.

## Stage 5: evaluation ##

include("evaluation/wis.jl")
export wis

end  # module
