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
# Extended by qualified `SciMLBase.foo(...)` methods in dynamics/sciml.jl, not by `import`
export DiscreteProblem, EnsembleProblem, EnsembleSolution, EnsembleSummary, solve, remake
export EnsembleSerial, EnsembleThreads
@reexport using Statistics
@reexport using StatsBase
using UMAP

## Input preprocessing ##
# These load before every submodule and depend on none, so ingestion/masking code cannot
# reach a submodule type.

include("preproc/missing.jl")
include("preproc/types.jl")
include("preproc/standardize.jl")

## Internal submodules ##

include("DiffusionMaps/DiffusionMaps.jl")
using .DiffusionMaps
export DiffusionMap
export AbstractBandwidth, FixedBandwidth, VariableBandwidth

include("PaCMAPs/PaCMAPs.jl")
using .PaCMAPs
export PaCMAP
export PaCMAPPairs
export AbstractPaCMAPInit, PCAInit, RandomInit, GivenInit, ReferenceInit
export AbstractGradientBackend, SerialBackend
export sample_pairs

# Must load after PaCMAPs — ConsensusMAPs's `ConsensusPaCMAP` wraps `PaCMAP`.
include("ConsensusMAPs/ConsensusMAPs.jl")
using .ConsensusMAPs
export ConsensusUMAP, ConsensusPaCMAP
export spatial_median
export AbstractConsensus, GeometricMedian, ArithmeticMean

include("HeteroscedasticGPs/HeteroscedasticGPs.jl")
using .HeteroscedasticGPs
using .HeteroscedasticGPs: _SingleOutputGP, _MultiOutputGP
export AbstractPredictiveGP, HomoscedasticGP, HeteroscedasticGP
export IndependentMOGP, ResidualCopulaGP, ResidualPCAGP, FiniteMOGP
export latent
# Algorithm specs (noise + output coupling)
export AbstractNoiseModel, Homoscedastic, MLHGP, ImprovedMLHGP, Heteroscedastic
export AbstractMultiOutput, Independent, ResidualPCA, ResidualCopula
export GaussianCopula, TCopula
export save_gp, load_gp

# utils.jl needs the AbstractMultiOutput specs above in scope (for `_parse_correlate`)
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
export AbstractReducer, PCAReducer, UMAPReducer, DMapsReducer, PaCMAPReducer

## Stage 2: propagation ##

include("propagation/specs.jl")
export AbstractAggregator, AbstractGaussianAggregator, Mixture, MomentMatching, Wasserstein

include("propagation/types.jl")
export AbstractPropagator, Propagator, JointPropagator, TransformedPropagator
export FinitePropagator
export AbstractPropMode, DeltaMode, ValueMode, JointMode
export AbstractPropSpace, DataSpace, PhaseSpace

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
export AbstractDynamics, Dynamics, PropagatorOptions, DecoderOptions

include("dynamics/step.jl")

include("dynamics/solution.jl")   # All solution types — must precede sciml.jl and dynsys.jl
export AbstractDelaySolution, DelaySolution, EnsembleDelaySolution, EnsembleDelaySummary

include("dynamics/sciml.jl")    # DelayStepParams + DiscreteProblem/EnsembleProblem + solve

include("dynamics/dynsys.jl")   # DelayDynamicalSystem + trajectory()
export DelayDynamicalSystem

include("dynamics/plotting.jl")
# `step!`/`trajectory`/etc. come from `@reexport using DynamicalSystemsBase`; exporting
# them again clashes with `using DynamicalSystems`.

## Stage 5: evaluation ##

include("evaluation/wis.jl")
export wis

end  # module
