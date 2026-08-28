module DelayDynamics

## Dependencies ##

using Reexport    # must come before any @reexport
using ComponentArrays
using Distributions
import DynamicalSystemsBase: StateSpaceSet    # import before @reexport to allow constructor extension in utils.jl
@reexport using DynamicalSystemsBase  # StateSpaceSet, trajectory, step!, dimension, ...
# `import` (not `using`) lets us add methods to these without shadowing.
import DynamicalSystemsBase: trajectory, step!, reinit!,
                             current_state, current_time, initial_state, initial_time,
                             current_parameters, initial_parameters, set_state!,
                             isdiscretetime
import DynamicalSystemsBase.StateSpaceSets: dimension
using MultivariateStats                              # NOT @reexport: avoids pulling in MultivariateStats names we don't need
import MultivariateStats: fit, predict, indim, outdim  # `import` so all submodule extensions share the same function object
export indim, outdim                                 # exposed here because StatsBase doesn't export them
using OrdinaryDiffEq                      # provides FunctionMap solver for DiscreteProblem
using ProgressMeter
using Random
using Logging
import AbstractGPs: ColVecs, RowVecs    # import before @reexport to allow constructor extension in utils.jl
@reexport using AbstractGPs             # to expose kernel types and `Kernel`
using SciMLBase
# Re-export SciML problem types under DelayDynamics.
# We extend `DiscreteProblem` and `solve` with qualified `SciMLBase.foo(...)`
# definitions in dynamics/sciml.jl. We do not use `import`. `using` already
# brings these into scope for calls and re-export, so there is no shadowing.
export DiscreteProblem, EnsembleProblem, EnsembleSolution, EnsembleSummary, solve, remake
@reexport using Statistics
@reexport using StatsBase
using UMAP

## Internal submodules ##

include("DiffusionMaps/DiffusionMaps.jl")
using .DiffusionMaps
export DiffusionMap
export DiffusionKernel, FixedBandwidth, VariableBandwidth

include("ConsensusUMAPs/ConsensusUMAPs.jl")
using .ConsensusUMAPs
export ConsensusUMAP
export spatial_median
export ConsensusMetric, GeometricMedian, ArithmeticMean

# Under active development — see src/PaCMAPs/ for the file-by-file build order.
# `predict(m, X_new)` (out-of-sample) is not yet implemented.
include("PaCMAPs/PaCMAPs.jl")
using .PaCMAPs
export PaCMAP
export PaCMAPPairs
export PaCMAPInit, PCAInit, RandomInit, GivenInit, ReferenceInit
export GradientBackend, SerialBackend, ThreadedBackend
export sample_pairs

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
export ResidualPCAImprovedMLHGP, ResidualPCAMLHGP, DualPCAImprovedMLHGP
export DualPCAMLHGP, ResidualPCAHomoscedasticGP, DualPCAHomoscedasticGP
# Algorithm specs (noise + output coupling)
export NoiseModel, Homoscedastic, MLHGP, ImprovedMLHGP, Heteroscedastic
export MultiOutput, Independent, DualPCA, ResidualPCA
export save_gp, load_gp

# utils.jl needs the MultiOutput specs above in scope (for `_resolve_corr`).
# The HeteroscedasticGPs submodule above is self-contained. It does not need utils.jl.
include("utils.jl")

include("logging.jl")
export quietly, @quietly

## Stage 1: encoding ##

include("encoding/types.jl")
export Encoder
export Embedding
export delay_window, uses_umap, has_asinh

include("encoding/apply.jl")     # shared stage-application primitives (used by both fit and predict below)
include("encoding/predict.jl")
export predict_step, predict_step!, make_step_cache
include("encoding/fit.jl")
export Reducer, PCAReducer, UMAPReducer, DMapReducer, PaCMAPReducer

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
export TransformedFiniteDecoder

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
# `step!`/`trajectory`/etc. are already re-exported via `@reexport using
# DynamicalSystemsBase` above; do not export them again here, or this clashes with
# `using DynamicalSystems`.

## Stage 5: evaluation ##

include("evaluation/wis.jl")
export wis

end  # module
