module DelayDynamics

## Dependencies ##

using Reexport    # must come before any @reexport
using ComponentArrays
using Distributions
import DynamicalSystemsBase: StateSpaceSet    # import before @reexport to allow constructor extension in utils.jl
@reexport using DynamicalSystemsBase          # brings StateSpaceSet, trajectory, step!,
# reinit!, current_state, current_time,
# initial_state, initial_time, dimension, …
# `import` (NOT `using`) lets us add methods to these without shadowing.
import DynamicalSystemsBase: trajectory, step!, reinit!,
    current_state, current_time, initial_state, initial_time,
    current_parameters, initial_parameters, set_state!,
    isdiscretetime
import DynamicalSystemsBase.StateSpaceSets: dimension
using MultivariateStats                   # NOT @reexport: avoids pulling in MultivariateStats names we don't need
import MultivariateStats: fit, predict    # we extend `fit` and `predict` with new method tables
export indim, outdim                      # exposed here because StatsBase doesn't export them
using OrdinaryDiffEq                      # provides FunctionMap solver for DiscreteProblem
using ProgressMeter
using Random
import AbstractGPs: ColVecs, RowVecs    # import before @reexport to allow constructor extension in utils.jl
@reexport using AbstractGPs             # to expose kernel types and `Kernel`
using SciMLBase
# Re-export SciML problem types under DelayDynamics. We extend `DiscreteProblem`
# and `solve` via *qualified* `SciMLBase.foo(...)` definitions in dynamics/sciml.jl
# (no `import`, no shadowing — `using` already brings them into scope for calls
# and re-export).
export DiscreteProblem, EnsembleProblem, EnsembleSolution, EnsembleSummary, solve, remake
@reexport using Statistics
@reexport using StatsBase
using UMAP


## Internal submodules ##

include("utils.jl")

include("DiffusionMaps/DiffusionMaps.jl")
using .DiffusionMaps
export DiffusionMap

include("ConsensusUMAPs/ConsensusUMAPs.jl")
using .ConsensusUMAPs
export ConsensusUMAP
export spatial_median

include("HeteroscedasticGPs/HeteroscedasticGPs.jl")
using .HeteroscedasticGPs
export GaussianProcess
export HomoscedasticGP
export HeteroscedasticGP, MLHGP, ImprovedMLHGP
export save_gp, load_gp


## Stage 1: encoding ##

include("encoding/encoder.jl")
export Encoder
export Embedding
export delay_window, uses_umap

include("encoding/apply.jl")
include("encoding/encode.jl")
export predict_step, predict_step!, make_step_cache
include("encoding/embedding.jl")


## Stage 2: predictors (shared GP layer) ##

include("prediction/predictor.jl")
include("prediction/sample.jl")
export Predictor

include("prediction/train.jl")


## Stage 3: propagation ##

include("propagation/propagator.jl")
export Propagator
export PropMode, DeltaMode, ValueMode
export AbstractDataPropagator, AbstractPhasePropagator
export DeltaPropagator, ValuePropagator, JointPropagator
# Abstract mode-qualified types
export DataDeltaPropagator, DataValuePropagator
export ExtendedDataDeltaPropagator, ExtendedDataValuePropagator
export PhaseDeltaPropagator, PhaseValuePropagator
# Independent concrete types
export IndepDataDeltaPropagator, IndepDataValuePropagator, JointIndepDataPropagator
export IndepExtendedDataDeltaPropagator, IndepExtendedDataValuePropagator, JointIndepExtendedDataPropagator
export IndepPhaseDeltaPropagator, IndepPhaseValuePropagator, JointIndepPhasePropagator
# Backward-compatible aliases (still exported)
export DataDeltaPropagator, DataValuePropagator, JointDataPropagator
export ExtendedDataDeltaPropagator, ExtendedDataValuePropagator, JointExtendedDataPropagator
export PhaseDeltaPropagator, PhaseValuePropagator, JointPhasePropagator
# PCA concrete types
export PCADataDeltaPropagator, PCADataValuePropagator, JointPCADataPropagator
export PCADeltaPhasePropagator, PCAValuePhasePropagator, JointPCAPhasePropagator

include("propagation/sample.jl")
export mixture

include("propagation/train.jl")


## Stage 4: decoding ##

include("decoding/decoder.jl")
export Decoder
export FiniteDecoder

include("decoding/sample.jl")

include("decoding/train.jl")


## Stage 5: dynamics ##

include("dynamics/dynamics.jl")
export Dynamics
export DataDynamics
export ExtendedDataDynamics
export PhaseDynamics

include("dynamics/problem.jl")

include("dynamics/solution.jl")   # All solution types — must precede sciml.jl and system.jl
# Abstract solution base types
export DelaySolution, DataSolution, PhaseSolution
# Concrete solution types
export DiscreteDelaySolution, EnsembleDelaySolution
export DiscreteDataSolution, EnsembleDataSolution
export DiscretePhaseSolution, EnsemblePhaseSolution
export DelayEnsembleStatistic, DelayEnsembleSummary, DelaySummaryStatistics

include("dynamics/sciml.jl")    # DelayStepParams + DiscreteProblem/EnsembleProblem + solve

include("dynamics/system.jl")   # DelayDynamicalSystem + trajectory()
export DelayDynamicalSystem
# Note: `step!`, `trajectory`, `reinit!`, `current_state`, `current_time`,
# `initial_state`, `initial_time`, `dimension`, `ParallelDynamicalSystem`,
# `StateSpaceSet` are all re-exported via `@reexport using DynamicalSystemsBase`
# at the top of this module. We extend them via `import` — DO NOT export again
# from here (would create competing bindings and clash if users also
# `using DynamicalSystems` separately).


## Stage 7: evaluation ##

include("evaluation/wis.jl")
export wis

end  # module
