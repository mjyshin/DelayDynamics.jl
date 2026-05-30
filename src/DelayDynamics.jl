module DelayDynamics

#================#
#= Dependencies =#
#================#

using Reexport    # must come before any @reexport
using Arpack
using ComponentArrays
using DifferentiationInterface
import DynamicalSystemsBase: StateSpaceSet  # import before @reexport to allow constructor extension in utils.jl
@reexport using DynamicalSystemsBase    # brings StateSpaceSet, trajectory, step!,
                                         # reinit!, current_state, current_time,
                                         # initial_state, initial_time, dimension, …
# `import` (NOT `using`) lets us add methods to these without shadowing.
import DynamicalSystemsBase: trajectory, step!, reinit!,
    current_state, current_time, initial_state, initial_time,
    current_parameters, initial_parameters, set_state!,
    isdiscretetime
import DynamicalSystemsBase.StateSpaceSets: dimension
using Distances
using Distributions
using JLD2
using LinearAlgebra
@reexport using MultivariateStats    # to expose fit / predict / indim / outdim
import MultivariateStats: fit         # we extend `fit` with new method tables
using NearestNeighbors
using Optim
using OrdinaryDiffEq
using Random
using ParameterHandling
using ProgressMeter
import AbstractGPs: ColVecs, RowVecs  # import before @reexport to allow constructor extension in utils.jl
@reexport using AbstractGPs          # to expose kernel types and `Kernel`
using SciMLBase
# Re-export SciML problem types under DelayDynamics. We extend `DiscreteProblem`
# and `solve` via *qualified* `SciMLBase.foo(...)` definitions in dynamics/sciml.jl
# (no `import`, no shadowing — `using` already brings them into scope for calls
# and re-export).
export DiscreteProblem, EnsembleProblem, EnsembleSolution, solve, remake
using SparseArrays
using SpecialFunctions
@reexport using Statistics
@reexport using StatsBase
using UMAP
using Zygote


#=======================#
#= Internal submodules =#
#=======================#

include("utils.jl")

include("DiffusionMaps/DiffusionMaps.jl")
using .DiffusionMaps
import .DiffusionMaps: transform     # extend `transform` for `Encoder` and friends
export DiffusionMap
# `transform` is also exported via the @reexport from DiffusionMaps below if
# `transform` is exported there; we explicitly export here too since we extend it.
export transform

include("ConsensusUMAPs/ConsensusUMAPs.jl")
using .ConsensusUMAPs
export ConsensusUMAP

# Extend DiffusionMaps.transform (the package's canonical transform generic) with
# ConsensusUMAP dispatch. Both methods delegate to predict, which is defined in
# ConsensusUMAPs and extended on MultivariateStats.predict.
transform(c::ConsensusUMAP, X::AbstractMatrix{<:Real}) = predict(c, X)
transform(c::ConsensusUMAP, x::AbstractVector{<:Real}) = predict(c, x)

include("HeteroscedasticGPs/HeteroscedasticGPs.jl")
using .HeteroscedasticGPs
export GaussianProcess
export HomoscedasticGP
export HeteroscedasticGP, MLHGP, ImprovedMLHGP
export save_gp, load_gp


#======================#
#= Stage 1: encoding  =#
#======================#

include("encoding/encoder.jl")
export Encoder
export NoStage
export VarReducer
export PhaseReducer
export delay_rows
export delay_window
export uses_umap

include("encoding/reducer_helpers.jl")

include("encoding/embedding.jl")
export Embedding

include("encoding/apply.jl")
include("encoding/encode.jl")
# `transform` already exported above (extends DiffusionMaps.transform)
export transform!
export transform_extended!
export transform_step
export transform_step!
export transform_step_extended!
export EncoderCache
export make_cache
export make_step_cache

include("encoding/embed.jl")


#=========================================#
#= Stage 2: predictors (shared GP layer) =#
#=========================================#

include("predictors/predictor.jl")
export Predictor, FinitePredictor, BatchFinitePredictor

include("predictors/train.jl")


#========================#
#= Stage 3: propagation =#
#========================#

include("propagation/propagator.jl")
export Propagator
export PropMode, DeltaMode, ValueMode
export DataPropagator
export DataDeltaPropagator
export DataValuePropagator
export JointDataPropagator
export ExtendedDataPropagator
export ExtendedDataDeltaPropagator
export ExtendedDataValuePropagator
export JointExtendedDataPropagator
export PhasePropagator
export PhaseDeltaPropagator
export PhaseValuePropagator
export JointPhasePropagator
export DeltaPropagator
export ValuePropagator
export JointPropagator
export FiniteDataPropagator, FinitePhasePropagator

include("propagation/sample.jl")
export mixture

include("propagation/train.jl")


#======================#
#= Stage 4: decoding =#
#======================#

include("decoding/decoder.jl")
export Decoder
export FiniteDecoder

include("decoding/sample.jl")

include("decoding/train.jl")


#======================#
#= Stage 5: dynamics =#
#======================#

include("dynamics/dynamics.jl")
export Dynamics
export AbstractDataDynamics
export DataDynamics
export SimpleDataDynamics   # backward-compat alias for DataDynamics
export ExtendedDataDynamics
export PhaseDynamics

include("dynamics/problem.jl")

include("dynamics/sciml.jl")   # DelayStepParams + DiscreteProblem/EnsembleProblem extensions
                                # (needed by system.jl below)

include("dynamics/system.jl")
export DelayDynamicalSystem, Trajectories, TrajectoryStat
# Note: `step!`, `trajectory`, `reinit!`, `current_state`, `current_time`,
# `initial_state`, `initial_time`, `dimension`, `ParallelDynamicalSystem`,
# `StateSpaceSet` are all re-exported via `@reexport using DynamicalSystemsBase`
# at the top of this module. We extend them via `import` — DO NOT export again
# from here (would create competing bindings and clash if users also
# `using DynamicalSystems` separately).


#=========================#
#= Stage 7: evaluation   =#
#=========================#

include("evaluation/wis.jl")
export wis

end  # module
