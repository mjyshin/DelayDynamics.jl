#====================#
#= Data propagators =#
#====================#

abstract type Propagator{P, T} end
abstract type DataPropagator{P, D, T} <: Propagator{P, T} end

Base.size(::DataPropagator{P, D, T}) where {P, D, T} = (P, D, T)
Base.size(prop::DataPropagator, i::Int) = size(prop)[i]

struct DataDeltaPropagator{P, D, T} <: DataPropagator{P, D, T}
    model::Predictor{2, P, D, T}
    vars::AbstractVector{Int}
    Δt::AbstractVector{Int}

    function DataDeltaPropagator(
        model::Predictor{2, P, D, T},
        vars::AbstractVector{Int},
        Δt::AbstractVector{Int}
    ) where {P, D, T}
        @assert length(vars) == D "Model size mismatch."
        @assert length(unique(vars)) == D "Repeated variables."
        @assert issorted(vars) "Unordered variables."
        @assert all(vars .> 0) "Invalid variables."
        @assert length(Δt) == T "Model size mismatch."
        @assert length(unique(Δt)) == T "Repeated time lags."
        @assert issorted(Δt) "Unordered time lags."
        @assert all(Δt .> 0) "Invalid time lags."

        new{P, D, T}(model, vars, Δt)
    end
end

struct DataValuePropagator{P, D, T} <: DataPropagator{P, D, T}
    model::Predictor{2, P, D, T}
    vars::AbstractVector{Int}
    Δt::AbstractVector{Int}

    function DataValuePropagator(
        model::Predictor{2, P, D, T},
        vars::AbstractVector{Int},
        Δt::AbstractVector{Int}
    ) where {P, D, T}
        @assert length(vars) == D "Model size mismatch."
        @assert length(unique(vars)) == D "Repeated variables."
        @assert issorted(vars) "Unordered variables."
        @assert all(vars .> 0) "Invalid variables."
        @assert length(Δt) == T "Model size mismatch."
        @assert length(unique(Δt)) == T "Repeated time lags."
        @assert issorted(Δt) "Unordered time lags."
        @assert all(Δt .> 0) "Invalid time lags."

        new{P, D, T}(model, vars, Δt)
    end
end

struct JointDataPropagator{P, D, T} <: DataPropagator{P, D, T}
    delta::DataDeltaPropagator{P, E, U} where {E, U}
    value::DataValuePropagator{P, F, V} where {F, V}
    vars::AbstractVector{Int}
    Δt::AbstractVector{Int}

    function JointDataPropagator(
        delta::DataDeltaPropagator{P, E, U},
        value::DataValuePropagator{P, F, V},
        vars::AbstractVector{Int},
        Δt::AbstractVector{Int}
    ) where {P, E, F, U, V}
        D = length(vars)
        @assert all([E, F] .≤ D)
        @assert vars == union(delta.vars, value.vars) "Invalid variables."
        T = length(Δt)
        @assert all([U, V] .≤ T)
        @assert Δt == union(delta.Δt, value.Δt) "Invalid time lags."

        new{P, D, T}(delta, value, vars, Δt)
    end
end
JointDataPropagator(delta::DataDeltaPropagator, value::DataValuePropagator) = begin
    JointDataPropagator(delta, value, union(delta.vars, value.vars), union(delta.Δt, value.Δt))
end


#=====================#
#= Phase propagators =#
#=====================#

abstract type PhasePropagator{P, T} <: Propagator{P, T} end

Base.size(::PhasePropagator{P, T}) where {P, T} = (P, P, T)
Base.size(prop::PhasePropagator, i::Int) = size(prop)[i]

struct PhaseDeltaPropagator{P, T} <: PhasePropagator{P, T}
    model::Predictor{2, P, P, T}
    Δt::AbstractVector{Int}

    function PhaseDeltaPropagator(
        model::Predictor{2, P, P, T},
        Δt::AbstractVector{Int}
    ) where {P, T}
        @assert length(Δt) == T "Model size mismatch."
        @assert length(unique(Δt)) == T "Repeated time lags."
        @assert issorted(Δt) "Unordered time lags."
        @assert all(Δt .> 0) "Invalid time lags."

        new{P, T}(model, Δt)
    end
end

struct PhaseValuePropagator{P, T} <: PhasePropagator{P, T}
    model::Predictor{2, P, P, T}
    Δt::AbstractVector{Int}

    function PhaseValuePropagator(
        model::Predictor{2, P, P, T},
        Δt::AbstractVector{Int}
    ) where {P, T}
        @assert length(Δt) == T "Model size mismatch."
        @assert length(unique(Δt)) == T "Repeated time lags."
        @assert issorted(Δt) "Unordered time lags."
        @assert all(Δt .> 0) "Invalid time lags."

        new{P, T}(model, Δt)
    end
end

struct JointPhasePropagator{P, T} <: PhasePropagator{P, T}
    delta::PhaseDeltaPropagator{P, U} where U
    value::PhaseValuePropagator{P, V} where V
    Δt::AbstractVector{Int}

    function JointPhasePropagator(
        delta::PhaseDeltaPropagator{P, U},
        value::PhaseValuePropagator{P, V},
        Δt::AbstractVector{Int}
    ) where {P, U, V}
        T = length(Δt)
        @assert all([U, V] .≤ T)
        @assert Δt == union(delta.Δt, value.Δt) "Invalid time lags."

        new{P, T}(delta, value, Δt)
    end
end
JointPhasePropagator(delta::PhaseDeltaPropagator, value::PhaseValuePropagator) = begin
    JointPhasePropagator(delta, value, union(delta.Δt, value.Δt))
end


#===========================#
#= Propagator constructors =#
#===========================#

DeltaPropagator(model::Predictor, vars::AbstractVector{Int}, Δt::AbstractVector{Int}) = begin
    DataDeltaPropagator(model, vars, Δt)
end
DeltaPropagator(model::Predictor, Δt::AbstractVector{Int}) = PhaseDeltaPropagator(model, Δt)

ValuePropagator(model::Predictor, vars::AbstractVector{Int}, Δt::AbstractVector{Int}) = begin
    DataValuePropagator(model, vars, Δt)
end
ValuePropagator(model::Predictor, Δt::AbstractVector{Int}) = PhaseValuePropagator(model, Δt)

JointPropagator(delta::DataDeltaPropagator, value::DataValuePropagator) = JointDataPropagator(delta, value)
JointPropagator(delta::PhaseDeltaPropagator, value::PhaseValuePropagator) = JointPhasePropagator(delta, value)
