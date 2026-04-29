#====================#
#= Data propagators =#
#====================#

abstract type Propagator end
abstract type DataPropagator <: Propagator end

struct DataDeltaPropagator <: DataPropagator
    model::AbstractMatrix{<:AbstractGPs.PosteriorGP}
    θ::AbstractMatrix{<:NamedTuple}
    lml::AbstractMatrix{<:Real}
    kernel::Kernel
    vars::AbstractVector{Int}
    Δt::AbstractVector{Int}
    dims_data::Int
    dims_phase::Int
    function DataDeltaPropagator(
        model::AbstractMatrix{<:AbstractGPs.PosteriorGP},
        θ::AbstractMatrix{<:NamedTuple},
        lml::AbstractMatrix{<:Real},
        kernel::Kernel,
        vars::AbstractVector{Int},
        Δt::AbstractVector{Int},
        dims_data::Int,
        dims_phase::Int
    )
        @assert length(vars) == length(unique(vars)) "Repeated variables."
        @assert all(0 .< vars .≤ dims_data) "Invalid variables."
        @assert length(Δt) == length(unique(Δt)) "Repeated time lags."
        @assert all(Δt .> 0) "Invalid time lags."
        @assert size(model) == size(θ) == size(lml) == (length(vars), length(Δt)) "Model size mismatch."
        i, j = sortperm(vars), sortperm(Δt)
        new(model[i, j], θ[i, j], lml[i, j], kernel, vars[i], Δt[j], dims_data, dims_phase)
    end
end

struct DataValuePropagator <: DataPropagator
    model::AbstractMatrix{<:AbstractGPs.PosteriorGP}
    θ::AbstractMatrix{<:NamedTuple}
    lml::AbstractMatrix{<:Real}
    kernel::Kernel
    vars::AbstractVector{Int}
    Δt::AbstractVector{Int}
    dims_data::Int
    dims_phase::Int
    function DataValuePropagator(
        model::AbstractMatrix{<:AbstractGPs.PosteriorGP},
        θ::AbstractMatrix{<:NamedTuple},
        lml::AbstractMatrix{<:Real},
        kernel::Kernel,
        vars::AbstractVector{Int},
        Δt::AbstractVector{Int},
        dims_data::Int,
        dims_phase::Int
    )
        @assert length(vars) == length(unique(vars)) "Repeated variables."
        @assert all(0 .< vars .≤ dims_data) "Invalid variables."
        @assert length(Δt) == length(unique(Δt)) "Repeated time lags."
        @assert all(Δt .> 0) "Invalid time lags."
        @assert size(model) == size(θ) == size(lml) == (length(vars), length(Δt)) "Model size mismatch."
        i, j = sortperm(vars), sortperm(Δt)
        new(model[i, j], θ[i, j], lml[i, j], kernel, vars[i], Δt[j], dims_data, dims_phase)
    end
end

struct JointDataPropagator <: DataPropagator
    delta::DataDeltaPropagator
    value::DataValuePropagator
    vars::AbstractVector{Int}
    Δt::AbstractVector{Int}
    dims_data::Int
    dims_phase::Int
    function JointDataPropagator(
        delta::DataDeltaPropagator,
        value::DataValuePropagator,
        vars::AbstractVector{Int},
        Δt::AbstractVector{Int},
        dims_data::Int,
        dims_phase::Int
    )
        @assert dims_data == delta.dims_data == value.dims_data "Data dimensions mismatch."
        @assert dims_phase == delta.dims_phase == value.dims_phase "Phase dimensions mismatch."
        @assert vars == union(delta.vars, value.vars) "Invalid variables."
        @assert Δt == union(delta.Δt, value.Δt) "Invalid time lags."
        new(delta, value, vars, Δt, dims_data, dims_phase)
    end
end
JointDataPropagator(delta::DataDeltaPropagator, value::DataValuePropagator) = begin
    JointDataPropagator(delta, value, union(delta.vars, value.vars), union(delta.Δt, value.Δt), delta.dims_data, delta.dims_phase)
end


#=====================#
#= Phase propagators =#
#=====================#

abstract type PhasePropagator <: Propagator end

struct PhaseDeltaPropagator <: PhasePropagator
    model::AbstractMatrix{<:AbstractGPs.PosteriorGP}
    θ::AbstractMatrix{<:NamedTuple}
    lml::AbstractMatrix{<:Real}
    kernel::Kernel
    Δt::AbstractVector{Int}
    dims_phase::Int
    function PhaseDeltaPropagator(
        model::AbstractMatrix{<:AbstractGPs.PosteriorGP},
        θ::AbstractMatrix{<:NamedTuple},
        lml::AbstractMatrix{<:Real},
        kernel::Kernel,
        Δt::AbstractVector{Int},
        dims_phase::Int
    )
        @assert length(Δt) == length(unique(Δt)) "Repeated time lags."
        @assert all(Δt .> 0) "Invalid time lags."
        @assert size(model) == size(θ) == size(lml) == (dims_phase, length(Δt)) "Model size mismatch."
        j = sortperm(Δt)
        new(model[:, j], θ[:, j], lml[:, j], kernel, Δt[j], dims_phase)
    end
end

struct PhaseValuePropagator <: PhasePropagator
    model::AbstractMatrix{<:AbstractGPs.PosteriorGP}
    θ::AbstractMatrix{<:NamedTuple}
    lml::AbstractMatrix{<:Real}
    kernel::Kernel
    Δt::AbstractVector{Int}
    dims_phase::Int
    function PhaseValuePropagator(
        model::AbstractMatrix{<:AbstractGPs.PosteriorGP},
        θ::AbstractMatrix{<:NamedTuple},
        lml::AbstractMatrix{<:Real},
        kernel::Kernel,
        Δt::AbstractVector{Int},
        dims_phase::Int
    )
        @assert length(Δt) == length(unique(Δt)) "Repeated time lags."
        @assert all(Δt .> 0) "Invalid time lags."
        @assert size(model) == size(θ) == size(lml) == (dims_phase, length(Δt)) "Model size mismatch."
        j = sortperm(Δt)
        new(model[:, j], θ[:, j], lml[:, j], kernel, Δt[j], dims_phase)
    end
end

struct JointPhasePropagator <: PhasePropagator
    delta::PhaseDeltaPropagator
    value::PhaseValuePropagator
    Δt::AbstractVector{Int}
    dims_phase::Int
    function JointPhasePropagator(
        delta::PhaseDeltaPropagator,
        value::PhaseValuePropagator,
        Δt::AbstractVector{Int},
        dims_phase::Int
    )
        @assert dims_phase == delta.dims_phase == value.dims_phase "Phase dimensions mismatch."
        @assert Δt == union(delta.Δt, value.Δt) "Invalid time lags."
        new(delta, value, Δt, dims_phase)
    end
end
JointPhasePropagator(delta::PhaseDeltaPropagator, value::PhaseValuePropagator) = begin
    JointPhasePropagator(delta, value, union(delta.Δt, value.Δt), delta.dims_phase)
end
