#======================#
#= Simple propagators =#
#======================#

abstract type Propagator end
abstract type PhasePropagator <: Propagator end

struct DeltaPropagator <: PhasePropagator
    model::AbstractMatrix{<:AbstractGPs.PosteriorGP}
    θ::AbstractMatrix{<:NamedTuple}
    lml::AbstractMatrix{<:Real}
    kernel::Kernel
    dims_data::Int
    dims_phase::Int
    vars::AbstractVector{Int}
    Δt::AbstractVector{Int}
    function DeltaPropagator(
        model::AbstractMatrix{<:AbstractGPs.PosteriorGP},
        θ::AbstractMatrix{<:NamedTuple},
        lml::AbstractMatrix{<:Real},
        kernel::Kernel,
        dims_data::Int,
        dims_phase::Int,
        vars::AbstractVector{Int},
        Δt::AbstractVector{Int}
    )
        @assert length(vars) == length(unique(vars)) "Repeated variables."
        @assert all(vars .> 0) "Invalid variables."
        @assert length(Δt) == length(unique(Δt)) "Repeated time lags."
        @assert all(Δt .> 0) "Invalid time lags."
        @assert size(model) == size(θ) == size(lml) == (length(vars), length(Δt)) "Model size mismatch."
        i, j = sortperm(vars), sortperm(Δt)
        new(model[i, j], θ[i, j], lml[i, j], kernel, dims_data, dims_phase, vars[i], Δt[j])
    end
end

struct DataPropagator <: PhasePropagator
    model::AbstractMatrix{<:AbstractGPs.PosteriorGP}
    θ::AbstractMatrix{<:NamedTuple}
    lml::AbstractMatrix{<:Real}
    kernel::Kernel
    dims_data::Int
    dims_phase::Int
    vars::AbstractVector{Int}
    Δt::AbstractVector{Int}
    function DataPropagator(
        model::AbstractMatrix{<:AbstractGPs.PosteriorGP},
        θ::AbstractMatrix{<:NamedTuple},
        lml::AbstractMatrix{<:Real},
        kernel::Kernel,
        dims_data::Int,
        dims_phase::Int,
        vars::AbstractVector{Int},
        Δt::AbstractVector{Int}
    )
        @assert length(vars) == length(unique(vars)) "Repeated variables."
        @assert all(vars .> 0) "Invalid variables."
        @assert length(Δt) == length(unique(Δt)) "Repeated time lags."
        @assert all(Δt .> 0) "Invalid time lags."
        @assert size(model) == size(θ) == size(lml) == (length(vars), length(Δt)) "Model size mismatch."
        i, j = sortperm(vars), sortperm(Δt)
        new(model[i, j], θ[i, j], lml[i, j], kernel, dims_data, dims_phase, vars[i], Δt[j])
    end
end

struct JointPropagator <: PhasePropagator
    delta::DeltaPropagator
    data::DataPropagator
    dims_data::Int
    dims_phase::Int
    vars::AbstractVector{Int}
    Δt::AbstractVector{Int}
    function JointPropagator(
        delta::DeltaPropagator,
        data::DataPropagator,
        dims_data::Int,
        dims_phase::Int,
        vars::AbstractVector{Int},
        Δt::AbstractVector{Int}
    )
        @assert dims_data == delta.dims_data == data.dims_data "Data dimensions mismatch."
        @assert dims_phase == delta.dims_phase == data.dims_phase "Phase dimensions mismatch."
        @assert vars == union(delta.vars, data.vars) "Invalid variables."
        @assert Δt == union(delta.Δt, data.Δt) "Invalid time lags."
        new(delta, data, dims_data, dims_phase, vars, Δt)
    end
end
JointPropagator(delta::DeltaPropagator, data::DataPropagator) = begin
    JointPropagator(delta, data, delta.dims_data, delta.dims_phase, union(delta.vars, data.vars), union(delta.Δt, data.Δt))
end
JointPropagator(data::DataPropagator, delta::DeltaPropagator) = JointPropagator(delta, data)


#=======================#
#= Ensemble propagator =#
#=======================#

struct EnsemblePropagator{T <: PhasePropagator} <: Propagator
    chain::AbstractVector{T}
    dims_data::Int
    dims_phase::AbstractVector{Int}
    vars::AbstractVector{Int}
    Δt::AbstractVector{Int}
    function EnsemblePropagator(
        chain::AbstractVector{<:PhasePropagator},
        dims_data::Int,
        dims_phase::AbstractVector{Int},
        vars::AbstractVector{Int},
        Δt::AbstractVector{Int}
    )
        @assert all(getfield.(chain, :dims_data) .== dims_data)
        @assert all(getfield.(chain, :dims_phase) .== dims_phase)
        @assert all(getfield.(chain, :vars) .== Ref(vars))
        @assert all(getfield.(chain, :Δt) .== Ref(Δt))
        @assert length(unique(typeof.(chain))) == 1
        if length(unique(chain)) == 1 return chain[1] end
        new{eltype(chain)}(chain, dims_data, dims_phase, vars, Δt)
    end
end
EnsemblePropagator(chain::AbstractVector{<:PhasePropagator}) = begin
    EnsemblePropagator(chain, chain[1].dims_data, getfield.(chain, :dims_phase), chain[1].vars, chain[1].Δt)
end

JointPropagator(delta::EnsemblePropagator{DeltaPropagator}, data::EnsemblePropagator{DataPropagator}) = begin
    chain = JointPropagator.(delta.chain, data.chain)
    EnsemblePropagator(chain, delta.dims_data, delta.dims_phase, chain[1].vars, chain[1].Δt)
end
JointPropagator(data::EnsemblePropagator{DataPropagator}, delta::EnsemblePropagator{DeltaPropagator}) = JointPropagator(delta, data)


#=====================#
#= Utility functions =#
#=====================#

Base.getindex(prop::EnsemblePropagator, i::Int) = prop.chain[i]
Base.getindex(prop::EnsemblePropagator, i::AbstractVector{Int}) = EnsemblePropagator(prop.chain[i])
