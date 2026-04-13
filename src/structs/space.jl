#======================#
#= Simple phase space =#
#======================#

abstract type Space end

struct PhaseSpace <: Space
    emb::PhaseEmbedding
    Z::AbstractMatrix{<:Real}
    dims_data::Int
    dims_phase::Int
    function PhaseSpace(
        emb::PhaseEmbedding,
        Z::AbstractMatrix{<:Real},
        dims_data::Int,
        dims_phase::Int
    )
        @assert dims_data == emb.dims_data
        @assert dims_phase == emb.dims_phase == size(Z, 1)
        new(emb, Z, dims_data, dims_phase)
    end
end
PhaseSpace(emb::PhaseEmbedding, Z::AbstractMatrix{<:Real}) = PhaseSpace(emb, Z, emb.dims_data, emb.dims_phase)
PhaseSpace(Z::AbstractMatrix{<:Real}, emb::PhaseEmbedding) = PhaseSpace(emb, Z)


#=======================#
#= Ensemble phase space =#
#=======================#

struct EnsembleSpace <: Space
    emb::EnsembleEmbedding
    Z::AbstractVector{<:AbstractMatrix{<:Real}}
    dims_data::Int
    dims_phase::AbstractVector{Int}
    function EnsembleSpace(
        emb::EnsembleEmbedding,
        Z::AbstractVector{<:AbstractMatrix{<:Real}},
        dims_data::Int,
        dims_phase::AbstractVector{Int}
    )
        @assert dims_data == emb.dims_data
        @assert all(dims_phase .== emb.dims_phase .== size.(Z, 1))
        @assert length(unique(size.(Z, 2))) == 1
        if length(emb) == 1 return PhaseSpace(space.emb[1], space.Z[1]) end
        new(emb, Z, dims_data, dims_phase)
    end
end
EnsembleSpace(emb::EnsembleEmbedding, Z::AbstractVector{<:AbstractMatrix{<:Real}}) = EnsembleSpace(emb, Z, emb.dims_data, emb.dims_phase)
EnsembleSpace(Z::AbstractVector{<:AbstractMatrix{<:Real}}, emb::EnsembleEmbedding) = EnsembleSpace(emb, Z)


#=====================#
#= Utility functions =#
#=====================#

Base.getindex(space::EnsembleSpace, i::Int) = begin
    checkbounds(space, i)
    PhaseSpace(space.emb[i], space.Z[i])
end
Base.getindex(space::EnsembleSpace, i::AbstractVector{Int}) = begin
    checkbounds(space, i)
    EnsembleSpace(space.emb[i], space.Z[i])
end
