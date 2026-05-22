#===========#
#= Encoder =#
#===========#

struct Encoder{D, P}
    d::Int
    τ::Int
    vars::Union{Nothing, AbstractVector{Int}}
    std_data::Union{Nothing, ZScoreTransform}
    reduce_vars::Union{Nothing, AbstractVector{<:PCA}, AbstractVector{<:UMAP.UMAPResult}, AbstractVector{<:DiffusionMap}}
    std_vars::Union{Nothing, ZScoreTransform}
    reduce_phase::Union{Nothing, PCA, UMAP.UMAPResult, DiffusionMap}
    std_phase::Union{Nothing, ZScoreTransform}
    kwargs_pca::NamedTuple
    kwargs_umap::NamedTuple
    kwargs_dmap::NamedTuple

    function Encoder{D, P}(
        d::Int,
        τ::Int,
        vars::Union{Nothing, AbstractVector{Int}},
        std_data::Union{Nothing, ZScoreTransform},
        reduce_vars::Union{Nothing, AbstractVector{<:PCA}, AbstractVector{<:UMAP.UMAPResult}, AbstractVector{<:DiffusionMap}},
        std_vars::Union{Nothing, ZScoreTransform},
        reduce_phase::Union{Nothing, PCA, UMAP.UMAPResult, DiffusionMap},
        std_phase::Union{Nothing, ZScoreTransform},
        kwargs_pca::NamedTuple,
        kwargs_umap::NamedTuple,
        kwargs_dmap::NamedTuple
    ) where {D, P}
        if isnothing(vars)
            @assert isnothing(reduce_vars)
        else
            @assert all(1 .≤ vars .≤ D)
            if !isnothing(reduce_vars)
                @assert length(vars) == length(reduce_vars) "Dimensions mismatch."
            end
        end

        new{D, P}(d, τ, vars, std_data, reduce_vars, std_vars, reduce_phase, std_phase, kwargs_pca, kwargs_umap, kwargs_dmap)
    end
end

Base.size(::Encoder{D, P}) where {D, P} = (D, P)
Base.size(enc::Encoder, i::Int) = size(enc)[i]
