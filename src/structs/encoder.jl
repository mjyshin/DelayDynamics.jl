#===========#
#= Encoder =#
#===========#

struct Encoder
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
    dims_data::Int
    dims_phase::Int
    function Encoder(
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
        kwargs_dmap::NamedTuple,
        dims_data::Int,
        dims_phase::Int
    )
        if isnothing(vars) @assert isnothing(reduce_vars)
        else
            @assert all(0 .< vars .≤ dims_data)
            if !isnothing(reduce_vars) @assert length(vars) == length(reduce_vars) "Dimensions mismatch." end
        end
        new(
            d,
            τ,
            vars,
            std_data,
            reduce_vars,
            std_vars,
            reduce_phase,
            std_phase,
            kwargs_pca,
            kwargs_umap,
            kwargs_dmap,
            dims_data,
            dims_phase
        )
    end
end
