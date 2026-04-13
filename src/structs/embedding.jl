#====================#
#= Simple embedding =#
#====================#

abstract type Embedding end

struct PhaseEmbedding <: Embedding
    d::Int
    τ::Int
    vars::AbstractVector{Int}
    std_data::Union{Nothing, ZScoreTransform}
    reduce_vars::Union{Nothing, AbstractVector{<:PCA}, AbstractVector{<:UMAP.UMAPResult}}
    std_vars::Union{Nothing, ZScoreTransform}
    reduce_phase::Union{Nothing, PCA, UMAP.UMAPResult}
    std_phase::Union{Nothing, ZScoreTransform}
    dims_data::Int
    dims_phase::Int
    type_vars::Symbol
    type_phase::Symbol
    kwargs_pca::NamedTuple
    kwargs_umap::NamedTuple
    function PhaseEmbedding(
        d::Int,
        τ::Int,
        vars::AbstractVector{Int},
        std_data::Union{Nothing, ZScoreTransform},
        reduce_vars::Union{Nothing, AbstractVector{<:PCA}, AbstractVector{<:UMAP.UMAPResult}},
        std_vars::Union{Nothing, ZScoreTransform},
        reduce_phase::Union{Nothing, PCA, UMAP.UMAPResult},
        std_phase::Union{Nothing, ZScoreTransform},
        dims_data::Int,
        dims_phase::Int,
        type_vars::Symbol,
        type_phase::Symbol,
        kwargs_pca::NamedTuple,
        kwargs_umap::NamedTuple
    )
        if type_vars == :none @assert isnothing(reduce_vars)
        else
            if type_vars == :pca @assert typeof(reduce_vars) <: AbstractVector{<:PCA}
            else @assert typeof(reduce_vars) <: AbstractVector{<:UMAP.UMAPResult}
            end
            @assert length(vars) == length(reduce_vars) "Dimensions mismatch."
        end
        if type_phase == :none @assert isnothing(reduce_phase)
        elseif type_phase == :pca @assert typeof(reduce_phase) <: PCA
        else @assert typeof(reduce_phase) <: UMAP.UMAPResult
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
            dims_data,
            dims_phase,
            type_vars,
            type_phase,
            kwargs_pca,
            kwargs_umap
        )
    end
end


#======================#
#= Ensemble embedding =#
#======================#

Base.:≈(std1::ZScoreTransform, std2::ZScoreTransform) = begin
    std1 = getfield.(Ref(std1), fieldnames(ZScoreTransform))
    std2 = getfield.(Ref(std2), fieldnames(ZScoreTransform))
    all(std1 .== std2)
end
Base.:≈(std1::Nothing, std2::Nothing) = true

struct EnsembleEmbedding <: Embedding
    d::Int
    τ::Int
    vars::AbstractVector{Int}
    std_data::Union{Nothing, ZScoreTransform}
    reduce_vars::Union{Nothing, AbstractVector{<:PCA}, AbstractVector{<:AbstractVector{<:UMAP.UMAPResult}}}
    std_vars::Union{Nothing, ZScoreTransform, AbstractVector{<:ZScoreTransform}}
    reduce_phase::Union{Nothing, AbstractVector{<:PCA}, AbstractVector{<:UMAP.UMAPResult}}
    std_phase::Union{Nothing, AbstractVector{<:ZScoreTransform}}
    dims_data::Int
    dims_phase::AbstractVector{Int}
    type_vars::Symbol
    type_phase::Symbol
    kwargs_pca::NamedTuple
    kwargs_umap::NamedTuple
    function EnsembleEmbedding(
        d::Int,
        τ::Int,
        vars::AbstractVector{Int},
        std_data::Union{Nothing, ZScoreTransform},
        reduce_vars::Union{Nothing, AbstractVector{<:PCA}, AbstractVector{<:AbstractVector{<:UMAP.UMAPResult}}},
        std_vars::Union{Nothing, ZScoreTransform, AbstractVector{<:ZScoreTransform}},
        reduce_phase::Union{Nothing, AbstractVector{<:PCA}, AbstractVector{<:UMAP.UMAPResult}},
        std_phase::Union{Nothing, AbstractVector{<:ZScoreTransform}},
        dims_data::Int,
        dims_phase::AbstractVector{Int},
        type_vars::Symbol,
        type_phase::Symbol,
        kwargs_pca::NamedTuple,
        kwargs_umap::NamedTuple
    )
        umap_vars = type_vars == :umap
        umap_phase = type_phase == :umap
        @assert umap_vars || umap_phase

        n_ensemble = length(dims_phase)
        simple = n_ensemble == 1
        dims_phase = simple ? dims_phase[1] : dims_phase
        if isnothing(reduce_vars) @assert type_vars == :none
        else
            if typeof(reduce_vars) <: AbstractVector{<:PCA}
                @assert type_vars == :pca
                @assert length(vars) == length(reduce_vars) "Dimensions mismatch."
            else
                @assert umap_vars
                @assert all(length(vars) .== length.(reduce_vars)) "Dimensions mismatch."
                reduce_vars = simple ? reduce_vars[1] : reduce_vars
                if !isnothing(std_vars)
                    @assert typeof(std_vars) <: AbstractVector{<:ZScoreTransform}
                    @assert length(std_vars) == n_ensemble
                    std_vars = simple ? std_vars[1] : std_vars
                    if !isnothing(reduce_phase)
                        @assert length(reduce_phase) == n_ensemble
                        reduce_phase = simple ? reduce_phase[1] : reduce_phase
                    end
                    if !isnothing(std_phase)
                        @assert length(std_phase) == n_ensemble
                        std_phase = simple ? std_phase[1] : std_phase
                    end
                end
            end
        end
        if isnothing(reduce_phase) @assert type_phase == :none
        else
            if typeof(reduce_phase) <: AbstractVector{<:PCA} @assert type_phase == :pca
            else @assert umap_phase
            end
        end
        args = (
            d,
            τ,
            vars,
            std_data,
            reduce_vars,
            std_vars,
            reduce_phase,
            std_phase,
            dims_data,
            dims_phase,
            type_vars,
            type_phase,
            kwargs_pca,
            kwargs_umap
        )
        if n_ensemble == 1 return PhaseEmbedding(args...) end
        new(args...)
    end
end
EnsembleEmbedding(emb::AbstractVector{PhaseEmbedding}) = begin
    if length(emb) == 1 return emb[1] end

    @assert length(unique(getfield.(emb, :d))) == 1
    @assert length(unique(getfield.(emb, :τ))) == 1
    @assert length(unique(getfield.(emb, :vars))) == 1
    @assert all(getfield.(emb[2:end], :std_data) .≈ Ref(emb[1].std_data))
    @assert length(unique(getfield.(emb, :dims_data))) == 1
    @assert length(unique(getfield.(emb, :type_vars))) == 1
    @assert length(unique(getfield.(emb, :type_phase))) == 1
    @assert length(unique(getfield.(emb, :kwargs_pca))) == 1
    @assert length(unique(getfield.(emb, :kwargs_umap))) == 1
    umap_vars = emb[1].type_vars == :umap
    umap_phase = emb[1].type_phase == :umap
    @assert umap_vars || umap_phase
    if !umap_vars @assert all(getfield.(emb[2:end], :std_vars) .≈ Ref(emb[1].std_vars)) end

    reduce_vars = umap_vars ? getfield.(emb, :reduce_vars) : emb[1].reduce_vars
    std_vars = umap_vars ?
        isnothing(emb[1].std_vars) ?
            emb[1].std_vars :    # umap and no std
        getfield.(emb, :std_vars) :    # umap and std
    emb[1].std_vars    # no umap
    reduce_phase = umap_vars ?
        emb[1].type_phase == :none ?
            emb[1].reduce_phase :    # prev umap and no reduce
        getfield.(emb, :reduce_phase) :    # prev umap and reduce
    getfield.(emb, :reduce_phase)    # prev no umap and umap
    std_phase = isnothing(emb[1].std_phase) ?
        emb[1].std_phase :    # no std
    getfield.(emb, :std_phase)    # std
    dims_phase = getfield.(emb, :dims_phase)

    EnsembleEmbedding(
        emb[1].d,
        emb[1].τ,
        emb[1].vars,
        emb[1].std_data,
        reduce_vars,
        std_vars,
        reduce_phase,
        std_phase,
        emb[1].dims_data,
        dims_phase,
        emb[1].type_vars,
        emb[1].type_phase,
        emb[1].kwargs_pca,
        emb[1].kwargs_umap
    )
end


#=====================#
#= Utility functions =#
#=====================#

Base.getindex(emb::EnsembleEmbedding, i::Union{Int, AbstractVector{Int}}) = begin
    checkbounds(emb, i)
    reduce_vars = emb.type_vars == :umap ? emb.reduce_vars[i] : emb.reduce_vars
    std_vars = typeof(emb.std_vars) <: AbstractVector{<:ZScoreTransform} ? emb.std_vars[i] : emb.std_vars
    reduce_phase = emb.type_phase == :none ? emb.red_phase : emb.reduce_phase[i]
    std_phase = isnothing(emb.std_phase) ? emb.std_phase : emb.std_phase[i]

    Embedding = typeof(i) == Int ? PhaseEmbedding : EnsembleEmbedding
    Embedding(
        emb.d,
        emb.τ,
        emb.vars,
        emb.std_data,
        reduce_vars,
        std_vars,
        reduce_phase,
        std_phase,
        emb.dims_data,
        emb.dims_phase[i],
        emb.type_vars,
        emb.type_phase,
        emb.kwargs_pca,
        emb.kwargs_umap
    )
end
