#====================#
#= Embedding object =#
#====================#

struct Embedding
    d::Int
    τ::Int
    vars::AbstractVector{Int}
    std_data::Union{Nothing, ZScoreTransform}
    red_vars::Union{Nothing, Vector{<:PCA}, Vector{<:UMAP.UMAPResult}}
    std_vars::Union{Nothing, ZScoreTransform}
    red_phase::Union{Nothing, PCA, UMAP.UMAPResult}
    std_phase::Union{Nothing, ZScoreTransform}
    dims_data::Int
    dims_phase::Int
end


#===========================#
#= Encoding to phase space =#
#===========================#

function encode(
    Y::AbstractMatrix{<:Real},
    d::Int,
    τ::Int=1;
    vars::Union{Int, AbstractVector{Int}}=1:size(Y, 1),
    std_data::Bool=true,
    red_vars::Symbol=:none,
    std_vars::Bool=red_vars == :none ? false : true,
    red_phase::Symbol=:none,
    std_phase::Bool=red_phase == :none ? false : true,
    pratio::Real=0.99,
    min_dist::Real=0.5,
    kwargs_pca::NamedTuple=NamedTuple(),
    kwargs_umap::NamedTuple=NamedTuple()
)
    @assert red_vars ∈ [:none, :pca, :umap] "Keyword `red_vars` must be :none, :pca or :umap."
    @assert red_phase ∈ [:none, :pca, :umap] "Keyword `red_phase` must be :none, :pca or :umap."
    vars = length(vars) == 1 ? (vars[1]:vars[1]) : sort(vars)
    emb = (dims_data=size(Y, 1),)

    # (1) Standardization I
    if std_data
        std = emb.dims_data == 1 ? fit(ZScoreTransform, Y[:]) : fit(ZScoreTransform, Y)
        Y = emb.dims_data == 1 ? StatsBase.transform(std, Y[:])' : StatsBase.transform(std, Y)
        emb = (emb..., std_data=std)
    else
        emb = (emb..., std_data=nothing)
    end

    # (2) Delay embedding: Apply to EACH var in `vars`
    n = size(Y, 2) - (d - 1)*τ
    X = [
        i ∈ vars ?
            delay_embed(y, d, τ) :
        y[end-(n-1):end]'
    for (i, y) ∈ enumerate(eachrow(Y))]    # vector of matrices
    Y = Y[:, end-(n-1):end]

    # (3) Dimensionality reduction I: Apply to EACH var in `vars`
    if red_vars == :pca
        pca = Vector{PCA}(undef, length(vars))
        for (n, i) ∈ enumerate(vars)    # only var i ∈ vars
            pca_i = fit(PCA, X[i], pratio=pratio; kwargs_pca...)
            X[i] = predict(pca_i, X[i])
            pca[n] = pca_i
        end
        emb = (emb..., red_vars=pca)
    elseif red_vars == :umap
        umap = Vector{UMAP.UMAPResult}(undef, length(vars))
        for (n, i) ∈ enumerate(vars)    # only var i ∈ vars
            n_components = size(fit(PCA, X[i], pratio=pratio; kwargs_pca...))[2]
            umap_i = UMAP.fit(X[i], n_components, min_dist=min_dist; kwargs_umap...)
            X[i] = predict(umap_i, X[i])
            umap[n] = umap_i
        end
        emb = (emb..., red_vars=umap)
    else
        emb = (emb..., red_vars=nothing)
    end
    X = vcat(X...)

    # (4) Standardization II: Apply to ALL vars
    if std_vars
        std = fit(ZScoreTransform, X)
        X = StatsBase.transform(std, X)
        emb = (emb..., std_vars=std)
    else
        emb = (emb..., std_vars=nothing)
    end

    # (5) Dimensionality reduction II
    if red_phase == :pca
        pca = fit(PCA, X, pratio=pratio; kwargs_pca...)
        X = predict(pca, X)
        emb = (emb..., red_phase=pca)
    elseif red_phase == :umap
        n_components = size(fit(PCA, X, pratio=pratio; kwargs_pca...))[2]
        umap = UMAP.fit(X, n_components, min_dist=min_dist; kwargs_umap...)
        X = predict(umap, X)
        emb = (emb..., red_phase=umap)
    else
        emb = (emb..., red_phase=nothing)
    end

    # (6) Standardization III
    if std_phase
        std = fit(ZScoreTransform, X)
        X = StatsBase.transform(std, X)
        emb = (emb..., std_phase=std)
    else
        emb = (emb..., std_phase=nothing)
    end

    Z = vcat(Y, X)
    emb = (emb..., dims_phase=size(Z, 1))

    emb = Embedding(
        d,
        τ,
        vars,
        emb.std_data,
        emb.red_vars,
        emb.std_vars,
        emb.red_phase,
        emb.std_phase,
        emb.dims_data,
        emb.dims_phase
    )

    return emb, Z
end
encode(
    y::AbstractVector{<:Real},
    d::Int,
    τ::Int=1;
    std_data::Bool=true,
    red_vars::Symbol=:none,
    std_vars::Bool=red_vars == :none ? false : true,
    red_phase::Symbol=:none,
    std_phase::Bool=red_phase == :none ? false : true,
    pratio::Real=0.99,
    min_dist::Real=0.5,
    kwargs_pca::NamedTuple=NamedTuple(),
    kwargs_umap::NamedTuple=NamedTuple()
) = encode(
    y',
    d,
    τ,
    std_data=std_data,
    red_vars=red_vars,
    std_vars=std_vars,
    red_phase=red_phase,
    std_phase=std_phase,
    pratio=pratio,
    min_dist=min_dist,
    kwargs_pca=kwargs_pca,
    kwargs_umap=kwargs_umap
)

function encode(emb::Embedding, Y::AbstractMatrix{<:Real})
    # (1) Standardization I: apply to ALL vars
    Y = !isnothing(emb.std_data) ?
        emb.dims_data == 1 ?
            StatsBase.transform(emb.std_data, Y[:])' :
        StatsBase.transform(emb.std_data, Y) :
    Y

    # (2) Delay embedding: Apply to EACH var in `vars`
    n = size(Y, 2) - (emb.d - 1)*emb.τ
    X = [
        i ∈ emb.vars ?
            delay_embed(y, emb.d, emb.τ) :
        y[end-(n-1):end]'
    for (i, y) ∈ enumerate(eachrow(Y))]    # vector of matrices
    Y = Y[:, end-(n-1):end]

    # (3) Dimensionality reduction I: Apply to EACH var in `vars`
    if !isnothing(emb.red_vars)
        for (n, i) ∈ enumerate(emb.vars)    # only var i ∈ vars
            X[i] = predict(emb.red_vars[n], X[i])
        end
    end
    X = vcat(X...)

    # (4) Standardization II: Apply to ALL vars
    if !isnothing(emb.std_vars) X = StatsBase.transform(emb.std_vars, X) end

    # (5) Dimensionality reduction II
    if !isnothing(emb.red_phase) X = predict(emb.red_phase, X) end

    # (6) Standardization III
    if !isnothing(emb.std_phase) X = StatsBase.transform(emb.std_phase, X) end

    return vcat(Y, X)
end
encode(emb::Embedding, y::AbstractVector{<:Real}) = encode(emb, y')
