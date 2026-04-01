#====================#
#= Embedding object =#
#====================#

struct Embedding
    d::Int
    τ::Int
    embed::AbstractVector{Int}
    std_data::Union{ZScoreTransform, Nothing}
    red_vars::Union{Vector{<:PCA}, Vector{<:UMAP.UMAPResult}, Nothing}
    std_vars::Union{ZScoreTransform, Nothing}
    red_phase::Union{PCA, UMAP.UMAPResult, Nothing}
    std_phase::Union{ZScoreTransform, Nothing}
    dims_in::Int
    dims_out::Int
end


#===========================#
#= Encoding to phase space =#
#===========================#

function encode(
    Y::AbstractMatrix{<:Real},
    d::Int,
    τ::Int=1;
    embed::Union{Int, AbstractVector{Int}}=1:size(Y, 1),
    std_data::Bool=true,
    red_vars::Symbol=:none,
    std_vars::Bool=red_vars == :none ? false : true,
    red_phase::Symbol=:none,
    std_phase::Bool=red_phase == :none ? false : true,
    pratio::Real=0.99,
    min_dist::Real=0.5,
    pca_kwargs::NamedTuple=NamedTuple(),
    umap_kwargs::NamedTuple=NamedTuple()
)
    @assert red_vars ∈ [:none, :pca, :umap]
    @assert red_phase ∈ [:none, :pca, :umap]
    pratio = red_vars ≠ :none && red_phase ≠ :none ? sqrt(pratio) : pratio
    embed = length(embed) == 1 ? (embed[1]:embed[1]) : sort(embed)
    emb = (dims_in=size(Y, 1),)

    # (1) Standardization I
    if std_data
        std = fit(ZScoreTransform, Y)
        Y = StatsBase.transform(std, Y)
        emb = (emb..., std_data=std)
    else
        emb = (emb..., std_data=nothing)
    end

    # (2) Delay embedding: Apply to EACH var in `embed`
    N = size(Y, 2) - (d - 1)*τ
    X = [
        i ∈ embed ? delay_embed(y, d, τ) :
        y[end-(N-1):end]'
    for (i, y) ∈ enumerate(eachrow(Y))]    # vector of matrices
    Y = Y[:, end-(N-1):end]

    # (3) Dimensionality reduction I: Apply to EACH var in `embed`
    if red_vars == :pca
        pca = Vector{PCA}(undef, length(embed))
        for (n, i) ∈ enumerate(embed)    # only var i ∈ embed
            pca_i = fit(PCA, X[i], pratio=pratio; pca_kwargs...)
            X[i] = predict(pca_i, X[i])
            pca[n] = pca_i
        end
        emb = (emb..., red_vars=pca)
    elseif red_vars == :umap
        umap = Vector{UMAP.UMAPResult}(undef, length(embed))
        for (n, i) ∈ enumerate(embed)    # only var i ∈ embed
            n_components = size(fit(PCA, X[i], pratio=pratio; pca_kwargs...))[2]
            umap_i = UMAP.fit(X[i], n_components, min_dist=min_dist; umap_kwargs...)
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
        pca = fit(PCA, X, pratio=pratio; pca_kwargs...)
        X = predict(pca, X)
        emb = (emb..., red_phase=pca)
    elseif red_phase == :umap
        n_components = size(fit(PCA, X, pratio=pratio; pca_kwargs...))[2]
        umap = UMAP.fit(X, n_components, min_dist=min_dist; umap_kwargs...)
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
    emb = (emb..., dims_out=size(Z, 1))

    emb = Embedding(
        d,
        τ,
        embed,
        emb.std_data,
        emb.red_vars,
        emb.std_vars,
        emb.red_phase,
        emb.std_phase,
        emb.dims_in,
        emb.dims_out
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
    pca_kwargs::NamedTuple=NamedTuple(),
    umap_kwargs::NamedTuple=NamedTuple()
) = encode(
    y',
    d,
    τ,
    std_data=std_data,
    red_vars=red_vars, std_vars=std_vars,
    red_phase=red_phase, std_phase=std_phase,
    pratio=pratio, min_dist=min_dist,
    pca_kwargs=pca_kwargs, umap_kwargs=umap_kwargs
)

function encode(emb::Embedding, Y::AbstractMatrix{<:Real})
    # (1) Standardization I: apply to ALL vars
    Ỹ = !isnothing(emb.std_data) ? StatsBase.transform(emb.std_data, Y) : copy(Y)

    # (2) Delay embedding: Apply to EACH var in `embed`
    N = size(Ỹ, 2) - (emb.d - 1)*emb.τ
    X = [
        i ∈ emb.embed ? delay_embed(y, emb.d, emb.τ) :
        y[end-(N-1):end]'
    for (i, y) ∈ enumerate(eachrow(Ỹ))]    # vector of matrices
    Ỹ = Ỹ[:, end-(N-1):end]

    # (3) Dimensionality reduction I: Apply to EACH var in `embed`
    if !isnothing(emb.red_vars)
        for (n, i) ∈ enumerate(emb.embed)    # only var i ∈ embed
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

    return vcat(Ỹ, X)
end
encode(emb::Embedding, y::AbstractVector{<:Real}) = encode(emb, y')
