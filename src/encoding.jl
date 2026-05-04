#=============================#
#= Embed data to phase space =#
#=============================#

function embed(
    Y::AbstractMatrix{<:Real},
    d::Int,
    τ::Int=1;
    n_median::Int=1,
    n_consensus::Int=1,
    vars::Union{Nothing, Int, AbstractVector{Int}}=1:size(Y, 1),
    std_data::Bool=true,
    reduce_vars::Symbol=:none,
    std_vars::Bool=true,
    reduce_phase::Symbol=:none,
    std_phase::Bool=true,
    pratio::Real=0.96,
    n_neighbors::Int=64,
    kwargs_pca::NamedTuple=NamedTuple(),
    kwargs_umap::NamedTuple=NamedTuple(),
    kwargs_dmap::NamedTuple=NamedTuple()
)
    @assert n_median > 0
    @assert n_consensus > 0
    @assert reduce_vars ∈ [:none, :pca, :umap, :dmap] "Keyword `reduce_vars` must be :none, :pca, :umap or :dmap."
    @assert reduce_phase ∈ [:none, :pca, :umap, :dmap] "Keyword `reduce_phase` must be :none, :pca, :umap or :dmap."

    vars = isnothing(vars) ? [] : length(vars) == 1 ? (vars[1]:vars[1]) : sort(unique(vars))
    dims_data = size(Y, 1)
    pratio = :pratio ∈ keys(kwargs_pca) ? kwargs_pca.pratio : pratio
    kwargs_pca = (kwargs_pca..., pratio=pratio)
    n_neighbors = :n_neighbors ∈ keys(kwargs_umap) ? kwargs_umap.n_neighbors : n_neighbors
    kwargs_umap = (kwargs_umap..., n_neighbors=n_neighbors)
    n_neighbors = :n_neighbors ∈ keys(kwargs_dmap) ? kwargs_dmap.n_neighbors : n_neighbors
    kwargs_dmap = (kwargs_dmap..., n_neighbors=n_neighbors)
    emb = NamedTuple()

    # (1) Standardization I
    if std_data
        std = dims_data == 1 ? fit(ZScoreTransform, Y[:]) : fit(ZScoreTransform, Y)
        Y = dims_data == 1 ? StatsBase.transform(std, Y[:])' : StatsBase.transform(std, Y)
        emb = (emb..., std_data=std)
    else
        emb = (emb..., std_data=nothing)
    end

    # (2) Delay embedding: Apply to EACH var in `vars`
    n = size(Y, 2) - (d - 1)*τ
    vars = isnothing(vars) ? [] : vars
    Z = [i ∈ vars ?
        delay(y, d, τ) :
    y[end-(n-1):end]' for (i, y) ∈ enumerate(eachrow(Y))]    # vector of matrices
    Y = Y[:, end-(n-1):end]
    vars = length(vars) == 0 ? nothing : vars

    # (3) Dimensionality reduction I: Apply to EACH var in `vars`
    if !(isnothing(vars) || reduce_vars == :none)
        if reduce_vars == :pca
            pca = fit.(PCA, Z[vars]; kwargs_pca...)
            for (n, i) ∈ enumerate(vars)    # only var i ∈ vars
                Z[i] = predict(pca[n], Z[i])
            end
            emb = (emb..., reduce_vars=pca)
        elseif reduce_vars == :umap
            n_components = size.(fit.(PCA, Z[vars]; kwargs_pca...), 2)
            umap = fit_consensus_umap.(Z[vars], n_components, n_consensus=n_consensus, n_median=n_median; kwargs_umap...)
            for (n, i) ∈ enumerate(vars)
                Z[i] = median(cat([predict(umap[n], Z[i]) for _ ∈ 1:n_median]..., dims=3), dims=3)[:, :, 1]
            end
            emb = (emb..., reduce_vars=umap)
        else
            n_components = size.(fit.(PCA, Z[vars]; kwargs_pca...), 2)
            dmap = fit_diffusion_map.(Z[vars], n_components; kwargs_dmap...)
            for (n, i) ∈ enumerate(vars)
                Z[i] = predict(dmap[n], Z[i])
            end
            emb = (emb..., reduce_vars=dmap)
        end
    else
        emb = (emb..., reduce_vars=nothing)
    end
    Z = vcat(Z...)

    # (4) Standardization II: Apply to ALL vars
    if std_vars
        std = fit(ZScoreTransform, Z)
        Z = StatsBase.transform(std, Z)
        emb = (emb..., std_vars=std)
    else
        emb = (emb..., std_vars=nothing)
    end

    # (5) Dimensionality reduction II
    if reduce_phase == :pca
        pca = fit(PCA, Z; kwargs_pca...)
        Z = predict(pca, Z)
        emb = (emb..., reduce_phase=pca)
    elseif reduce_phase == :umap
        n_components = size(fit(PCA, Z; kwargs_pca...), 2)
        umap = fit_consensus_umap(Z, n_components, n_consensus=n_consensus, n_median=n_median; kwargs_umap...)
        Z = median(cat([predict(umap, Z) for _ ∈ 1:n_median]..., dims=3), dims=3)[:, :, 1]
        emb = (emb..., reduce_phase=umap)
    elseif reduce_phase == :dmap
        n_components = size(fit(PCA, Z; kwargs_pca...), 2)
        dmap = fit_diffusion_map(Z, n_components; kwargs_dmap...)
        Z = predict(dmap, Z)
        emb = (emb..., reduce_phase=dmap)
    else
        emb = (emb..., reduce_phase=nothing)
    end

    # (6) Standardization III
    if std_phase
        std = fit(ZScoreTransform, Z)
        Z = StatsBase.transform(std, Z)
        emb = (emb..., std_phase=std)
    else
        emb = (emb..., std_phase=nothing)
    end
    dims_phase = size(Z, 1)

    enc = Encoder(
        d,
        τ,
        vars,
        emb.std_data,
        emb.reduce_vars,
        emb.std_vars,
        emb.reduce_phase,
        emb.std_phase,
        kwargs_pca,
        kwargs_umap,
        kwargs_dmap,
        dims_data,
        dims_phase
    )

    return Embedding(enc, Y, Z)
end
embed(
    y::AbstractVector{<:Real},
    d::Int,
    τ::Int=1;
    n_median::Int=1,
    n_consensus::Int=1,
    std_data::Bool=true,
    reduce_phase::Symbol=:none,
    std_phase::Bool=true,
    pratio::Real=0.95,
    n_neighbors::Int=50,
    kwargs_pca::NamedTuple=NamedTuple(),
    kwargs_umap::NamedTuple=NamedTuple(),
    kwargs_dmap::NamedTuple=NamedTuple()
) = embed(
    y',
    d,
    τ,
    n_median=n_median,
    n_consensus=n_consensus,
    std_data=std_data,
    reduce_phase=reduce_phase,
    std_phase=std_phase,
    pratio=pratio,
    n_neighbors=n_neighbors,
    kwargs_pca=kwargs_pca,
    kwargs_umap=kwargs_umap,
    kwargs_dmap=kwargs_dmap
)


#==================================#
#= Encode new data to phase space =#
#==================================#

function encode(enc::Encoder, Y::AbstractMatrix{<:Real}; extend::Bool=false)
    # (1) Standardization I: apply to ALL vars
    Y = !isnothing(enc.std_data) ?
        enc.dims_data == 1 ?
            StatsBase.transform(enc.std_data, Y[:])' :
        StatsBase.transform(enc.std_data, Y) :
    Y

    # (2) Delay embedding: Apply to EACH var in `vars`
    n = size(Y, 2) - (enc.d - 1)*enc.τ
    Z = [i ∈ enc.vars ?
        delay(y, enc.d, enc.τ) :
    y[end-(n-1):end]' for (i, y) ∈ enumerate(eachrow(Y))]    # vector of matrices
    Y = Y[:, end-(n-1):end]

    # (3) Dimensionality reduction I: Apply to EACH var in `vars`
    if !isnothing(enc.reduce_vars)
        for (n, i) ∈ enumerate(enc.vars)    # only var i ∈ vars
            Z[i] = predict(enc.reduce_vars[n], Z[i])
        end
    end
    Z = vcat(Z...)

    # (4) Standardization II: Apply to ALL vars
    if !isnothing(enc.std_vars) Z = StatsBase.transform(enc.std_vars, Z) end

    # (5) Dimensionality reduction II
    if !isnothing(enc.reduce_phase) Z = predict(enc.reduce_phase, Z) end

    # (6) Standardization III
    if !isnothing(enc.std_phase) Z = StatsBase.transform(enc.std_phase, Z) end

    return extend ? vcat(Y, Z) : Z
end
encode(enc::Encoder, y::AbstractVector{<:Real}; extend::Bool=false) = encode(enc, y', extend=extend)
