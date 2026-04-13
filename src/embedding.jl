#=========================#
#= Phase space embedding =#
#=========================#

function embed(
    Y::AbstractMatrix{<:Real},
    d::Int,
    τ::Int=1;
    n_ensemble::Int=1,
    vars::Union{Int, AbstractVector{Int}}=1:size(Y, 1),
    std_data::Bool=true,
    reduce_vars::Symbol=:none,
    std_vars::Bool=reduce_vars == :none ? false : true,
    reduce_phase::Symbol=:none,
    std_phase::Bool=reduce_phase == :none ? false : true,
    pratio::Real=0.95,
    min_dist::Real=0.5,
    kwargs_pca::NamedTuple=NamedTuple(),
    kwargs_umap::NamedTuple=NamedTuple()
)
    @assert n_ensemble > 0
    @assert reduce_vars ∈ [:none, :pca, :umap] "Keyword `reduce_vars` must be :none, :pca or :umap."
    @assert reduce_phase ∈ [:none, :pca, :umap] "Keyword `reduce_phase` must be :none, :pca or :umap."

    n_ensemble = reduce_vars == :umap || reduce_phase == :umap ? n_ensemble : 1
    vars = length(vars) == 1 ? (vars[1]:vars[1]) : sort(vars)
    dims_data = size(Y, 1)
    pratio = :pratio ∈ keys(kwargs_pca) ? kwargs_pca.pratio : pratio
    kwargs_pca = (kwargs_pca..., pratio=pratio)
    min_dist = :min_dist ∈ keys(kwargs_umap) ? kwargs_umap.min_dist : min_dist
    kwargs_umap = (kwargs_umap..., min_dist=min_dist)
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
    X = [i ∈ vars ?
        delay(y, d, τ) :
    y[end-(n-1):end]' for (i, y) ∈ enumerate(eachrow(Y))]    # vector of matrices
    Y = Y[:, end-(n-1):end]

    # (3) Dimensionality reduction I: Apply to EACH var in `vars`
    if reduce_vars == :pca
        pca = fit.(PCA, X[vars]; kwargs_pca...)
        for (n, i) ∈ enumerate(vars)    # only var i ∈ vars
            X[i] = predict(pca[n], X[i])
        end
        emb = (emb..., reduce_vars=pca)
    elseif reduce_vars == :umap
        simple = n_ensemble == 1    # only 1 umap -> no ensemble
        n_components = size.(fit.(PCA, X[vars]; kwargs_pca...), 2)
        umap = simple ?
            UMAP.fit.(X[vars], n_components; kwargs_umap...) :
        [UMAP.fit.(X[vars], n_components; kwargs_umap...) for _ ∈ 1:n_ensemble]
        X_umap = [i ∈ vars ?
            begin
                n = findfirst(vars .== i)
                simple ? predict(umap[n], X[i]) : [predict(umap[j][n], X[i]) for j ∈ 1:n_ensemble]
            end :
        simple ? X[i] : [X[i] for _ ∈ 1:n_ensemble] for i ∈ 1:dims_data]
        X = simple ? X_umap : [[X_umap[i][j] for i ∈ 1:dims_data] for j ∈ 1:n_ensemble]
        emb = (emb..., reduce_vars=umap)
    else
        emb = (emb..., reduce_vars=nothing)
    end
    simple = reduce_vars ≠ :umap || n_ensemble == 1
    X = simple ? vcat(X...) : [vcat(x...) for x ∈ X]

    # (4) Standardization II: Apply to ALL vars
    if std_vars
        std = simple ? fit(ZScoreTransform, X) : fit.(ZScoreTransform, X)
        X = simple ? StatsBase.transform(std, X) : StatsBase.transform.(std, X)
        emb = (emb..., std_vars=std)
    else
        emb = (emb..., std_vars=nothing)
    end

    # (5) Dimensionality reduction II
    if reduce_phase == :pca
        # simple = reduce_vars ≠ :umap && n_ensemble == 1
        pca = simple ? fit(PCA, X; kwargs_pca...) : fit.(PCA, X; kwargs_pca...)
        X = simple ? predict(pca, X) : predict.(pca, X)
        emb = (emb..., reduce_phase=pca)
    elseif reduce_phase == :umap
        simple = n_ensemble == 1
        X = simple ? X : reduce_vars == :umap ? [x for x ∈ X] : [X for _ ∈ 1:n_ensemble]
        n_components = simple ? size(fit(PCA, X; kwargs_pca...), 2) : size.(fit.(PCA, X; kwargs_pca...), 2)
        umap = simple ? UMAP.fit(X, n_components; kwargs_umap...) : UMAP.fit.(X, n_components; kwargs_umap...)
        X = simple ? predict(umap, X) : predict.(umap, X)
        emb = (emb..., reduce_phase=umap)
    else
        emb = (emb..., reduce_phase=nothing)
    end

    # (6) Standardization III
    simple = (reduce_vars ≠ :umap && reduce_phase ≠ :umap) || n_ensemble == 1
    if std_phase
        std = simple ? fit(ZScoreTransform, X) : fit.(ZScoreTransform, X)
        X = simple ? StatsBase.transform(std, X) : StatsBase.transform.(std, X)
        emb = (emb..., std_phase=std)
    else
        emb = (emb..., std_phase=nothing)
    end

    Z = simple ? vcat(Y, X) : vcat.(Ref(Y), X)
    dims_phase = simple ? size(Z, 1) : size.(Z, 1)

    Embedding = simple ? PhaseEmbedding : EnsembleEmbedding
    emb = Embedding(
        d,
        τ,
        vars,
        emb.std_data,
        emb.reduce_vars,
        emb.std_vars,
        emb.reduce_phase,
        emb.std_phase,
        dims_data,
        dims_phase,
        reduce_vars,
        reduce_phase,
        kwargs_pca,
        kwargs_umap
    )

    Space = simple ? PhaseSpace : EnsembleSpace
    return Space(emb, Z)
end
embed(
    y::AbstractVector{<:Real},
    d::Int,
    τ::Int=1;
    n_ensemble::Int=1,
    std_data::Bool=true,
    reduce_phase::Symbol=:none,
    std_phase::Bool=reduce_phase == :none ? false : true,
    pratio::Real=0.95,
    min_dist::Real=0.5,
    kwargs_pca::NamedTuple=NamedTuple(),
    kwargs_umap::NamedTuple=NamedTuple()
) = embed(
    y',
    d,
    τ,
    n_ensemble=n_ensemble,
    std_data=std_data,
    reduce_phase=reduce_phase,
    std_phase=std_phase,
    pratio=pratio,
    min_dist=min_dist,
    kwargs_pca=kwargs_pca,
    kwargs_umap=kwargs_umap
)
