#==================#
#= Consensus UMAP =#
#==================#

"""
    align(X_src, X_tgt)

Align source points `X_src` to target points `X_tgt`.
"""
function align(X_src::Matrix{<:Real}, X_tgt::Matrix{<:Real})
    # Align source -> target via optimal rotation (no reflection)
    F = svd(X_tgt * X_src')
    R = F.V * F.U'
    if det(R) < 0
        V = copy(F.V)
        V[:, end] *= -1
        R = V * F.U'
    end
    return R * X_src
end

"""
    procrustes(X; iterations=1_000, tol=1e-9)

Generalized Procrustes analysis.
"""
function procrustes(X::AbstractVector{<:Matrix{<:Real}}; iterations::Int=1_000, tol::Real=1e-9)
    @assert all(size.(X) .== Ref(size(X[1])))

    # Center all embeddings (remove translation and scale)
    μ = mean.(X, dims=2)
    X = [x .- m for (x, m) ∈ zip(X, μ)]
    σ = norm.(X)
    X = [x / s for (x, s) ∈ zip(X, σ)]

    # Initialize the mean as the first embedding (arbitrary, but GPA will
    # iterate away from this — the fixed point is unique up to global rotation)
    X_ref = copy(X[1])

    for _ ∈ 1:iterations
        # Align every embedding to the current reference
        X_aln = align.(X, Ref(X_ref))

        # New reference is the mean of all aligned embeddings
        X_ref′ = mean(X_aln)

        # Normalize scale of the reference (prevents drift)
        X_ref′ ./= norm(X_ref′)

        ΔX = norm(X_ref′ - X_ref)
        X_ref = X_ref′

        ΔX < tol && break
    end

    # Final pass: align all to the converged reference and average
    X_aln = align.(X, Ref(X_ref))
    X_cons = mean(σ) * mean(X_aln) .+ mean(μ)

    return X_cons
end

"""
    fit_consensus_umap(X, n_components=2; n_consensus=1, n_median=1, kwargs...)

Fit consensus UMAP by 
"""
function fit_consensus_umap(X::AbstractMatrix{<:Real}, n_components::Int=2; n_consensus::Int=1, n_median::Int=1, kwargs...)
    umap = UMAP.fit(X, n_components; kwargs...)
    if n_consensus ≤ 1 && n_median ≤ 1 return umap end

    embedding = n_median > 1 ?
        median(cat([predict(umap, X) for _ ∈ 1:n_median]..., dims=3), dims=3)[:, :, 1] :
    hcat(umap.embedding...)
    if n_consensus > 1
        embeddings = n_median > 1 ? [[embedding]; [begin
            u = UMAP.fit(X, n_components; kwargs...)
            median(cat([predict(u, X) for _ ∈ 1:n_median]..., dims=3), dims=3)[:, :, 1]
        end for _ ∈ 1:n_consensus-1]] : 
        [[embedding]; [
            hcat(UMAP.fit(X, n_components; kwargs...).embedding...)
        for _ ∈ 1:n_consensus-1]]

        # Align embeddings with Procrustes analysis
        embedding = procrustes(embeddings)
    end

    # Reformat embedding for UMAP input
    embedding = [emb[:] for emb ∈ eachcol(embedding)]

    return UMAP.UMAPResult(X, embedding, umap.config, umap.knns_dists, umap.fs_sets, umap.graph)
end


#======================#
#= Transform new data =#
#======================#

"""
    predict(umap::UMAP.UMAPResult, X::AbstractVecOrMat{<:Real})

Similar `predict` API to that of PCA.

`UMAP.transform` dispatches on the *exact* concrete type of its training matrix
(`UMAPResult{DS}` where `DS = typeof(umap.data)`), so we materialize the query into
a fresh `DS`-typed matrix. This handles `SubArray` views (which broke dispatch under
the new in-place encoder pipeline) and also catches the Float32→Float64 promotion
that UMAP forces internally.
"""
function MultivariateStats.predict(umap::UMAP.UMAPResult, X::AbstractMatrix{<:Real})
    Xq = X isa typeof(umap.data) ? X : convert(typeof(umap.data), X)
    return hcat(UMAP.transform(umap, Xq).embedding...)
end
function MultivariateStats.predict(umap::UMAP.UMAPResult, x::AbstractVector{<:Real})
    Xq = convert(typeof(umap.data), reshape(x, :, 1))
    return UMAP.transform(umap, Xq).embedding[1]
end
