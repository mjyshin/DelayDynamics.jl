#==================#
#= UMAP embedding =#
#==================#

MultivariateStats.predict(umap::UMAP.UMAPResult, x::AbstractVector{<:Real}) = UMAP.transform(umap, x[:, 1:1]).embedding[1]
MultivariateStats.predict(umap::UMAP.UMAPResult, X::AbstractMatrix{<:Real}) = hcat(predict.(Ref(umap), eachcol(X))...)
