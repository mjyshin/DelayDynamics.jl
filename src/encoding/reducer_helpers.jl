#====================================#
#= Encoder helpers (ConsensusUMAP)  =#
#====================================#
#
# `encoder.jl` defines `_reducer_outdim` and `_stage_uses_umap` for `PCA`,
# `DiffusionMap`, and `UMAP.UMAPResult`. This file extends them for the
# `ConsensusUMAP` reducer type, which lives in its own submodule and isn't
# visible to `encoder.jl` at the point where it's defined.

_reducer_outdim(c::ConsensusUMAP) = outdim(c)
_stage_uses_umap(::VarReducer{T, <:ConsensusUMAP}) where {T} = true
_stage_uses_umap(::PhaseReducer{T, <:ConsensusUMAP}) where {T} = true


#==========================================#
#= Backward-compat: predict on raw UMAP   =#
#==========================================#
#
# Lives at the package level (extending `MultivariateStats.predict` on
# `UMAP.UMAPResult`) — keeps the encoder helpers and direct users of
# `UMAP.fit` working without going through `ConsensusUMAP`.

_match_umap_dtype_pkg(u::UMAP.UMAPResult, X::AbstractMatrix) =
    X isa typeof(u.data) ? X : convert(typeof(u.data), X)

function MultivariateStats.predict(umap::UMAP.UMAPResult, X::AbstractMatrix{<:Real})
    Xq = _match_umap_dtype_pkg(umap, X)
    return reduce(hcat, UMAP.transform(umap, Xq).embedding)
end
function MultivariateStats.predict(umap::UMAP.UMAPResult, x::AbstractVector{<:Real})
    Xq = _match_umap_dtype_pkg(umap, reshape(x, :, 1))
    return UMAP.transform(umap, Xq).embedding[1]
end
