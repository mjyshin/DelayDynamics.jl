## prepare: the deterministic stages ##

"""
    prepare(m::UMAP, X) -> UMAPGraph

Build the exact k-NN graph (self included), the smooth k-NN `σ` and `ρ`, the fuzzy union
graph, `a` and `b`, the pruned edges with their epochs-per-sample schedule, and (for
[`SpectralInit`](@ref) or [`PCAInit`](@ref)) the start layout, as the reference does before
it reads random numbers.

A graph with more than one connected component gives a warning, and a
[`SpectralInit`](@ref) fit then starts from a random layout. (The reference instead lays out
the components separately.)
"""
function prepare(m::UMAP, X::AbstractMatrix{<:Real})
    Xm = _as_float_matrix(X)
    T = eltype(Xm)
    D, n = size(Xm)
    k = m.n_neighbors
    k < n || throw(ArgumentError("n_neighbors ($k) must be < n = $n"))
    m.n_components < n - 1 || throw(ArgumentError(
        "n_components ($(m.n_components)) must be < n - 1 = $(n - 1)"))

    idx, dist, tree = _knn_with_self(Xm, k)
    σ, ρ = _smooth_knn_dist(dist, k, m.local_connectivity)
    W = _membership(idx, dist, σ, ρ)
    G = _fuzzy_union(idx, W, n, m.set_op_mix_ratio)
    a, b = isnothing(m.a) ? _find_ab(m.spread, m.min_dist) : (m.a, m.b)

    default_epochs = n ≤ 10_000 ? 500 : 200
    n_epochs = something(m.n_epochs, default_epochs)
    Gp = copy(G)
    vals = nonzeros(Gp)
    threshold = Float64(maximum(vals)) / (n_epochs > 10 ? n_epochs : default_epochs)
    vals[vals .< threshold] .= zero(T)
    dropzeros!(Gp)

    # CSC column c holds the edges with head c; rows are sorted. The graph is symmetric, so
    # this is the reference's (row, col) order.
    head = Vector{Int32}(undef, nnz(Gp))
    tail = Vector{Int32}(undef, nnz(Gp))
    rv = rowvals(Gp)
    for c in 1:n, p in nzrange(Gp, c)

        head[p] = c
        tail[p] = rv[p]
    end
    weight = copy(nonzeros(Gp))
    eps = _epochs_per_sample(weight, n_epochs)

    layout = if m.init isa SpectralInit
        if _connected_components(Gp) > 1
            @warn "The UMAP graph is disconnected; starting from a random layout instead " *
                  "of the spectral one. Consider a larger n_neighbors."
            nothing
        else
            _spectral_layout(Gp, m.n_components)
        end
    elseif m.init isa PCAInit
        _pca_layout(Xm, m.n_components)
    else
        nothing
    end

    return UMAPGraph(Xm, tree, k, idx, dist, σ, ρ, G, a, b, n_epochs, head, tail, weight,
        eps, layout)
end
