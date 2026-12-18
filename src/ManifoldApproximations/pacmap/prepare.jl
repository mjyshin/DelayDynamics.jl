## prepare: the deterministic stages ##

"""
    prepare(m::AbstractPaCMAP, X; pairs=nothing) -> PaCMAPGraph

Preprocess `X` (`D × n`), build the k-NN tree, compute σ and select the neighbor pairs, as
the reference does before it samples. With `pairs`, skip the pair selection: compute only σ
and the tree (for `predict`), and read the pair counts from `pairs`.
"""
function prepare(m::AbstractPaCMAP, X::AbstractMatrix{<:Real};
        pairs::Union{Nothing, PaCMAPPairs} = nothing)
    Xm = _as_float_matrix(X)
    isnothing(pairs) || return _prepare_given_pairs(m, Xm, pairs)
    D, n = size(Xm)

    # The reference silently truncates n_components > 100 on the D>100 branch.
    m.n_components ≤ min(100, D, n) || throw(ArgumentError(
        "n_components ($(m.n_components)) must be ≤ min(100, D, n) = $(min(100, D, n))"
    ))

    n_neighbors_r = if isnothing(m.n_neighbors)
        n ≤ 10_000 ? 10 : round(Int, 10 + 15 * (log10(n) - 4))
    else
        m.n_neighbors
    end
    n_neighbors_r < n ||
        throw(ArgumentError("n_neighbors ($n_neighbors_r) must be < n = $n"))
    n_MN = round(Int, n_neighbors_r * m.MN_ratio)
    n_FP = round(Int, n_neighbors_r * m.FP_ratio)
    # decide_num_pairs's clamp; it makes the FP rejection sampler terminate.
    n_FP = min(n_FP, n - 1 - n_neighbors_r)
    # Reference `decide_num_pairs`: Python `int()` truncation, same association order.
    if n_neighbors_r + n_MN + n_FP ≥ n
        @warn "n=$n is smaller than the total pair count " *
              "($n_neighbors_r + $n_MN + $n_FP); reducing all three pair counts as the " *
              "reference does."
        q = n / (1 + m.MN_ratio + m.FP_ratio)
        n_neighbors_r = floor(Int, q)
        n_MN = floor(Int, q * m.MN_ratio)
        n_FP = floor(Int, q * m.FP_ratio)
    end
    n_MN == 0 &&
        @warn "n_MN=0 (n_neighbors=$n_neighbors_r, MN_ratio=$(m.MN_ratio) rounds to " *
              "zero mid-near pairs) — the paper identifies this as PaCMAP's one " *
              "sharp failure mode: without mid-near pairs, global structure is " *
              "not preserved (Wang et al. 2021, §8.3, Fig. 14). Raise n_neighbors " *
              "or MN_ratio unless this is deliberate."
    n_FP ≥ 1 || throw(ArgumentError(
        "n=$n, n_neighbors=$n_neighbors_r leave no room for further pairs (n_FP would be " *
        "$n_FP) — without further pairs there is no repulsive force and the embedding " *
        "collapses; use fewer neighbors or more data"
    ))
    n ≥ n_MN + 6 || throw(ArgumentError(
        "n=$n is too small for n_MN=$n_MN (need n ≥ n_MN + 6 for the mid-near sampler)"
    ))
    # σ needs 6 other points; the n_MN + 6 check misses this when n_MN = 0.
    n ≥ 7 ||
        throw(ArgumentError("n=$n is too small: σ needs at least 6 other points (n ≥ 7)"))

    Xp, center, xmin, xmax, basis, proj = _preprocess(Xm, m.apply_pca, m.n_components)

    idx, dist, tree = _knn_extra(Xp, n_neighbors_r)
    σ = _sigma(dist)
    neighbors = _sample_neighbor_pairs(idx, dist, σ, n_neighbors_r)

    T = eltype(Xm)
    return PaCMAPGraph(
        D, n, n_neighbors_r, n_MN, n_FP, Xp, center, T(xmin), T(xmax), basis, proj, tree, σ,
        neighbors, nothing
    )
end

# The `pairs=` path: σ and the tree (for `predict`) only; no pair selection.
function _prepare_given_pairs(m::AbstractPaCMAP, Xm::Matrix{T}, pairs::PaCMAPPairs) where {T}
    D, n = size(Xm)
    m.n_components ≤ min(100, D, n) || throw(ArgumentError(
        "n_components ($(m.n_components)) must be ≤ min(100, D, n) = $(min(100, D, n))"
    ))
    n ≥ 7 ||
        throw(ArgumentError("n=$n is too small: σ needs at least 6 other points (n ≥ 7)"))
    pairs.n == n || throw(DimensionMismatch("pairs.n=$(pairs.n) but X has n=$n points"))

    Xp, center, xmin, xmax, basis, proj = _preprocess(Xm, m.apply_pca, m.n_components)
    dist, tree = _knn_for_sigma(Xp)
    σ = _sigma(dist)

    # Counts come from `pairs`, so the model matches what was optimized.
    return PaCMAPGraph(
        D, n, size(pairs.neighbors, 1), size(pairs.mn, 1), size(pairs.fp, 1), Xp, center,
        T(xmin), T(xmax), basis, proj, tree, σ, pairs.neighbors, pairs
    )
end
