## Nadaraya–Watson predict: any method ##

"""
    NadarayaWatson(; n_neighbors=15, bandwidth=nothing)

A `predict` algorithm for any fitted [`ManifoldApproximation`](@ref):
`predict(model, X_new, NadarayaWatson())`. Each new point maps to the Gaussian-weighted mean
of the training embedding at its `n_neighbors` nearest training points, so every output is a
convex combination of training outputs. It is fast and deterministic, and it never
extrapolates beyond the training embedding; the method's own `predict` (the default) is the
reference algorithm.

Neighbors are searched in the space where the method built its k-NN graph (for
[`PaCMAP`](@ref) and [`LocalMAP`](@ref), the scaled or PCA-reduced data), with the tree from
`fit`. `bandwidth` is the kernel width in that space; `nothing` uses the median distance from
a training point to its `n_neighbors` nearest others, computed on each call. When `predict`
is called often (for example in a loop), compute it once with
`NadarayaWatson(model; n_neighbors)` and reuse the result.
"""
struct NadarayaWatson
    n_neighbors::Int
    bandwidth::Union{Nothing, Float64}
end

function NadarayaWatson(; n_neighbors::Integer = 15, bandwidth::Union{Nothing, Real} = nothing)
    n_neighbors ≥ 1 || throw(ArgumentError("n_neighbors must be ≥ 1, got $n_neighbors"))
    isnothing(bandwidth) || bandwidth > 0 ||
        throw(ArgumentError("bandwidth must be positive, got $bandwidth"))
    return NadarayaWatson(Int(n_neighbors), isnothing(bandwidth) ? nothing :
                                            Float64(bandwidth))
end

"""
    NadarayaWatson(model::ManifoldApproximation; n_neighbors=15) -> NadarayaWatson

The algorithm with the default bandwidth of `model` computed once, and `n_neighbors` clamped
to the number of training points minus one.
"""
function NadarayaWatson(model::ManifoldApproximation; n_neighbors::Integer = 15)
    k = _clamp_neighbors(n_neighbors, size(model.Y, 2))
    tree = _neighbor_tree(model.method, model.prepared)
    return NadarayaWatson(; n_neighbors = k, bandwidth = _median_knn_distance(tree, k))
end

function _clamp_neighbors(n_neighbors::Integer, n::Int)
    k = min(n_neighbors, n - 1)
    k < n_neighbors &&
        @warn "NadarayaWatson: n_neighbors=$n_neighbors ≥ n = $n training points; using $k" maxlog=1
    return k
end

"""
    predict(model::ManifoldApproximation, X_new, alg::NadarayaWatson) -> Matrix{T}

The [`NadarayaWatson`](@ref) estimate at each column of `X_new` (a vector gives a vector).
"""
function predict(model::ManifoldApproximation, X_new::AbstractMatrix{<:Real},
        alg::NadarayaWatson)
    _check_new_points(model, X_new)
    tree = _neighbor_tree(model.method, model.prepared)
    Q = _neighbor_query(model.method, model.prepared, X_new)
    return _nadaraya_watson(tree, Q, model.Y, alg)
end

# The kernel mean of the columns of `Y` (one per training point of `tree`) at each column of
# `Q`, which is already in the space of `tree`. Also used by the main package for reducers
# that are not a `ManifoldApproximation`.
function _nadaraya_watson(tree, Q::AbstractMatrix, Y::AbstractMatrix{T},
        alg::NadarayaWatson) where {T}
    k = _clamp_neighbors(alg.n_neighbors, size(Y, 2))
    h = something(alg.bandwidth, _median_knn_distance(tree, k))
    idxs, dists = knn(tree, Q, k)
    Y_new = Matrix{T}(undef, size(Y, 1), size(Q, 2))
    w = Vector{Float64}(undef, k)
    @inbounds for j in axes(Q, 2)
        # Shifted by the nearest squared distance: the normalized weights are unchanged, and
        # a query far from every training point cannot underflow to 0/0.
        d²_min = Float64(minimum(dists[j]))^2
        for r in 1:k
            w[r] = exp(-(Float64(dists[j][r])^2 - d²_min) / (2 * h^2))
        end
        w ./= sum(w)
        for t in axes(Y_new, 1)
            s = 0.0
            for r in 1:k
                s += w[r] * Y[t, idxs[j][r]]
            end
            Y_new[t, j] = T(s)
        end
    end
    return Y_new
end

function predict(model::ManifoldApproximation, x::AbstractVector{<:Real}, alg::NadarayaWatson)
    return vec(predict(model, reshape(x, :, 1), alg))
end

# The median distance from a training point to its `k` nearest others; with many repeated
# points (a zero median), the median of the positive distances.
function _median_knn_distance(tree, k::Int)
    _, dists = allknn(tree, k)
    d = Float64.(reduce(vcat, dists))
    h = median(d)
    h > 0 && return h
    pos = filter(>(0), d)
    isempty(pos) && throw(ArgumentError(
        "NadarayaWatson: every training point has identical neighbors (zero distances)"))
    return median(pos)
end
