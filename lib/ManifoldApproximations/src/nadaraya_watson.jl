## Nadaraya–Watson kernel regression: an out-of-sample map for any embedding ##

"""
    NadarayaWatson(; n_neighbors=15, bandwidth=nothing)

Gaussian-kernel regression on the `n_neighbors` nearest training inputs. Fit it with
`nw = fit(NadarayaWatson(; …), X, Y)` to inputs `X` (`D × n`) and outputs `Y` (`d × n`), for
example a training set and its embedding `predict(model)`; then `predict(nw, X_new)` maps new
points. Each output is a convex combination of the columns of `Y`, so it never extrapolates
beyond them. It is fast and deterministic, and it works for any embedding, from this package
or another; the method's own `predict` is the reference algorithm.

`bandwidth` is the kernel width in the input space; `nothing` uses the median distance from a
training input to its `n_neighbors` nearest others, computed once by `fit`.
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
    NadarayaWatsonModel{T, K}

A fitted [`NadarayaWatson`](@ref), returned by `fit(NadarayaWatson(; …), X, Y)`.

# Fields
- `tree::K`: the k-NN tree over the training inputs.
- `Y::Matrix{T}`: the training outputs, one column per training input.
- `n_neighbors::Int`: the neighbors per query, at most the number of training points − 1.
- `bandwidth::Float64`: the kernel width.
"""
struct NadarayaWatsonModel{T <: AbstractFloat, K}
    tree::K
    Y::Matrix{T}
    n_neighbors::Int
    bandwidth::Float64
end

function fit(alg::NadarayaWatson, X::AbstractMatrix{<:Real}, Y::AbstractMatrix{<:Real})
    size(X, 2) == size(Y, 2) || throw(DimensionMismatch(
        "X has $(size(X, 2)) columns but Y has $(size(Y, 2)); give one output per input"))
    tree = _build_tree(_as_float_matrix(X))
    k = _clamp_neighbors(alg.n_neighbors, size(Y, 2))
    h = something(alg.bandwidth, _median_knn_distance(tree, k))
    Ym = _as_float_matrix(Y)
    return NadarayaWatsonModel(tree, Ym === Y ? copy(Ym) : Ym, k, h)
end

Base.size(nw::NadarayaWatsonModel) = (length(first(nw.tree.data)), size(nw.Y, 1))
Base.size(nw::NadarayaWatsonModel, i::Int) = size(nw)[i]

function Base.show(io::IO, nw::NadarayaWatsonModel{T}) where {T}
    D, d = size(nw)
    print(io, "NadarayaWatsonModel{$T} $D → $d (n=$(size(nw.Y, 2)), ",
        "n_neighbors=$(nw.n_neighbors), bandwidth=$(nw.bandwidth))")
end

"""
    predict(nw::NadarayaWatsonModel, X_new::AbstractMatrix) -> Matrix{T}
    predict(nw::NadarayaWatsonModel, x::AbstractVector) -> Vector{T}

The kernel mean of the training outputs at each column of `X_new` (`D × m`), or at `x`.
"""
function predict(nw::NadarayaWatsonModel{T}, X_new::AbstractMatrix{<:Real}) where {T}
    D = size(nw, 1)
    size(X_new, 1) == D || throw(DimensionMismatch(
        "X_new has $(size(X_new, 1)) rows, expected size(nw, 1) = $D"))
    all(isfinite, X_new) || throw(ArgumentError("X_new has non-finite entries"))
    S = eltype(eltype(nw.tree.data))
    idxs, dists = knn(nw.tree, X_new isa Matrix{S} ? X_new : Matrix{S}(X_new), nw.n_neighbors)
    k, h, Y = nw.n_neighbors, nw.bandwidth, nw.Y
    Y_new = Matrix{T}(undef, size(Y, 1), size(X_new, 2))
    w = Vector{Float64}(undef, k)
    @inbounds for j in axes(X_new, 2)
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

function predict(nw::NadarayaWatsonModel, x::AbstractVector{<:Real})
    return vec(predict(nw, reshape(x, :, 1)))
end

function _clamp_neighbors(n_neighbors::Integer, n::Int)
    k = min(n_neighbors, n - 1)
    k < n_neighbors &&
        @warn "NadarayaWatson: n_neighbors=$n_neighbors ≥ n = $n training points; using $k" maxlog=1
    return k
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
