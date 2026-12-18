# Embedding quality statistics for the full-fit tests (UMAP, LocalMAP). Points are columns.
# Included by several test files in one scope; the guard makes a second `include` a no-op.

if !isdefined(@__MODULE__, :_trustworthiness)
    using LinearAlgebra: diag

    # Squared-distance matrix of the columns of `X`.
    function _sqdists(X::AbstractMatrix)
        G = X' * X
        s = diag(G)
        return max.(s .+ s' .- 2 .* G, 0)
    end

    # The `k` nearest other points of each point (columns), from a distance matrix.
    _knn_sets(Dm, k) = [Set(sortperm(view(Dm, :, i))[2:(k + 1)]) for i in axes(Dm, 2)]

    # Fraction of each point's `k` input-space neighbors that are also its embedding neighbors.
    function _knn_recall(X, Y, k)
        NX, NY = _knn_sets(_sqdists(X), k), _knn_sets(_sqdists(Y), k)
        return sum(length(intersect(a, b)) for (a, b) in zip(NX, NY)) / (k * size(X, 2))
    end

    # Trustworthiness (Venna and Kaski): penalises embedding neighbors that are far in input
    # space by their input-space rank.
    function _trustworthiness(X, Y, k)
        n = size(X, 2)
        DX, NY = _sqdists(X), _knn_sets(_sqdists(Y), k)
        penalty = 0
        for i in 1:n
            rank = invperm(sortperm(view(DX, :, i))) .- 1    # self has rank 0
            for j in NY[i]
                rank[j] > k && (penalty += rank[j] - k)
            end
        end
        return 1 - 2 * penalty / (n * k * (2n - 3k - 1))
    end
end
