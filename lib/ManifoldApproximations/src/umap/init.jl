## Start layouts ##

"""
    _connected_components(G) -> Int

Number of connected components of the symmetric sparse graph `G`.
"""
function _connected_components(G::SparseMatrixCSC)
    n = size(G, 2)
    label = zeros(Int, n)
    rv = rowvals(G)
    count = 0
    stack = Int[]
    for s in 1:n
        label[s] == 0 || continue
        count += 1
        label[s] = count
        push!(stack, s)
        while !isempty(stack)
            v = pop!(stack)
            for p in nzrange(G, v)
                u = rv[p]
                label[u] == 0 && (label[u] = count; push!(stack, u))
            end
        end
    end
    return count
end

"""
    _spectral_layout(G, dim) -> Matrix{Float64}

The eigenvectors 2 to `dim + 1` (by smallest eigenvalue) of the normalised Laplacian
`I - D^(-1/2) G D^(-1/2)` of the connected symmetric graph `G`, as a `dim × n` matrix, as the
reference's `spectral_layout`. Each vector's sign makes its largest-magnitude entry positive,
so the layout is deterministic.
"""
function _spectral_layout(G::SparseMatrixCSC, dim::Int)
    n = size(G, 2)
    G64 = SparseMatrixCSC{Float64, Int}(G)
    s = 1 ./ sqrt.(vec(sum(G64; dims = 1)))
    N = Symmetric(Diagonal(s) * G64 * Diagonal(s))
    k = dim + 1
    k < n ||
        throw(ArgumentError("n = $n is too small for a $dim-dimensional spectral layout"))
    V = if n ≤ 1000
        F = eigen(Matrix(N))
        F.vectors[:, sortperm(F.values; rev = true)[1:k]]
    else
        λ, Φ = eigs(N; nev = k, which = :LR, v0 = ones(n), maxiter = 5n)
        Φ[:, sortperm(real.(λ); rev = true)]
    end
    L = permutedims(real.(V[:, 2:k]))
    for r in axes(L, 1)
        row = view(L, r, :)
        row[argmax(abs.(row))] < 0 && (row .*= -1)
    end
    return L
end

"""
    _pca_layout(X, dim) -> Matrix{Float64}

The first `dim` principal-component scores of `X` (`D × n`), as a `dim × n` matrix.
"""
function _pca_layout(X::Matrix, dim::Int)
    Xc = Float64.(X) .- mean(Float64.(X); dims = 2)
    F = svd(Xc)
    dim ≤ length(F.S) || throw(ArgumentError("PCAInit needs n_components ≤ min(D, n)"))
    return Diagonal(F.S[1:dim]) * F.Vt[1:dim, :]
end

# The random part of the start: noise on a deterministic layout, a given layout, or a random
# one; then each dimension is scaled to [0, 10], as the reference does for every start.
function _umap_start(m::UMAP, g::UMAPGraph{T}, rng::AbstractRNG) where {T}
    Y = _start_layout(m.init, g, m.n_components, rng)
    for r in axes(Y, 1)
        lo, hi = extrema(view(Y, r, :))
        hi > lo && (Y[r, :] .= T(10) .* (view(Y, r, :) .- lo) ./ (hi - lo))
    end
    return Y
end

function _start_layout(init::GivenInit, g::UMAPGraph{T}, d::Int, ::AbstractRNG) where {T}
    n = size(g.X, 2)
    size(init.Y0) == (d, n) || throw(DimensionMismatch(
        "GivenInit's Y0 has size $(size(init.Y0)), expected $((d, n))"))
    return T.(init.Y0)
end
# Spectral or PCA: noise on the layout of `prepare`. Random, or a disconnected graph's
# fallback (no layout): uniform in [-10, 10].
function _start_layout(::AbstractInit, g::UMAPGraph{T}, d::Int, rng::AbstractRNG) where {T}
    n = size(g.X, 2)
    isnothing(g.layout) && return T.(20 .* rand(rng, d, n) .- 10)
    expansion = 10 / maximum(abs, g.layout)
    return T.(g.layout .* expansion) .+ T.(1.0e-4 .* randn(rng, d, n))
end
