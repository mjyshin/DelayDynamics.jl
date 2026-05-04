#=======================#
#= Train diffusion map =#
#=======================#

"""
    select_bandwidth(X, k)

Heuristic with `ϵ²` as local spread (analogous to variance) of the data `X` (`d × n`) using `k` nearest neighbors.
`k` defaults to `log(n)` where `n` is the sample size.
"""
function select_bandwidth(X::AbstractMatrix{<:Real}, k::Int=round(Int, log(size(X, 2))))
    # k-NN squared distances for every point (exclude self, so query k+1)
    tree = KDTree(X)
    _, dist = knn(tree, X, k+1, true)

    # ρᵢ = squared distance to k-th neighbor (last entry after excluding self)
    ρ = last.(dist) .^ 2

    return 2median(ρ)
end

"""
    sparse_kernel(X, k, ϵ)

Build a symmetric sparse kernel matrix using only the `k` nearest neighbors.
This requires O(`nk`) storage instead of O(`n²`) for the dense kernel.
"""
function sparse_kernel(X::AbstractMatrix{<:Real}, k::Int, ϵ::Real)
    n = size(X, 2)
    tree = KDTree(X)
    idx, dist = knn(tree, X, k+1, true)  # +1 includes self

    I = Int[]
    J = Int[]
    K = eltype(dist[1])[]

    # k(x, y) = exp(-‖x - y‖² / ϵ)
    for i ∈ 1:n
        for (j, d) ∈ zip(idx[i][2:end], dist[i][2:end])
            push!(I, i)
            push!(J, j)
            push!(K, exp(-d^2 / ϵ))    # Gaussian kernel
        end
    end
    K = sparse(I, J, K, n, n)

    # Symmetrize: take max to ensure no asymmetry from k-NN truncation
    K = max.(K, K')

    return K
end

"""
    normalize_kernel(K, α)

`α`-normalize the diffusion kernel `K`.

- `α = 0`: standard graph Laplacian (density-biased)
- `α = 0.5`: Fokker-Planck operator
- `α = 1`: Laplace-Beltrami operator (geometry only, fully density-blind)

For dynamical systems: `α = 0.5` recovers the generator of the dynamics.
`α = 1` is purely geometric, ignoring where the trajectory spends time.
"""
function normalize_kernel(K::SparseMatrixCSC{<:Real}, α::Real)
    @assert 0 ≤ α ≤ 1

    # α-normalize K ↦ K̃ = Q^-α K Q^-α
    q = sum(K, dims=2)[:]    # save for Nyström in `transform`
    Q_α_inv = Diagonal(1 ./ q .^ α)
    K̃ = Q_α_inv * K * Q_α_inv    # K⁽ᵅ⁾ in paper

    # Symmetric conjugate A of K̃:
    #   (a) Markov matrix P = D^-1 K̃ ⟹ K̃ = D P
    #   (b) Symmetric conjugate A = D^{-1/2} K̃ D^{-1/2}
    #   ⟹ A = D^{1/2} P D^{-1/2}
    #   ∴ A ϕ = λ ϕ ⟹ (D^{1/2} P D^{-1/2}) ϕ = D^{1/2} P ψ
    d = sum(K̃, dims=2)[:]
    D_invsqrt = Diagonal(1 ./ sqrt.(d))
    S = D_invsqrt * K̃ * D_invsqrt

    return S, D_invsqrt, q
end

"""
    fix_signs!(Φ)

Fix sign convention of eigenvectors based on the sign of the largest dimension.
"""
function fix_signs!(Φ::AbstractMatrix{<:Real})
    for j ∈ axes(Φ, 2)
        # Find index of largest absolute value in column k
        i_max = argmax(abs.(Φ[:, j]))
        if Φ[i_max, j] < 0
            Φ[:, j] .*= -1
        end
    end

    return Φ
end

"""
    spectral_decomp(K, α, r; iterations=1_000, tol=1e-12)

Eigendecompose the diffusion operator up to `r` values.
"""
function spectral_decomp(S::SparseMatrixCSC{<:Real}, D_invsqrt::Diagonal{<:Real}, r::Int; iterations=1_000, tol=1e-12)
    # Partial eigendecomposition - only need r+1 eigenpairs
    # Arpack's eigs() works on sparse matrices directly, O(nr) not O(n²)
    λ, Φ = eigs(S, nev=r+1, which=:LR, maxiter=iterations, tol=tol)
    λ, Φ = real.(λ), real.(Φ)    # just to make sure

    # Drop the trivial leading eigenvalue (λ = 1, constant eigenvector)
    perm = sortperm(λ, rev=true)[2:end]
    λ, Φ = λ[perm], Φ[:, perm]

    # Fix sign ambiguity deterministically
    fix_signs!(Φ)

    # Recover right eigenvectors of P: Ψ = D^{-1/2} Φ
    # Diagonal(d_invsqrt) * Vs: scales row i by d_invsqrt[i] → Φ[i,k] = d_invsqrt[i]*Vs[i,k]
    Ψ = D_invsqrt * Φ    # n × r

    # L2-normalize columns of Ψ
    Ψ ./= sqrt.(sum(Ψ .^ 2, dims=1))

    return λ, Ψ
end

"""
    fit_diffusion_map(X, n_components; n_neighbors, ϵ, α, t, kwargs...)

Fit a diffusion map to data `X` (d × n matrix).

Parameters
----------
n_components : number of diffusion coordinates to retain
n_neighbors  : number of neighbors for sparse kernel (default 64)
ϵ            : kernel bandwidth; if nothing, uses median heuristic
α            : density normalization (0 = none, 0.5 = Fokker-Planck, 1 = Laplace-Beltrami)
t            : diffusion time (scales eigenvalues as λᵗ; t = 1 is standard)
"""
function fit_diffusion_map(
    X::AbstractMatrix{<:Real},
    n_components::Int=2;
    n_neighbors::Int=64,
    ϵ::Union{Nothing, Real}=nothing,
    α::Real=0.5,
    t::Int=1,
    kwargs...
)
    # Sparse kernel K
    ϵ = isnothing(ϵ) ? select_bandwidth(X) : ϵ
    K = sparse_kernel(X, n_neighbors, ϵ)

    # α-normalize K
    S, D_invsqrt, q = normalize_kernel(K, α)

    # Spectral decomposition of Markov P (info stored in S)
    λ, Ψ = spectral_decomp(S, D_invsqrt, n_components; kwargs...)

    return DiffusionMap(X, λ, Ψ, q, n_neighbors, ϵ, α, t)
end


#======================#
#= Transform new data =#
#======================#

"""
    transform(dmap::DiffusionMap)

Embedding of the training data: ``\\mathbf z(\\mathbf x_i) = [\\lambda_1^t \\psi_1(\\mathbf x_i), \\dots, \\lambda_k^t \\psi_k(\\mathbf x_i)]`` for all ``i = 1, \\dots, n``.
"""
function transform(dmap::DiffusionMap)
    # Each column is a point, each row a diffusion coordinate scaled by λᵗ
    return (dmap.λ .^ dmap.t) .* dmap.Ψ'   # r × n
end
"""
    transform(dmap::DiffusionMap, X)

Embed new samples `X` (d × m) using the Nyström extension.

The Nyström formula places each new point x as:
    zᵣ(x) = (1 / λᵣ) ∑ⱼ k̃(x, xⱼ) ψᵣ(xⱼ)

where k̃ is the α-normalized kernel. This is exact in the limit of dense
training data and costs O(m * n_neighbors) per query using the KD-tree.
"""
function transform(dmap::DiffusionMap, X::AbstractMatrix{<:Real})
    n = size(dmap.X, 2)    # training size
    m = size(X, 2)    # test size

    # Find neighbors of new points in training data
    tree = KDTree(dmap.X)
    idx, dist = knn(tree, X, dmap.n_neighbors, true)

    P = zeros(n, m)    # initialize Markov matrix
    for i ∈ 1:m
        # Build kernel row: k(xᵢ, xⱼ) for all xⱼ ∈ 𝒩(xᵢ)
        k = zeros(n)
        for (j, d) in zip(idx[i], dist[i])
            k[j] = exp(-d^2 / dmap.ϵ)
        end

        # qᵢ = ∑ⱼ k(xᵢ, xⱼ)
        q = sum(k)

        # k̃(xᵢ, xⱼ) = k(xᵢ, xⱼ) / (q(xᵢ)^α * q(xⱼ)^α)
        k̃ = k ./ (q ^ dmap.α .* dmap.q .^ dmap.α)

        # Row-normalise ⟹ Markov row (sums to 1)
        P[:, i] = k̃ ./ sum(k̃)
    end

    # z(xᵢ) = λᵗ ⊙ ψ(xᵢ) = λᵗ⁻¹ ⊙ (Ψᵀ pᵢ)
    # λ .^ (t-1) ∈ r
    # Ψ' ∈ r × n and P ∈ n × m ⟹ Ψ' * P ∈ r × m
    Z = dmap.λ .^ (dmap.t - 1) .* (dmap.Ψ' * P)   # r × m

    return Z
end

"""
    predict(dmap::DiffusionMap, X)

Similar `predict` API to that of PCA.
"""
MultivariateStats.predict(dmap::DiffusionMap, X::AbstractMatrix{<:Real}) = transform(dmap, X)
MultivariateStats.predict(dmap::DiffusionMap, x::AbstractVector{<:Real}) = transform(dmap, x[:, 1:1])[:]
