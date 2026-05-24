#=======================#
#= Bandwidth heuristic =#
#=======================#

"""
    select_bandwidth(X, k) -> T

Estimate the Gaussian kernel bandwidth using a k-NN median heuristic.

Returns `2 * median(ρ)` where `ρᵢ` is the squared distance from point `i` to its `k`-th
nearest neighbor. This is analogous to twice the local variance of the point cloud.

`k` defaults to `⌈log(n)⌉` where `n = size(X, 2)`.
"""
function select_bandwidth(
    X::AbstractMatrix{T},
    k::Int = ceil(Int, log1p(size(X, 2))),
) where {T<:AbstractFloat}
    k > 0 || throw(ArgumentError("k must be a positive integer, got $k"))

    tree = KDTree(X)
    _, dist = knn(tree, X, k + 1, true)    # k+1 to include self; drop self below
    ρ = last.(dist) .^ 2                   # squared distance to k-th neighbor
    return T(2median(ρ))
end

#===================#
#= Kernel building =#
#===================#

"""
    sparse_kernel(X, k, ϵ) -> SparseMatrixCSC{T}

Build a symmetric sparse Gaussian kernel matrix using the `k` nearest neighbors of each point.

Costs O(nk) storage instead of O(n²) for the dense kernel. The matrix is symmetrized by
taking the elementwise maximum of `K` and `K'`, which handles the asymmetry that arises when
k-NN neighborhoods are not mutually consistent.
"""
function sparse_kernel(
    X::AbstractMatrix{T},
    k::Int,
    ϵ::T,
) where {T<:AbstractFloat}
    k > 0 || throw(ArgumentError("Number of neighbors k must be a positive integer, got $k"))
    ϵ > zero(T) || throw(ArgumentError("Kernel bandwidth ϵ must be positive, got $ϵ"))

    n = size(X, 2)
    n > k || throw(ArgumentError(
        "Number of training points ($n) must exceed n_neighbors ($k)"
    ))

    tree = KDTree(X)
    idx, dist = knn(tree, X, k + 1, true)    # +1 includes self (skipped below)

    # Pre-allocate COO buffers (exactly n*k entries, one per neighbor per point).
    # Using `rows`/`cols` instead of `I`/`J` avoids shadowing `LinearAlgebra.I`.
    rows = Vector{Int}(undef, n * k)
    cols = Vector{Int}(undef, n * k)
    vals = Vector{T}(undef, n * k)

    ptr = 0
    for i ∈ 1:n
        for (j, d) ∈ zip(idx[i][2:end], dist[i][2:end])    # [2:end] skips self at position 1
            ptr += 1
            rows[ptr] = i
            cols[ptr] = j
            vals[ptr] = exp(-d^2 / ϵ)                      # Gaussian kernel k(xᵢ, xⱼ)
        end
    end

    K = sparse(rows, cols, vals, n, n)
    return max.(K, K')    # symmetrize: take max to fill in asymmetric k-NN entries
end

#========================#
#= Kernel normalization =#
#========================#

"""
    normalize_kernel(K, α) -> (A, D_invsqrt, q)

α-normalize the kernel `K` and form the symmetric conjugate `A` of the Markov operator.

**α-normalization** `K ↦ K̃ = Q⁻ᵅ K Q⁻ᵅ` reduces sampling-density bias:
- `α = 0`: standard (unnormalized) graph Laplacian
- `α = 0.5`: Fokker-Planck operator — recovers the generator of the dynamics
- `α = 1`: Laplace-Beltrami operator — purely geometric, fully density-blind

Returns:
- `A = D⁻¹/² K̃ D⁻¹/²`: symmetric matrix similar to the Markov operator `P = D⁻¹ K̃` (same eigenvalues, suitable for symmetric eigensolvers)
- `D_invsqrt`: the `D⁻¹/²` factor, needed to recover Markov eigenvectors from `A`'s eigenvectors
- `q`: the raw (pre-normalization) row sums of `K`, stored for Nyström extension
"""
function normalize_kernel(
    K::SparseMatrixCSC{T},
    α::T,
) where {T<:AbstractFloat}
    zero(T) ≤ α ≤ one(T) || throw(ArgumentError(
        "Density normalization exponent α must satisfy 0 ≤ α ≤ 1, got $α"
    ))

    # Save raw row sums *before* α-normalization — these are needed in `transform`
    # to approximate q(x_new) for out-of-sample Nyström extension.
    q = vec(sum(K, dims=2))             # Vector{T}, length n

    # K ↦ K̃ = Q⁻ᵅ K Q⁻ᵅ
    Q_α_inv = Diagonal(one(T) ./ q .^ α)
    K̃ = Q_α_inv * K * Q_α_inv

    # Symmetric conjugate: A = D⁻¹/² K̃ D⁻¹/²
    #   A ϕ = λ ϕ  ⟺  P (D⁻¹/² ϕ) = λ (D⁻¹/² ϕ),  so  ψ ≔ D⁻¹/² ϕ  is a Markov eigenvector
    d = vec(sum(K̃, dims=2))
    D_invsqrt = Diagonal(one(T) ./ sqrt.(d))
    A = D_invsqrt * K̃ * D_invsqrt

    return A, D_invsqrt, q
end

#========================#
#= Spectral eigensolver =#
#========================#

"""
    fix_signs!(Φ) -> Φ

Resolve the sign ambiguity of eigenvectors in-place. Each column is flipped so that
its entry with the largest absolute value is positive. This makes results deterministic
across platforms and restarts.
"""
function fix_signs!(Φ::AbstractMatrix{T}) where {T<:AbstractFloat}
    for j ∈ axes(Φ, 2)
        col = view(Φ, :, j)                               # no-copy column view
        idx = argmax(i -> abs(col[i]), eachindex(col))    # avoids allocating abs.(col)
        if col[idx] < zero(T)
            col .*= -one(T)
        end
    end
    return Φ
end

"""
    spectral_decomp(A, D_invsqrt, r; maxiter, tol) -> (λ, Ψ)

Compute the top `r` non-trivial eigenpairs of the symmetric conjugate matrix `A` and
recover the eigenvectors `Ψ` of the Markov diffusion operator.

ARPACK's `eigs` is used for the partial eigendecomposition (O(nr) rather than O(n²)).
The computation is always performed in `Float64` for numerical stability regardless of
the model precision `T`; results are cast back to `T` afterward.
"""
function spectral_decomp(
    A::SparseMatrixCSC{T},
    D_invsqrt::Diagonal{T},
    r::Int;
    maxiter::Int = 300,
    tol::Real = 0.0,
) where {T<:AbstractFloat}
    # ARPACK's Fortran backend operates in Float64. Convert if necessary; the branch
    # is eliminated at compile time for T=Float64 (no allocation, no copy).
    A64 = T === Float64 ? A : Float64.(A)
    λ64, Φ64 = eigs(A64; nev=r + 1, which=:LR, maxiter, tol=Float64(tol))

    # Cast back to T; take real parts (imaginary parts are numerical noise for symmetric A)
    λ = T.(real.(λ64))      # (r+1,)
    Φ = T.(real.(Φ64))      # n × (r+1)

    # Drop the trivial leading eigenpair: λ₁ ≈ 1 with a constant eigenvector
    perm = sortperm(λ, rev=true)[2:end]
    λ = λ[perm]             # (r,)
    Φ = Φ[:, perm]          # n × r

    fix_signs!(Φ)

    # Recover Markov eigenvectors: ψ ≔ D⁻¹/² ϕ
    #   A ϕ = λ ϕ  ⟹  (D⁻¹/² K̃ D⁻¹/²) ϕ = λ ϕ
    #                 ⟹  K̃ ψ = λ D ψ
    #                 ⟹  P ψ = λ ψ,  where P = D⁻¹ K̃  ∎
    Ψ = D_invsqrt * Φ       # n × r, element type T

    # L²-normalize columns of Ψ (sum(abs2,...) avoids allocating Ψ .^ 2)
    Ψ ./= sqrt.(sum(abs2, Ψ, dims=1))

    return λ, Ψ
end

#=======#
#= Fit =#
#=======#

"""
    fit_diffusion_map(X, n_components=2; kwargs...) -> DiffusionMap{T, D, R}

Fit a diffusion map to the data matrix `X` (`D × n`) and return a [`DiffusionMap`](@ref).

The element type `T` of the returned model matches `eltype(X)`. To use single precision,
pass a `Float32` matrix.

# Arguments
- `X::AbstractMatrix{<:AbstractFloat}`: data with observations as columns.
- `n_components::Int=2`: number of diffusion coordinates to retain.

# Keyword arguments
- `n_neighbors::Int=64`: number of nearest neighbors for the sparse kernel.
- `ϵ::Union{Nothing,Real}=nothing`: kernel bandwidth. `nothing` triggers the median heuristic via [`select_bandwidth`](@ref).
- `α::Real=0.5`: density normalization (0 = graph Laplacian, 0.5 = Fokker-Planck, 1 = Laplace-Beltrami).
- `t::Int=1`: diffusion time; eigenvalues are scaled as λᵗ in the embedding.
- `maxiter::Int=300`: maximum ARPACK iterations.
- `tol::Real=0.0`: ARPACK convergence tolerance (`0.0` = machine precision).

See also: [`transform`](@ref), [`MultivariateStats.fit`](@ref).
"""
function fit_diffusion_map(
    X::AbstractMatrix{<:AbstractFloat},
    n_components::Int = 2;
    n_neighbors::Int = 64,
    ϵ::Union{Nothing, Real} = nothing,
    α::Real = 0.5,
    t::Int = 1,
    maxiter::Int = 300,
    tol::Real = 0.0,
)
    T = eltype(X)
    n = size(X, 2)

    # --- Validate user-supplied hyperparameters up front for clear error messages ---
    n_components > 0 || throw(ArgumentError(
        "n_components must be a positive integer, got $n_components"
    ))
    # eigs needs at least r+2 columns to work (Krylov subspace constraint)
    n_components + 1 < n || throw(ArgumentError(
        "n_components ($n_components) must be strictly less than n - 1 = $(n - 1)"
    ))
    n_neighbors > 0 || throw(ArgumentError(
        "n_neighbors must be a positive integer, got $n_neighbors"
    ))
    zero(T) ≤ T(α) ≤ one(T) || throw(ArgumentError(
        "α must satisfy 0 ≤ α ≤ 1, got $α"
    ))
    t ≥ 0 || throw(ArgumentError("Diffusion time t must be nonnegative, got $t"))

    # Ensure a dense, column-major Matrix{T} for KDTree (NearestNeighbors requires this)
    Xmat = X isa Matrix{T} ? X : Matrix{T}(X)

    # Resolve bandwidth
    ϵ_T = isnothing(ϵ) ? select_bandwidth(Xmat) : T(ϵ)
    ϵ_T > zero(T) || throw(ArgumentError(
        "Kernel bandwidth ϵ must be positive; the median heuristic returned ϵ=$ϵ_T — " *
        "check that your data is not degenerate (all points identical or collinear)."
    ))

    α_T = T(α)

    K               = sparse_kernel(Xmat, n_neighbors, ϵ_T)
    A, D_invsqrt, q = normalize_kernel(K, α_T)
    λ, Ψ            = spectral_decomp(A, D_invsqrt, n_components; maxiter, tol)

    return DiffusionMap(Xmat, λ, Ψ, q, n_neighbors, ϵ_T, α_T, t)
end

"""
    fit(DiffusionMap, X; n_components=2, kwargs...) -> DiffusionMap

MultivariateStats-compatible entry point. Equivalent to [`fit_diffusion_map`](@ref).

```julia
dmap = fit(DiffusionMap, X; n_components=3, α=1.0)
```
"""
function fit(
    ::Type{DiffusionMap},
    X::AbstractMatrix{<:AbstractFloat};
    n_components::Int = 2,
    kwargs...,
)
    return fit_diffusion_map(X, n_components; kwargs...)
end

#=============#
#= Transform =#
#=============#

"""
    transform(dmap::DiffusionMap) -> Matrix{T}

Return the diffusion embedding of the **training** data.

Each column `i` is the scaled embedding of training point `xᵢ`:
```
z(xᵢ) = [λ₁ᵗ ψ₁(xᵢ), …, λᴿᵗ ψᴿ(xᵢ)]
```
Returns an `R × n` matrix.
"""
function transform(dmap::DiffusionMap{T}) where {T}
    return (dmap.λ .^ dmap.t) .* dmap.Ψ'   # R × n
end

"""
    transform(dmap::DiffusionMap, X) -> Matrix{T}

Embed **new** data `X` (`D × m`) using the Nyström extension.

For each new point `x`, the Nyström formula is:
```
zᵣ(x) = λᵣᵗ⁻¹ ∑ⱼ∈𝒩(x)  k̃(x, xⱼ) ψᵣ(xⱼ)
```
where `k̃` is the α-normalized kernel and `𝒩(x)` is the set of `n_neighbors` nearest
training points. This costs **O(m · n_neighbors · R)** — a factor of `n / n_neighbors`
cheaper than the naive O(m · n · R) dense formulation, which is typically 100–1000×.

Input `X` is promoted to element type `T` automatically if needed.
"""
function transform(
    dmap::DiffusionMap{T, D, R},
    X::AbstractMatrix{<:Real},
) where {T, D, R}
    size(X, 1) == D || throw(DimensionMismatch(
        "Input data has $(size(X, 1)) features but model was trained on $D features"
    ))

    m = size(X, 2)

    # Promote to model precision so KDTree distances are in T
    Xq = X isa AbstractMatrix{T} ? X : Matrix{T}(X)

    # All hot-path quantities are cached on the model — no rebuild per call.
    idx, dist = knn(dmap.tree, Xq, dmap.n_neighbors, true)
    Z = zeros(T, R, m)

    @inbounds for i ∈ 1:m
        nb  = idx[i]    # indices of k nearest training points
        dij = dist[i]   # corresponding distances
        k   = length(nb)

        # Gaussian kernel values for the k neighbors. We reuse the same buffer
        # for k_vals → k̃ → p (Markov weights) to avoid three separate allocations.
        k_vals = Vector{T}(undef, k)
        @simd for j ∈ 1:k
            k_vals[j] = exp(-T(dij[j])^2 / dmap.ϵ)
        end
        q_new   = sum(k_vals)
        q_new_α = q_new^dmap.α

        # α-normalize in place: k̃(x, xⱼ) = k(x, xⱼ) / (q(x)^α · q(xⱼ)^α)
        ksum = zero(T)
        @simd for j ∈ 1:k
            k_vals[j] /= q_new_α * dmap.q_α[nb[j]]
            ksum += k_vals[j]
        end

        # Row-normalize: k_vals now holds the Markov weights p
        @simd for j ∈ 1:k
            k_vals[j] /= ksum
        end

        # Nyström embedding: z = λᵗ⁻¹ ⊙ (Ψ[nb, :]' * p)
        # Hand-roll the matrix-vector product over the k-neighbor submatrix to
        # avoid allocating Ψ[nb, :] (k × R) on every query.
        for r ∈ 1:R
            acc = zero(T)
            @simd for j ∈ 1:k
                acc += dmap.Ψ[nb[j], r] * k_vals[j]
            end
            Z[r, i] = dmap.λᵗ⁻¹[r] * acc
        end
    end

    return Z    # R × m
end

#================================#
#= MultivariateStats predict API =#
#================================#

"""
    predict(dmap::DiffusionMap, X) -> Matrix{T}
    predict(dmap::DiffusionMap, x) -> Vector{T}

Aliases for [`transform`](@ref) following the MultivariateStats `predict` convention.
"""
predict(dmap::DiffusionMap, X::AbstractMatrix{<:Real}) = transform(dmap, X)
predict(dmap::DiffusionMap, x::AbstractVector{<:Real}) = transform(dmap, reshape(x, :, 1))[:]
