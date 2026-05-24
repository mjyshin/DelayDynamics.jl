#=================#
#= Diffusion map =#
#=================#

"""
    DiffusionMap{T<:AbstractFloat, D, R, K}

Fitted diffusion map model.

# Type parameters
- `T`: floating-point precision of the embedding, e.g. `Float32` or `Float64`.
- `D`: dimensionality of the input (ambient) space.
- `R`: number of retained diffusion components (output dimension).
- `K`: concrete `NearestNeighbors.KDTree` type, inferred at construction.

The model stores the training data for out-of-sample extension via the Nyström method.
Use [`indim`](@ref), [`outdim`](@ref), and `Base.eltype` to query dimensions and precision.

# Fields
- `X`: training data matrix (`D × n`), retained for Nyström extension.
- `λ`: top-`R` non-trivial eigenvalues of the diffusion operator.
- `Ψ`: diffusion coordinates at training points (`n × R`); columns are eigenvectors.
- `q`: raw kernel row sums (`n`-vector), used for Nyström α-normalization.
- `n_neighbors`: number of nearest neighbors used to build the sparse kernel.
- `ϵ`: Gaussian kernel bandwidth.
- `α`: density normalization exponent (0 = none, 0.5 = Fokker-Planck, 1 = Laplace-Beltrami).
- `t`: diffusion time; eigenvalues are scaled as λᵗ when embedding.

# Precomputed hot-path caches (built at construction)
- `tree`: `KDTree(X)`, reused by every `transform` call (the dominant allocation if
  it were rebuilt per call).
- `q_α`: `q .^ α`, reused in Nyström α-normalization.
- `λᵗ⁻¹`: `λ .^ (t-1)`, reused in the final Nyström scaling.

# Example
```julia
dmap = fit(DiffusionMap, X; n_components=3, α=0.5)   # Float64 (default)
dmap = fit(DiffusionMap, Float32.(X); n_components=3) # Float32 — half memory, faster on GPU
Z    = transform(dmap)        # embed training data  (R × n)
Z_new = transform(dmap, X_new) # embed new data via Nyström (R × m)
```
"""
struct DiffusionMap{T<:AbstractFloat, D, R, K}
    X::Matrix{T}        # Training data          (D × n)
    λ::Vector{T}        # Diffusion eigenvalues  (R,)
    Ψ::Matrix{T}        # Diffusion eigenvectors (n × R)
    q::Vector{T}        # Kernel row sums        (n,)
    n_neighbors::Int
    ϵ::T
    α::T
    t::Int

    # Hot-path caches
    tree::K             # KDTree(X)
    q_α::Vector{T}      # q .^ α
    λᵗ⁻¹::Vector{T}     # λ .^ (t-1)

    function DiffusionMap{T, D, R}(
        X::Matrix{T},
        λ::Vector{T},
        Ψ::Matrix{T},
        q::Vector{T},
        n_neighbors::Int,
        ϵ::T,
        α::T,
        t::Int,
    ) where {T<:AbstractFloat, D, R}
        n = size(X, 2)

        # Dimension consistency checks
        size(X, 1) == D || throw(DimensionMismatch(
            "Training data has $(size(X, 1)) features but DiffusionMap was declared with D=$D"
        ))
        length(λ) == R || throw(DimensionMismatch(
            "Got $(length(λ)) eigenvalues but DiffusionMap was declared with R=$R components"
        ))
        size(Ψ, 2) == R || throw(DimensionMismatch(
            "Eigenvector matrix has $(size(Ψ, 2)) columns but expected R=$R"
        ))
        size(Ψ, 1) == n || throw(DimensionMismatch(
            "Eigenvector matrix has $(size(Ψ, 1)) rows but training data has $n points"
        ))
        length(q) == n || throw(DimensionMismatch(
            "Kernel row-sum vector has length $(length(q)) but training data has $n points"
        ))

        # Hyperparameter validity checks
        n_neighbors > 0 || throw(ArgumentError(
            "n_neighbors must be a positive integer, got $n_neighbors"
        ))
        ϵ > zero(T) || throw(ArgumentError(
            "Kernel bandwidth ϵ must be positive, got $ϵ"
        ))
        zero(T) ≤ α ≤ one(T) || throw(ArgumentError(
            "Density normalization exponent α must satisfy 0 ≤ α ≤ 1, got $α"
        ))
        t ≥ 0 || throw(ArgumentError(
            "Diffusion time t must be nonnegative, got $t"
        ))

        # Precompute hot-path quantities. KDTree construction is O(n log n) and
        # easily the dominant per-call cost if rebuilt inside `transform`.
        tree  = KDTree(X)
        q_α   = q .^ α
        λᵗ⁻¹  = λ .^ (t - 1)

        new{T, D, R, typeof(tree)}(X, λ, Ψ, q, n_neighbors, ϵ, α, t, tree, q_α, λᵗ⁻¹)
    end
end

"""
    DiffusionMap(X, λ, Ψ, q, n_neighbors, ϵ, α, t)

Outer convenience constructor that infers `T`, `D`, and `R` from the supplied arrays.
All array arguments must share the same element type `T<:AbstractFloat`.
"""
function DiffusionMap(
    X::Matrix{T},
    λ::Vector{T},
    Ψ::Matrix{T},
    q::Vector{T},
    n_neighbors::Int,
    ϵ::T,
    α::T,
    t::Int,
) where {T<:AbstractFloat}
    D = size(X, 1)
    R = length(λ)
    return DiffusionMap{T, D, R}(X, λ, Ψ, q, n_neighbors, ϵ, α, t)
end

#===================#
#= Query interface =#
#===================#

"""
    indim(dmap::DiffusionMap) -> Int

Return the dimensionality of the input (ambient) space.
"""
indim(::DiffusionMap{T, D, R}) where {T, D, R} = D

"""
    outdim(dmap::DiffusionMap) -> Int

Return the number of retained diffusion components.
"""
outdim(::DiffusionMap{T, D, R}) where {T, D, R} = R

"""
    Base.eltype(dmap::DiffusionMap) -> Type

Return the floating-point element type `T` of the model.
"""
Base.eltype(::DiffusionMap{T}) where {T} = T

"""
    Base.size(dmap::DiffusionMap) -> (D, R)
    Base.size(dmap::DiffusionMap, i::Int) -> Int

Return `(indim(dmap), outdim(dmap))`, or a single dimension.
"""
Base.size(::DiffusionMap{T, D, R}) where {T, D, R} = (D, R)
Base.size(dmap::DiffusionMap, i::Int) = size(dmap)[i]

function Base.show(io::IO, dmap::DiffusionMap{T, D, R}) where {T, D, R}
    n = size(dmap.X, 2)
    print(io, "DiffusionMap{$T} $D → $R components  (n=$n training points, ϵ=$(round(dmap.ϵ; sigdigits=3)), α=$(dmap.α), t=$(dmap.t))")
end
