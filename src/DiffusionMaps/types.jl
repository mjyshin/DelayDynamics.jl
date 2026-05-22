#=================#
#= Diffusion map =#
#=================#

struct DiffusionMap{D, R}
    X::AbstractMatrix{<:Real}    # Training data (d × n), needed for Nyström transform
    λ::AbstractVector{<:Real}    # Eigenvalues (r,)
    Ψ::AbstractMatrix{<:Real}    # Eigenvectors (n × r), columns are diffusion coordinates
    q::AbstractVector{<:Real}    # Row sums of kernel (needed for Nyström normalization)
    n_neighbors::Int    # used to build sparse kernel
    ϵ::Real    # kernel bandwidth
    α::Real    # density normalization exponent
    t::Int    # diffusion time

    function DiffusionMap(
        X::AbstractMatrix{<:Real},
        λ::AbstractVector{<:Real},
        Ψ::AbstractMatrix{<:Real},
        q::AbstractVector{<:Real},
        n_neighbors::Int,
        ϵ::Real,
        α::Real,
        t::Int,
    )
        D = size(X, 1)
        R = length(λ)
        @assert size(Ψ, 2) == R
        @assert n_neighbors > 0 "Invalid n_neighbors: Must be greater than 0."
        @assert ϵ > 0 "Invalid ϵ: Must be greater than 0."
        @assert 0 ≤ α ≤ 1 "Invalid α: Must be 0 ≤ α ≤ 1."
        @assert t ≥ 0 "Invalid t: Must be nonnegative."

        new{D, R}(X, λ, Ψ, q, n_neighbors, ϵ, α, t)
    end
end

Base.size(::DiffusionMap{D, R}) where {D, R} = (D, R)
Base.size(dmap::DiffusionMap, i::Int) = size(dmap)[i]
