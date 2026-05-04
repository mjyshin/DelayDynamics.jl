#=================#
#= Diffusion map =#
#=================#

struct DiffusionMap
    X::AbstractMatrix{<:Real}    # Training data (d × n), needed for Nyström transform
    λ::AbstractVector{<:Real}    # Eigenvalues (r,)
    Ψ::AbstractMatrix{<:Real}    # Eigenvectors (n × r), columns are diffusion coordinates
    q::AbstractVector{<:Real}    # Row sums of kernel (needed for Nyström normalization)
    # Hyperparameters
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
        @assert 0 ≤ α ≤ 1
        new(X, λ, Ψ, q, n_neighbors, ϵ, α, t)
    end
end
