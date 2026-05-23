#=============#
#= Embedding =#
#=============#

"""
    Embedding{T<:AbstractFloat}

A fitted encoder paired with the training data `Y` and its phase-space representation
`Z = encode(enc, Y)`. The element type is unified to `T` for type stability and to enable
single-precision pipelines.

# Fields
- `enc`: the fitted [`Encoder`](@ref)
- `Y`: training data after the encoder's `std_data` and the column-truncation imposed by
  delay embedding (`size(Y) = (n_vars, n′)` where `n′ = n - (d-1)τ`)
- `Z`: phase-space embedding (`size(Z) = (phase_dim, n′)`)
"""
struct Embedding{T<:AbstractFloat}
    enc::Encoder{T}
    Y::Matrix{T}
    Z::Matrix{T}

    function Embedding(enc::Encoder{T}, Y::Matrix{T}, Z::Matrix{T}) where {T<:AbstractFloat}
        size(Y, 1) == indim(enc) || throw(DimensionMismatch(
            "Y has $(size(Y, 1)) rows, expected indim(enc) = $(indim(enc))"
        ))
        size(Z, 1) == outdim(enc) || throw(DimensionMismatch(
            "Z has $(size(Z, 1)) rows, expected outdim(enc) = $(outdim(enc))"
        ))
        size(Y, 2) == size(Z, 2) || throw(DimensionMismatch(
            "Y has $(size(Y, 2)) columns but Z has $(size(Z, 2)); they must agree"
        ))
        return new{T}(enc, Y, Z)
    end
end

Base.eltype(::Embedding{T}) where {T} = T
Base.size(emb::Embedding) = size(emb.enc)
Base.size(emb::Embedding, i::Int) = size(emb)[i]
