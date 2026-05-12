#=============#
#= Embedding =#
#=============#

struct Embedding{D, P}
    enc::Encoder{D, P}
    Y::AbstractMatrix{<:Real}
    Z::AbstractMatrix{<:Real}

    function Embedding(
        enc::Encoder{D, P},
        Y::AbstractMatrix{<:Real},
        Z::AbstractMatrix{<:Real}
    ) where {D, P}
        size(Y, 1) == D || throw(DimensionMismatch("Y has $(size(Y,1)) rows, expected $D"))
        size(Z, 1) == P || throw(DimensionMismatch("Z has $(size(Z,1)) rows, expected $P"))
        size(Y, 2) == size(Z, 2) || throw(DimensionMismatch("Y and Z have different sample counts"))

        new{D, P}(enc, Y, Z)
    end
end

Base.size(::Embedding{D, P}) where {D, P} = (D, P)
Base.size(emb::Embedding, i::Int) = size(emb)[i]
