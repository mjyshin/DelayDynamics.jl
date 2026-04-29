#=============#
#= Embedding =#
#=============#

struct Embedding
    enc::Encoder
    Y::AbstractMatrix{<:Real}
    Z::AbstractMatrix{<:Real}
    dims_data::Int
    dims_phase::Int
    function Embedding(
        enc::Encoder,
        Y::AbstractMatrix{<:Real},
        Z::AbstractMatrix{<:Real},
        dims_data::Int,
        dims_phase::Int
    )
        @assert dims_data == enc.dims_data == size(Y, 1)
        @assert dims_phase == enc.dims_phase == size(Z, 1)
        @assert size(Y, 2) == size(Z, 2)
        new(enc, Y, Z, dims_data, dims_phase)
    end
end
Embedding(enc::Encoder, Y::AbstractMatrix{<:Real}, Z::AbstractMatrix{<:Real}) = begin
    Embedding(enc, Y, Z, enc.dims_data, enc.dims_phase)
end
