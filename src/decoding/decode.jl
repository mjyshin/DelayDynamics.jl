#=====================#
#= Decoding function =#
#=====================#

decode(
    dec::Decoder{P, D},
    Z::AbstractVecOrMat{<:Real},
    i::Union{Int, AbstractVector{Int}}=1:D
) where {P, D} = rand.(normalize(dec.model, Z, i))
