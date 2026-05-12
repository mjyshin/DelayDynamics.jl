#==================================#
#= Decode new phase to data space =#
#==================================#

# normalize(
#     dec::Decoder, z::AbstractVector{<:Real}
# ) = normalize.(dec.model, getindex.(dec.θ, :ϵ), Ref(z))

decode(
    dec::Decoder{P, D},
    Z::AbstractVecOrMat{<:Real},
    i::Union{Int, AbstractVector{Int}}=1:D
) where {P, D} = rand.(normalize(dec.model, Z, i))
