#==================================#
#= Decode new phase to data space =#
#==================================#

normalize(
    dec::Decoder, z::AbstractVector{<:Real}
) = normalize.(dec.model, getindex.(dec.θ, :ϵ), Ref(z))

decode(
    dec::Decoder, z::AbstractVector{<:Real}
) = rand.(normalize(dec, z))
