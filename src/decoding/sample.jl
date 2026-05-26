#=====================#
#= Decoder sampling  =#
#=====================#

"""
    Base.rand(dec::Decoder, z::AbstractVector, vars=1:outdim(dec))
    Base.rand(dec::Decoder, Z::AbstractMatrix, vars=1:outdim(dec))

Sample from the per-variable posterior predictive distribution of `dec` at the
phase coordinate(s) `z` (or `Z`). `vars` selects which output variables to
sample (default: all).
"""
function Base.rand(
    dec::Decoder{T, P, D},
    Z::AbstractMatrix{<:Real},
    i::Union{Int, AbstractVector{Int}} = 1:D,
) where {T, P, D}
    return rand.(Distributions.Normal(dec.model, Z, i))
end
function Base.rand(
    dec::Decoder{T, P, D},
    z::AbstractVector{<:Real},
    i::Union{Int, AbstractVector{Int}} = 1:D,
) where {T, P, D}
    return rand(dec, reshape(z, :, 1), i)[:, 1]
end
