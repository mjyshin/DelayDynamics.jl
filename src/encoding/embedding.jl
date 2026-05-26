#=============#
#= Embedding =#
#=============#

"""
    Embedding{T<:AbstractFloat, Di, P}

A fitted encoder paired with its phase-space representation
`z = transform(encoder, y)`. The element type is unified to `T` for type
stability and to enable single-precision pipelines.

`z` is a `StateSpaceSet` — an ordered collection of fixed-dimensional points
where each "point" is a time sample. Index `embedding.z[t]` returns an
`SVector{P, T}`; `embedding.z[:, j]` returns the `j`-th phase coordinate's
timeseries.

# Type parameters
- `T`: floating-point element type.
- `Di`: input (ambient) dimension — `indim(encoder)`.
- `P`: phase-space dimension — `outdim(encoder)`.

# Fields
- `encoder::Encoder{T}` — the fitted encoder pipeline
- `z::StateSpaceSet{P, T}` — phase-space embedding (`n′` time samples in `P` dims)
"""
struct Embedding{T<:AbstractFloat, Di, P}
    encoder::Encoder{T}
    z::StateSpaceSet{P, T}

    function Embedding(
        encoder::Encoder{T},
        z::StateSpaceSet{P, T},
    ) where {T<:AbstractFloat, P}
        Di = indim(encoder)
        outdim(encoder) == P || throw(DimensionMismatch(
            "z has dim $P but outdim(encoder) = $(outdim(encoder))"
        ))
        return new{T, Di, P}(encoder, z)
    end
end

"""
    Embedding(encoder, Z::AbstractMatrix)

Convenience constructor that lifts a `(samples × phase_dim)` matrix `Z`
(`n′ × P`) into a `StateSpaceSet` and constructs the `Embedding`.
"""
function Embedding(
    encoder::Encoder{T},
    Z::AbstractMatrix{T},
) where {T<:AbstractFloat}
    return Embedding(encoder, StateSpaceSet(Z))
end

Base.eltype(::Embedding{T}) where {T} = T
Base.size(emb::Embedding) = size(emb.encoder)
Base.size(emb::Embedding, i::Int) = size(emb)[i]
Base.length(emb::Embedding) = length(emb.z)


#==========================#
#= Convention helpers     =#
#==========================#

"""
    _dimsxsamples(Y) -> AbstractMatrix

Coerce a `StateSpaceSet` (samples × dims) or a `Matrix` in `(samples × dims)`
form into a `(dims × samples)` column-major matrix for internal use.
"""
_dimsxsamples(Y::StateSpaceSet) = Matrix(transpose(Matrix(Y)))
_dimsxsamples(Y::AbstractMatrix) = Matrix(transpose(Y))


#==========================#
#= Embedding constructor  =#
#==========================#

"""
    Embedding(Y, d, τ=1; reduce_phase=:none, …) -> Embedding

Fit the encoding pipeline on training data `Y` (`StateSpaceSet` in samples ×
dims, or `Matrix` in `(samples × dims)`) and return an [`Embedding`](@ref).
"""
Embedding(Y::Union{StateSpaceSet, AbstractMatrix}, d::Int, τ::Int = 1; kwargs...) =
    _fit_embedding(_dimsxsamples(Y), d, τ; kwargs...)

Embedding(y::AbstractVector, d::Int, τ::Int = 1; kwargs...) =
    Embedding(reshape(y, :, 1), d, τ; kwargs...)
