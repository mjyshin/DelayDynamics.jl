#=============#
#= Embedding =#
#=============#

"""
    Embedding{T<:AbstractFloat, I, P}

A fitted encoder paired with the training data and its phase-space representation
`z = transform(encoder, y)`. The element type is unified to `T` for type
stability and to enable single-precision pipelines.

`y` and `z` are `StateSpaceSet`s — ordered collections of fixed-dimensional
points where each "point" is a time sample. Index `embedding.y[t]` returns an
`SVector{I, T}`; `embedding.y[:, j]` returns the `j`-th variable's timeseries.

# Type parameters
- `T`: floating-point element type.
- `I`: input (ambient) dimension — `indim(encoder)`.
- `P`: phase-space dimension — `outdim(encoder)`.

# Fields
- `encoder::Encoder{T}` — the fitted encoder pipeline
- `y::StateSpaceSet{I, T}` — truncated training data (`n′` time samples in `I` dims)
- `z::StateSpaceSet{P, T}` — phase-space embedding (`n′` time samples in `P` dims)
"""
struct Embedding{T<:AbstractFloat, I, P}
    encoder::Encoder{T}
    y::StateSpaceSet{I, T}
    z::StateSpaceSet{P, T}

    function Embedding(
        encoder::Encoder{T},
        y::StateSpaceSet{I, T},
        z::StateSpaceSet{P, T},
    ) where {T<:AbstractFloat, I, P}
        indim(encoder)  == I || throw(DimensionMismatch(
            "y has dim $I but indim(encoder) = $(indim(encoder))"
        ))
        outdim(encoder) == P || throw(DimensionMismatch(
            "z has dim $P but outdim(encoder) = $(outdim(encoder))"
        ))
        length(y) == length(z) || throw(DimensionMismatch(
            "y has $(length(y)) time samples but z has $(length(z))"
        ))
        return new{T, I, P}(encoder, y, z)
    end
end

"""
    Embedding(encoder, Y::AbstractMatrix, Z::AbstractMatrix)

Convenience constructor that lifts the `(vars × time)` matrices `Y` (`I × n′`)
and `Z` (`P × n′`) into `StateSpaceSet`s and constructs the `Embedding`.
"""
function Embedding(
    encoder::Encoder{T},
    Y::AbstractMatrix{T},
    Z::AbstractMatrix{T},
) where {T<:AbstractFloat}
    return Embedding(encoder, StateSpaceSet(transpose(Y)), StateSpaceSet(transpose(Z)))
end

Base.eltype(::Embedding{T}) where {T} = T
Base.size(emb::Embedding) = size(emb.encoder)
Base.size(emb::Embedding, i::Int) = size(emb)[i]
Base.length(emb::Embedding) = length(emb.y)


#==========================#
#= Convention helpers     =#
#==========================#

"""
    _dimsxsamples(Y) -> AbstractMatrix

Coerce a `StateSpaceSet` (samples × dims) or a `Matrix` already in `(dims ×
samples)` form into a `(dims × samples)` matrix.
"""
_dimsxsamples(Y::StateSpaceSet) = Matrix(transpose(Matrix(Y)))
_dimsxsamples(Y::AbstractMatrix) = Y


#==========================#
#= Embedding constructor  =#
#==========================#

"""
    Embedding(Y, d, τ=1; reduce_phase=:none, …) -> Embedding

Fit the encoding pipeline on training data `Y` (`StateSpaceSet` in samples ×
dims, or `Matrix` in `(dims × samples)`) and return an [`Embedding`](@ref).
"""
Embedding(Y::Union{StateSpaceSet, AbstractMatrix}, d::Int, τ::Int = 1; kwargs...) =
    _fit_embedding(_dimsxsamples(Y), d, τ; kwargs...)

Embedding(y::AbstractVector, d::Int, τ::Int = 1; kwargs...) =
    Embedding(reshape(y, 1, :), d, τ; kwargs...)
