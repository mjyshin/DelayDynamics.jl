#=============#
#= Embedding =#
#=============#

"""
    Embedding{T<:AbstractFloat, Di, P}

A fitted encoder paired with its phase-space representation
`z = predict(encoder, y)`. The element type is unified to `T` for type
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


Base.eltype(::Embedding{T}) where {T} = T
Base.size(emb::Embedding) = size(emb.encoder)
Base.size(emb::Embedding, i::Int) = size(emb)[i]
Base.length(emb::Embedding) = length(emb.z)


#==========================#
#= Convention helpers     =#
#==========================#

"""
    _dimsxsamples(Y) -> AbstractMatrix

Coerce supported input types into a `(dims × samples)` column-major matrix for
internal use. Accepted inputs (in preference order):

- `StateSpaceSet` — `n × P` ordering is transposed to `P × n`.
- `ColVecs` — `d × n` wrapper; inner matrix returned directly.
- `RowVecs` — `n × d` wrapper; transposed to `d × n`.
- `AbstractVector{<:AbstractVector}` — each element is a `d`-vector; stacked as columns.
- `AbstractMatrix` — **interpreted as `dims × samples` (`d × n`)**; a warning is
  issued nudging users toward the preferred vector-of-vectors forms above.
"""
_dimsxsamples(Y::StateSpaceSet) = Matrix(transpose(Matrix(Y)))
_dimsxsamples(Y::ColVecs) = Y.X
_dimsxsamples(Y::RowVecs) = Matrix(transpose(Y.X))
_dimsxsamples(Y::AbstractVector{<:AbstractVector}) = reduce(hcat, Y)
function _dimsxsamples(Y::AbstractMatrix)
    @warn "Passing a plain matrix is interpreted as (dims × samples). " *
          "Prefer StateSpaceSet, ColVecs, RowVecs, or AbstractVector{<:AbstractVector} instead."
    return Y
end


#==========================#
#= Embedding constructor  =#
#==========================#

"""
    Embedding(Y, d, τ=1; reducer_phase=:none, …) -> Embedding

Fit the encoding pipeline on training data `Y` and return an [`Embedding`](@ref).

Preferred inputs: `StateSpaceSet`, `ColVecs`, `RowVecs`, or
`AbstractVector{<:AbstractVector}` (each element is one sample). A plain
`AbstractMatrix` is also accepted but interpreted as `(dims × samples)` and
triggers a warning nudging toward the preferred forms.
"""
Embedding(
    Y::Union{StateSpaceSet, ColVecs, RowVecs, AbstractVector{<:AbstractVector}, AbstractMatrix},
    d::Int, τ::Int = 1; kwargs...,
) = _fit_embedding(_dimsxsamples(Y), d, τ; kwargs...)

Embedding(y::AbstractVector{<:Real}, d::Int, τ::Int = 1; kwargs...) =
    _fit_embedding(reshape(y, 1, :), d, τ; kwargs...)
