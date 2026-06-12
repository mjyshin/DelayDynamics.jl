#===========#
#= Decoder =#
#===========#

"""
    Decoder{T, P, D}

Maps phase-space coordinates back to the original data variables. Holds a
[`Predictor`](@ref) of shape `(D × 1)` — one GP per output variable, single
time lag — together with the data-row indices `vars` it decodes to.
"""
struct Decoder{T <: AbstractFloat, P, D}
    predictor::Predictor{T, P, D, 1}
    vars::Vector{Int}

    function Decoder(
            predictor::Predictor{T, P, D, 1},
            vars::AbstractVector{Int},
        ) where {T, P, D}
        length(vars) == D || throw(
            DimensionMismatch(
                "vars has length $(length(vars)) but decoder predicts D=$D outputs"
            )
        )
        length(unique(vars)) == D || throw(ArgumentError("Repeated variables."))
        issorted(vars) || throw(ArgumentError("Unordered variables."))
        all(vars .> 0) || throw(ArgumentError("Invalid variables."))

        return new{T, P, D}(predictor, Vector{Int}(vars))
    end
end

Base.size(::Decoder{T, P, D}) where {T, P, D} = (P, D)
Base.size(dec::Decoder, i::Int) = size(dec)[i]
Base.eltype(::Decoder{T}) where {T} = T

MultivariateStats.indim(::Decoder{T, P}) where {T, P} = P
MultivariateStats.outdim(::Decoder{T, P, D}) where {T, P, D} = D


#================#
#= FiniteDecoder =#
#================#

"""
    FiniteDecoder{T, P, D, G}

A [`Decoder`](@ref) pinned at one or more phase points, backed by a
[`BatchFinitePredictor`](@ref). Created by calling a decoder: `dec(z)` or
`dec(Z)`. Use `rand`, `mean`, `var`, etc. to get `StateSpaceSet` outputs.

- `dec(z::AbstractVector)` — single phase vector → 1-point batch
- `dec(Z::_Input)` — `P × N` phase matrix → N-point batch
"""
struct FiniteDecoder{T <: AbstractFloat, P, D, G}
    bfp::BatchFinitePredictor{T, P, D, G}
    vars::Vector{Int}   # which ambient data indices this decoder produces
end

Base.eltype(::FiniteDecoder{T}) where {T} = T
Base.size(::FiniteDecoder{T, P, D}) where {T, P, D} = (P, D)
Base.size(fd::FiniteDecoder, i::Int) = size(fd)[i]

MultivariateStats.indim(::FiniteDecoder{T, P}) where {T, P} = P
MultivariateStats.outdim(::FiniteDecoder{T, P, D}) where {T, P, D} = D


#=====================================#
#= Callable: decoder → FiniteDecoder =#
#=====================================#

"""
    (dec::Decoder)(z::AbstractVector{<:Real}) -> FiniteDecoder

Pin `dec` at a single phase vector `z` (length `P`). The resulting
`FiniteDecoder` evaluates all D output GPs at that one point.
"""
function (dec::Decoder{T, P, D})(z::AbstractVector{<:Real}) where {T, P, D}
    length(z) == P || throw(
        DimensionMismatch(
            "z has length $(length(z)) but decoder expects P = $P"
        )
    )
    return FiniteDecoder(dec.predictor(ColVecs(reshape(convert(Vector{T}, z), P, 1))), dec.vars)
end

"""
    (dec::Decoder)(Z::_Input) -> FiniteDecoder

Pin `dec` at `N` phase points packed as a `P × N` matrix `Z`. Accepted forms:
`StateSpaceSet`, `ColVecs`, `RowVecs`, `AbstractVector{<:AbstractVector}`, or a
raw `AbstractMatrix` (dims × N, with an ambiguity warning).
"""
function (dec::Decoder{T, P, D})(Z::_Input) where {T, P, D}
    Z_mat = _to_colmajor(Z)
    size(Z_mat, 1) == P || throw(
        DimensionMismatch(
            "Z is $(size(Z_mat, 1))-dimensional but decoder expects P = $P"
        )
    )
    return FiniteDecoder(dec.predictor(ColVecs(Z_mat)), dec.vars)
end
