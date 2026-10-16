## AbstractDecoder ##

"""
    AbstractDecoder{T, P, D}

Common supertype for [`Decoder`](@ref) and [`TransformedDecoder`](@ref), so
phase-space `Dynamics` can hold either.
"""
abstract type AbstractDecoder{T <: AbstractFloat, P, D} end

## Decoder ##

"""
    Decoder{T, P, D, Pr}

Maps phase-space coordinates back to the data rows `predictor.vars` (a one-lag
[`Predictor`](@ref)): its independent GPs predict rows `vars_independent`, its correlated
GPs rows `vars_correlated`. Fit one with `Decoder(z, y; …)` or `Decoder(embedding, y; …)`.
"""
struct Decoder{T <: AbstractFloat, P, D, Pr <: Predictor} <: AbstractDecoder{T, P, D}
    predictor::Pr

    function Decoder(predictor::Pr) where {Pr <: Predictor}
        length(predictor) == 1 ||
            throw(ArgumentError("a decoder's predictor has one GP per row group, not per lag"))
        gp = _first_gp(predictor)
        return new{eltype(gp), HeteroscedasticGPs.indim(gp), length(predictor.vars), Pr}(
            predictor)
    end
end

function Decoder(
        gp_independent, gp_correlated,
        vars_independent::AbstractVector{Int}, vars_correlated::AbstractVector{Int}
)
    Decoder(Predictor(_one_lag(gp_independent), _one_lag(gp_correlated),
        vars_independent, vars_correlated))
end

_one_lag(::Nothing) = nothing
_one_lag(gp) = [gp]

Base.size(::AbstractDecoder{T, P, D}) where {T, P, D} = (P, D)
Base.size(dec::AbstractDecoder, i::Int) = size(dec)[i]
Base.eltype(::AbstractDecoder{T}) where {T} = T
indim(::AbstractDecoder{T, P}) where {T, P} = P
outdim(::AbstractDecoder{T, P, D}) where {T, P, D} = D

## FiniteDecoder ##

"""
    FiniteDecoder{T, P, D, Dec}

A decoder `Dec <: AbstractDecoder` pinned at `N` phase points (`Z`, a `P×N` matrix).
Created by calling a decoder: `dec(z)`. `mean`/`var`/`std`/`rand` return `N`-point
`StateSpaceSet`s, in raw `y` units for a [`TransformedDecoder`](@ref).
"""
struct FiniteDecoder{T <: AbstractFloat, P, D, Dec <: AbstractDecoder{T, P, D}}
    decoder::Dec
    Z::Matrix{T}       # P×N query points
end

function FiniteDecoder(decoder::AbstractDecoder{T, P, D}, Z::AbstractMatrix) where {T, P, D}
    FiniteDecoder{T, P, D, typeof(decoder)}(decoder, Matrix{T}(Z))
end

Base.eltype(::FiniteDecoder{T}) where {T} = T
Base.size(::FiniteDecoder{T, P, D}) where {T, P, D} = (P, D)
Base.size(fd::FiniteDecoder, i::Int) = size(fd)[i]
indim(::FiniteDecoder{T, P}) where {T, P} = P
outdim(::FiniteDecoder{T, P, D}) where {T, P, D} = D

## Callable: decoder → FiniteDecoder ##

"""
    (dec::AbstractDecoder)(z::AbstractVector{<:Real}) -> FiniteDecoder

Pin `dec` at a single phase vector `z` (length `P`). `z` is an already-encoded point, not
raw ingestion — a missing-data gap already arrives here as `NaN`, a valid `Real`.
"""
function (dec::AbstractDecoder{T, P, D})(z::AbstractVector{<:Real}) where {T, P, D}
    length(z) == P || throw(
        DimensionMismatch("z has length $(length(z)) but decoder expects P = $P")
    )
    return FiniteDecoder(dec, reshape(z, P, 1))
end

"""
    (dec::AbstractDecoder)(z::_Input) -> FiniteDecoder

Pin `dec` at the `N` phase points `z`. Accepted forms:
`StateSpaceSet`, `ColVecs`, `RowVecs`, `AbstractVector{<:AbstractVector}`, or a
raw `AbstractMatrix` (dims × N, with an ambiguity warning).
"""
function (dec::AbstractDecoder{T, P, D})(z::_Input) where {T, P, D}
    Z_mat = _to_colmajor(z)
    size(Z_mat, 1) == P || throw(
        DimensionMismatch("z is $(size(Z_mat, 1))-dimensional but decoder expects P = $P")
    )
    return FiniteDecoder(dec, Z_mat)
end

## TransformedDecoder ##

"""
    TransformedDecoder{T, P, D, Dec, Tr} <: AbstractDecoder{T, P, D}

A [`Decoder`](@ref) fit on transformed data `u = f(y / s)` (`Decoder(z, y; transform=…)`,
or `Decoder(embedding, y)` for an `embedding` with a `transform`). `transform` is the fitted
[`RowTransform`](@ref): public predictions are reported in raw `y` units. A `Dynamics`
rolls out the unwrapped `decoder` in `u`.
"""
struct TransformedDecoder{
    T <: AbstractFloat, P, D, Dec <: Decoder{T, P, D}, Tr <: RowTransform{T}} <:
       AbstractDecoder{T, P, D}
    decoder::Dec
    transform::Tr
end

# The decoder that runs on transformed data `u` (what a `Dynamics` stores)
_untransformed(dec::Decoder) = dec
_untransformed(tdec::TransformedDecoder) = tdec.decoder

"""
    vars_decoded(dec) -> Vector{Int}

The data rows that `dec` decodes.
"""
vars_decoded(dec::Decoder) = dec.predictor.vars
vars_decoded(tdec::TransformedDecoder) = vars_decoded(tdec.decoder)
