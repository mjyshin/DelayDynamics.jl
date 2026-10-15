## AbstractDecoder ##

"""
    AbstractDecoder{T, P, D}

Common supertype for [`Decoder`](@ref) and [`TransformedDecoder`](@ref), so
phase-space `Dynamics` can hold either.
"""
abstract type AbstractDecoder{T <: AbstractFloat, P, D} end

## Decoder ##

"""
    Decoder{T, P, D, GI, GP}

Maps phase-space coordinates back to the original data variables.
`gp_independent`/`gp_correlated` are independent/correlated GPs for `vars_independent`/`vars_correlated`
(each `nothing` if unused; at least one must be set). `vars_decoded =
sort(union(vars_independent, vars_correlated))`.
"""
struct Decoder{T <: AbstractFloat, P, D, GI, GP} <: AbstractDecoder{T, P, D}
    gp_independent::GI   # GaussianProcess{T} subtype, or Nothing
    gp_correlated::GP     # GaussianProcess{T} subtype, or Nothing
    vars_independent::Vector{Int}
    vars_correlated::Vector{Int}
    vars_decoded::Vector{Int}
end

function Decoder(
        gp_independent,
        gp_correlated,
        vars_independent::AbstractVector{Int},
        vars_correlated::AbstractVector{Int}
)
    (isnothing(gp_independent) && isnothing(gp_correlated)) &&
        throw(ArgumentError("At least one of gp_independent, gp_correlated must be non-nothing"))
    isempty(intersect(vars_independent, vars_correlated)) ||
        throw(ArgumentError("vars_independent and vars_correlated must be disjoint"))
    all(v -> v > 0, vars_independent) || throw(ArgumentError("Invalid vars_independent."))
    all(v -> v > 0, vars_correlated) || throw(ArgumentError("Invalid vars_correlated."))
    issorted(vars_independent) || throw(ArgumentError("Unordered vars_independent."))
    issorted(vars_correlated) || throw(ArgumentError("Unordered vars_correlated."))
    if !isnothing(gp_independent)
        D_i = outdim(gp_independent)
        length(vars_independent) == D_i ||
            throw(DimensionMismatch("vars_independent has length $(length(vars_independent)) but GP predicts $D_i outputs"))
    end
    if !isnothing(gp_correlated)
        D_p = outdim(gp_correlated)
        length(vars_correlated) == D_p ||
            throw(DimensionMismatch("vars_correlated has length $(length(vars_correlated)) but GP predicts $D_p outputs"))
    end
    ref = isnothing(gp_independent) ? gp_correlated : gp_independent
    T = eltype(ref)
    P = indim(ref)
    vars = sort(union(vars_independent, vars_correlated))
    D = length(vars)
    return Decoder{T, P, D, typeof(gp_independent), typeof(gp_correlated)}(
        gp_independent, gp_correlated,
        Vector{Int}(vars_independent), Vector{Int}(vars_correlated), Vector{Int}(vars)
    )
end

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
stores the unwrapped `decoder` and runs in `u`. Fields other than `decoder`/`transform`
delegate to the wrapped `Decoder`.
"""
struct TransformedDecoder{
    T <: AbstractFloat, P, D, Dec <: Decoder{T, P, D}, Tr <: RowTransform{T}} <:
       AbstractDecoder{T, P, D}
    decoder::Dec
    transform::Tr
end

function Base.getproperty(tdec::TransformedDecoder, s::Symbol)
    (s === :decoder || s === :transform) && return getfield(tdec, s)
    return getproperty(getfield(tdec, :decoder), s)
end

# The decoder that runs on transformed data `u` (what a `Dynamics` stores)
_untransformed(dec::Decoder) = dec
_untransformed(tdec::TransformedDecoder) = tdec.decoder
