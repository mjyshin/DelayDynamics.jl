## AbstractDecoder ##

"""
    AbstractDecoder{T, P, D}

Common supertype for [`Decoder`](@ref) and [`TransformedDecoder`](@ref), so
`PhaseDynamics` can hold either.
"""
abstract type AbstractDecoder{T <: AbstractFloat, P, D} end

## Decoder ##

"""
    Decoder{T, P, D, GI, GP}

Maps phase-space coordinates back to the original data variables.
`gp_indep`/`gp_corr` are independent/correlated GPs for `vars_indep`/`vars_corr`
(each `nothing` if unused; at least one must be set). `vars_decode =
sort(union(vars_indep, vars_corr))`.
"""
struct Decoder{T <: AbstractFloat, P, D, GI, GP} <: AbstractDecoder{T, P, D}
    gp_indep::GI   # GaussianProcess{T} subtype, or Nothing
    gp_corr::GP     # GaussianProcess{T} subtype, or Nothing
    vars_indep::Vector{Int}
    vars_corr::Vector{Int}
    vars_decode::Vector{Int}
end

function Decoder(
        gp_indep,
        gp_corr,
        vars_indep::AbstractVector{Int},
        vars_corr::AbstractVector{Int}
)
    (isnothing(gp_indep) && isnothing(gp_corr)) &&
        throw(ArgumentError("At least one of gp_indep, gp_corr must be non-nothing"))
    isempty(intersect(vars_indep, vars_corr)) ||
        throw(ArgumentError("vars_indep and vars_corr must be disjoint"))
    all(v -> v > 0, vars_indep) || throw(ArgumentError("Invalid vars_indep."))
    all(v -> v > 0, vars_corr) || throw(ArgumentError("Invalid vars_corr."))
    issorted(vars_indep) || throw(ArgumentError("Unordered vars_indep."))
    issorted(vars_corr) || throw(ArgumentError("Unordered vars_corr."))
    if !isnothing(gp_indep)
        D_i = outdim(gp_indep)
        length(vars_indep) == D_i ||
            throw(DimensionMismatch("vars_indep has length $(length(vars_indep)) but GP predicts $D_i outputs"))
    end
    if !isnothing(gp_corr)
        D_p = outdim(gp_corr)
        length(vars_corr) == D_p ||
            throw(DimensionMismatch("vars_corr has length $(length(vars_corr)) but GP predicts $D_p outputs"))
    end
    ref = isnothing(gp_indep) ? gp_corr : gp_indep
    T = eltype(ref)
    P = indim(ref)
    vars = sort(union(vars_indep, vars_corr))
    D = length(vars)
    return Decoder{T, P, D, typeof(gp_indep), typeof(gp_corr)}(
        gp_indep, gp_corr,
        Vector{Int}(vars_indep), Vector{Int}(vars_corr), Vector{Int}(vars)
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
or `Decoder(embedding, y)` for an `embedding` with a `transform`). `transf` is the fitted
[`RowTransform`](@ref): public predictions are reported in raw `y` units. A `Dynamics`
stores the unwrapped `decoder` and runs in `u`. Fields other than `decoder`/`transf`
delegate to the wrapped `Decoder`.
"""
struct TransformedDecoder{
    T <: AbstractFloat, P, D, Dec <: Decoder{T, P, D}, Tr <: RowTransform{T}} <:
       AbstractDecoder{T, P, D}
    decoder::Dec
    transf::Tr
end

function Base.getproperty(tdec::TransformedDecoder, s::Symbol)
    (s === :decoder || s === :transf) && return getfield(tdec, s)
    return getproperty(getfield(tdec, :decoder), s)
end

data_transform(::Decoder) = _NO
data_transform(tdec::TransformedDecoder) = tdec.transf

# The decoder that runs on transformed data `u` (what a `Dynamics` stores)
_untransformed(dec::Decoder) = dec
_untransformed(tdec::TransformedDecoder) = tdec.decoder
