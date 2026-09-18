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
(each `nothing` if unused; at least one must be set). `vars =
sort(union(vars_indep, vars_corr))`.
"""
struct Decoder{T <: AbstractFloat, P, D, GI, GP} <: AbstractDecoder{T, P, D}
    gp_indep::GI   # GaussianProcess{T} subtype, or Nothing
    gp_corr::GP     # GaussianProcess{T} subtype, or Nothing
    vars_indep::Vector{Int}
    vars_corr::Vector{Int}
    vars::Vector{Int}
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
    FiniteDecoder{T, P, D, GI, GP}

A [`Decoder`](@ref) pinned at `N` phase points (`P×N` matrix). Created by
calling a decoder: `dec(z)` or `dec(Z)`. `mean`/`var`/`std`/`rand` return
`N`-point `StateSpaceSet`s.
"""
struct FiniteDecoder{T <: AbstractFloat, P, D, GI, GP}
    gp_indep::GI   # GaussianProcess{T} subtype, or Nothing
    gp_corr::GP     # GaussianProcess{T} subtype, or Nothing
    vars_indep::Vector{Int}
    vars_corr::Vector{Int}
    vars::Vector{Int}  # global ambient data indices for the D outputs
    X::Matrix{T}       # P×N query points
end

function FiniteDecoder(dec::Decoder, X::AbstractMatrix)
    T = eltype(dec)
    return FiniteDecoder{
        T, indim(dec), outdim(dec), typeof(dec.gp_indep), typeof(dec.gp_corr)}(
        dec.gp_indep, dec.gp_corr,
        dec.vars_indep, dec.vars_corr, dec.vars,
        Matrix{T}(X)
    )
end

Base.eltype(::FiniteDecoder{T}) where {T} = T
Base.size(::FiniteDecoder{T, P, D}) where {T, P, D} = (P, D)
Base.size(fd::FiniteDecoder, i::Int) = size(fd)[i]
indim(::FiniteDecoder{T, P}) where {T, P} = P
outdim(::FiniteDecoder{T, P, D}) where {T, P, D} = D

## Callable: decoder → FiniteDecoder ##

"""
    (dec::Decoder)(z::AbstractVector{<:Real}) -> FiniteDecoder

Pin `dec` at a single phase vector `z` (length `P`). `z` is an already-encoded point, not
raw ingestion — a missing-data gap already arrives here as `NaN`, a valid `Real`.
"""
function (dec::Decoder{T, P, D})(z::AbstractVector{<:Real}) where {T, P, D}
    length(z) == P || throw(
        DimensionMismatch("z has length $(length(z)) but decoder expects P = $P")
    )
    return FiniteDecoder(dec, Matrix{T}(reshape(z, P, 1)))
end

"""
    (dec::Decoder)(Z::_Input) -> FiniteDecoder

Pin `dec` at `N` phase points packed as a `P×N` matrix `Z`. Accepted forms:
`StateSpaceSet`, `ColVecs`, `RowVecs`, `AbstractVector{<:AbstractVector}`, or a
raw `AbstractMatrix` (dims × N, with an ambiguity warning).
"""
function (dec::Decoder{T, P, D})(Z::_Input) where {T, P, D}
    Z_mat = _to_colmajor(Z)
    size(Z_mat, 1) == P || throw(
        DimensionMismatch("Z is $(size(Z_mat, 1))-dimensional but decoder expects P = $P")
    )
    return FiniteDecoder(dec, Matrix{T}(Z_mat))
end

## TransformedDecoder ##

"""
    TransformedDecoder{T, P, D, GI, GP} <: AbstractDecoder{T, P, D}

A [`Decoder`](@ref) fit against an `asinh`-warped target
(`Decoder(z, y; asinh=true)`). Wraps the underlying `Decoder` (fit in
transformed space) with the `ZScoreTransform` needed to invert predictions
back to native `y` units. All fields other than `dec`/`std` delegate to the
wrapped `Decoder`.
"""
struct TransformedDecoder{T <: AbstractFloat, P, D, GI, GP} <: AbstractDecoder{T, P, D}
    dec::Decoder{T, P, D, GI, GP}
    std::ZScoreTransform{T, Vector{T}}
end

function Base.getproperty(tdec::TransformedDecoder, s::Symbol)
    (s === :dec || s === :std) && return getfield(tdec, s)
    return getproperty(getfield(tdec, :dec), s)
end

"""
    TransformedFiniteDecoder{T, P, D, GI, GP}

A [`TransformedDecoder`](@ref) pinned at `N` phase points. Created by calling
a `TransformedDecoder`: `tdec(z)` or `tdec(Z)`. `mean`/`var`/`std`/`rand` are
reported in native `y` units.
"""
struct TransformedFiniteDecoder{T <: AbstractFloat, P, D, GI, GP}
    fd::FiniteDecoder{T, P, D, GI, GP}
    std::ZScoreTransform{T, Vector{T}}
end

function Base.getproperty(tfd::TransformedFiniteDecoder, s::Symbol)
    (s === :fd || s === :std) && return getfield(tfd, s)
    return getproperty(getfield(tfd, :fd), s)
end

Base.eltype(::TransformedFiniteDecoder{T}) where {T} = T
Base.size(tfd::TransformedFiniteDecoder) = size(tfd.fd)
Base.size(tfd::TransformedFiniteDecoder, i::Int) = size(tfd.fd, i)
indim(tfd::TransformedFiniteDecoder) = indim(tfd.fd)
outdim(tfd::TransformedFiniteDecoder) = outdim(tfd.fd)

function (tdec::TransformedDecoder)(z::AbstractVector{<:Real})
    TransformedFiniteDecoder(tdec.dec(z), tdec.std)
end
(tdec::TransformedDecoder)(Z::_Input) = TransformedFiniteDecoder(tdec.dec(Z), tdec.std)
