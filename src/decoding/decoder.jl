## Decoder ##

"""
    Decoder{T, P, D, G}

Maps phase-space coordinates back to the original data variables via a single
[`MIMOGaussianProcess`](@ref) `gp` (D outputs, P-dimensional input). `vars`
records which ambient data indices the D outputs correspond to.
"""
struct Decoder{T <: AbstractFloat, P, D, G <: GaussianProcess{T}}
    gp::G
    vars::Vector{Int}
end

# MIMO outer constructor
function Decoder(gp::G, vars::AbstractVector{Int}) where {G <: MIMOGaussianProcess}
    T = eltype(gp); P = indim(gp); D = outdim(gp)
    D_v = length(vars)
    D_v == D || throw(DimensionMismatch("vars has length $D_v but GP predicts D=$D outputs"))
    length(unique(vars)) == D || throw(ArgumentError("Repeated variables."))
    issorted(vars)             || throw(ArgumentError("Unordered variables."))
    all(vars .> 0)             || throw(ArgumentError("Invalid variables."))
    return Decoder{T, P, D, G}(gp, Vector{Int}(vars))
end

# MISO outer constructor (D=1)
function Decoder(gp::G, vars::AbstractVector{Int}) where {G <: MISOGaussianProcess}
    T = eltype(gp); P = indim(gp)
    length(vars) == 1 || throw(DimensionMismatch("MISO GP has 1 output; vars must have 1 entry"))
    all(vars .> 0)    || throw(ArgumentError("Invalid variables."))
    return Decoder{T, P, 1, G}(gp, Vector{Int}(vars))
end

Base.size(::Decoder{T, P, D}) where {T, P, D} = (P, D)
Base.size(dec::Decoder, i::Int) = size(dec)[i]
Base.eltype(::Decoder{T}) where {T} = T
indim(::Decoder{T, P}) where {T, P} = P
outdim(::Decoder{T, P, D}) where {T, P, D} = D


## FiniteDecoder ##

"""
    FiniteDecoder{T, P, D, G}

A [`Decoder`](@ref) pinned at `N` phase points (P×N matrix). Created by
calling a decoder: `dec(z)` or `dec(Z)`.

Statistics return `N`-point `StateSpaceSet`s:
    mean(fd), var(fd), std(fd), rand([rng,] fd)
"""
struct FiniteDecoder{T <: AbstractFloat, P, D, G <: GaussianProcess{T}}
    gp::G
    X::Matrix{T}       # P×N query points
    vars::Vector{Int}  # global ambient data indices for the D outputs
end

# MIMO outer constructor
function FiniteDecoder(
        gp::G, X::AbstractMatrix, vars::AbstractVector{Int},
    ) where {G <: MIMOGaussianProcess}
    T = eltype(gp); P = indim(gp); D = outdim(gp)
    FiniteDecoder{T, P, D, G}(gp, Matrix{T}(X), Vector{Int}(vars))
end

# MISO outer constructor (D=1)
function FiniteDecoder(
        gp::G, X::AbstractMatrix, vars::AbstractVector{Int},
    ) where {G <: MISOGaussianProcess}
    T = eltype(gp); P = indim(gp)
    FiniteDecoder{T, P, 1, G}(gp, Matrix{T}(X), Vector{Int}(vars))
end

Base.eltype(::FiniteDecoder{T}) where {T} = T
Base.size(::FiniteDecoder{T, P, D}) where {T, P, D} = (P, D)
Base.size(fd::FiniteDecoder, i::Int) = size(fd)[i]
indim(::FiniteDecoder{T, P}) where {T, P} = P
outdim(::FiniteDecoder{T, P, D}) where {T, P, D} = D


## Callable: decoder → FiniteDecoder ##

"""
    (dec::Decoder)(z::AbstractVector{<:Real}) -> FiniteDecoder

Pin `dec` at a single phase vector `z` (length `P`).
"""
function (dec::Decoder{T, P, D})(z::AbstractVector{<:Real}) where {T, P, D}
    length(z) == P || throw(
        DimensionMismatch("z has length $(length(z)) but decoder expects P = $P")
    )
    return dec(reshape(z, P, 1))    # delegate to the _Input callable below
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
    return FiniteDecoder(dec.gp, Matrix{T}(Z_mat), dec.vars)
end
