## AbstractDecoder ##

"""
    AbstractDecoder{T, P, D}

Supertype of [`Decoder`](@ref). `T`, `P` and `D` are the element type and the
input and output sizes, or `Nothing` for a `Decoder` description.
"""
abstract type AbstractDecoder{T, P, D} end

## ExactPredictor ##

"""
    ExactPredictor{T}

The `predictor` of a trained [`Decoder`](@ref) whose embedding keeps the newest value of
every decoded row: `u[idxs_predicted] = A * z + b`, with no GP and no variance. Built by
[`_exact_predictor`](@ref). It has the methods of `FiniteDecoder` that a fitted
[`Predictor`](@ref) has.
"""
struct ExactPredictor{T <: AbstractFloat}
    A::Matrix{T}      # D×P
    b::Vector{T}
    idxs_predicted::Vector{Int}

    function ExactPredictor(
            A::Matrix{T}, b::Vector{T}, idxs::Vector{Int}) where {T <: AbstractFloat}
        size(A, 1) == length(b) == length(idxs) || throw(DimensionMismatch(
            "A has $(size(A, 1)) rows, b $(length(b)) and idxs_predicted $(length(idxs))"))
        return new{T}(A, b, idxs)
    end
end

# `(T, P, D)` of a decoder with this predictor
_decoder_params(::Nothing) = (Nothing, Nothing, Nothing)
_decoder_params(pr::ExactPredictor{T}) where {T} = (T, size(pr.A, 2), size(pr.A, 1))
function _decoder_params(pr::Predictor)
    length(pr) == 1 || throw(ArgumentError(
        "a decoder's predictor has one GP per row group, not per lag"))
    gp = _first_gp(pr)
    return eltype(gp), size(gp, 1), length(pr.idxs_predicted)
end

## Decoder ##

"""
    Decoder{T, P, D, Pr} <: AbstractDecoder{T, P, D}

Maps phase-space coordinates back to the data rows `idxs_predicted(dec)`: its settings and,
once trained, its `predictor` (a one-lag [`Predictor`](@ref) of GPs, or an
[`ExactPredictor`](@ref)). Build a description with `Decoder(; …)` and fit it with
[`train`](@ref)`(dec, emb, y)`.
`train` never changes `dec`. A trained decoder predicts in the transformed units `u` of the
embedding it was trained on.

`T` is the element type, `P` the phase dimension and `D` the number of predicted rows of a
trained decoder; all three are `Nothing` for a description.

# Fields
- `predict`, `correlate`, `noise`: the settings (see `Decoder(; …)`).
- `predictor`: the fitted GPs or the exact map, or `nothing` before `train`. Internal.

The settings of a trained decoder are the recipe `train` used. Changing them (for example
with `ConstructionBase.setproperties`) does not refit `predictor`; call `train` again.
"""
struct Decoder{T, P, D, Pr <: Union{Nothing, Predictor, ExactPredictor}} <:
       AbstractDecoder{T, P, D}
    predict::Union{Nothing, Int, Vector{Int}}
    correlate::Any
    noise::AbstractNoiseModel
    predictor::Pr

    function Decoder(predict::Union{Nothing, _Rows}, correlate, noise::AbstractNoiseModel,
            predictor::Pr) where {Pr <: Union{Nothing, Predictor, ExactPredictor}}
        T, P, D = _decoder_params(predictor)
        return new{T, P, D, Pr}(
            _rows_vector(predict), _own(correlate), noise, predictor)
    end
end

# The settings of `dec` with the fitted `predictor` (`nothing` gives the description)
function _with_predictor(dec::Decoder, predictor)
    return Decoder(dec.predict, dec.correlate, dec.noise, predictor)
end

_istrained(dec::Decoder) = !isnothing(dec.predictor)
_istrained(::AbstractDecoder) = true
_train_hint(::Decoder) = "train(dec, emb, y)"

# A trained decoder with the default settings
Decoder(predictor::Predictor) = _with_predictor(Decoder(), predictor)

function Decoder(
        gp_independent, gp_correlated,
        idxs_independent::AbstractVector{Int}, idxs_correlated::AbstractVector{Int}
)
    Decoder(Predictor(_one_lag(gp_independent), _one_lag(gp_correlated),
        idxs_independent, idxs_correlated))
end

_one_lag(::Nothing) = nothing
_one_lag(gp) = [gp]

Base.size(::AbstractDecoder{T, P, D}) where {T, P, D} = (P, D)
Base.size(dec::Decoder{Nothing}) = size(_check_trained(dec, "size"))
Base.size(dec::AbstractDecoder, i::Int) = size(dec)[i]
Base.eltype(::AbstractDecoder{T}) where {T} = T
indim(::AbstractDecoder{T, P}) where {T, P} = P
indim(dec::Decoder{Nothing}) = indim(_check_trained(dec, "indim"))
outdim(::AbstractDecoder{T, P, D}) where {T, P, D} = D
outdim(dec::Decoder{Nothing}) = outdim(_check_trained(dec, "outdim"))

## FiniteDecoder ##

"""
    FiniteDecoder{T, P, D, Dec}

A decoder `Dec <: AbstractDecoder` pinned at `N` phase points (`Z`, a `P×N` matrix).
Created by calling a decoder: `dec(z)`. `mean`/`var`/`std`/`rand` return `N`-point
`StateSpaceSet`s, in the transformed units `u` the decoder was trained in.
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

# A description has no phase dimension to pin
function (dec::Decoder{Nothing})(z::AbstractVector{<:Real})
    _check_trained(dec, "calling a Decoder")
end
(dec::Decoder{Nothing})(z::_Input) = _check_trained(dec, "calling a Decoder")

function idxs_predicted(dec::Decoder)
    _check_trained(dec, "idxs_predicted").predictor.idxs_predicted
end
