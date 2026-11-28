## Cross-type constructors for vector-of-vectors types ##
# Type piracy: cross-package constructors (AbstractGPs' ColVecs/RowVecs,
# DynamicalSystemsBase's StateSpaceSet).

Base.Matrix(cv::ColVecs) = cv.X
Base.Matrix(rv::RowVecs) = rv.X

ColVecs(rv::RowVecs) = ColVecs(Matrix(rv.X'))
ColVecs(s::StateSpaceSet) = ColVecs(permutedims(Matrix(s)))

RowVecs(cv::ColVecs) = RowVecs(Matrix(cv.X'))
RowVecs(s::StateSpaceSet) = RowVecs(Matrix(s))

StateSpaceSet(rv::RowVecs) = StateSpaceSet(rv.X)
StateSpaceSet(cv::ColVecs) = StateSpaceSet(Matrix(cv.X'))

## Shared input type aliases ##

# Accepted multi-point input types. Preferred forms skip the ambiguity warning below.
# `Missing`-union eltypes are accepted here (e.g. `Matrix(df)` from a `DataFrame` with
# gaps) and coalesced to `NaN` by `_coalesce_nan` (missing.jl) inside the coercion
# helpers below — every function past this file's boundary only ever sees `Real`.
const _Input = Union{
    AbstractMatrix{<:Union{Missing, Real}},
    AbstractVector{<:AbstractVector},
    ColVecs,
    RowVecs,
    StateSpaceSet
}

# `_Input`, or a plain target vector
const _Target = Union{_Input, AbstractVector{<:Union{Missing, Real}}}

# Row selectors in keywords (`reduce_delay`, `propagate`, `correlate`, ...). `Int`, not `Integer`, so a
# `Bool` never reads as a row.
const _Rows = Union{Int, AbstractVector{Int}}

# `d`/`τ`: an `Int`, one per row, or `rows => k` pairs (parsed by `_parse_delay`)
const _Delay = Union{Int, AbstractVector, Pair}

## Input coercion helpers ##

# Shared by every `AbstractMatrix{<:Union{Missing,Real}}` method below whose row/column
# convention is ambiguous (dims × samples vs. samples × dims).
function _warn_ambiguous_matrix(for_what::AbstractString = "")
    @warn "Passing a raw `AbstractMatrix`$(for_what) is ambiguous. " *
          "Use `ColVecs(X)` for column-major (dims × samples) or " *
          "`RowVecs(X)` / `StateSpaceSet(X)` for row-major (samples × dims) " *
          "to suppress this warning."
end

# Converts any accepted input type to a (dims × samples) column-major AbstractMatrix.
function _to_colmajor(X::AbstractMatrix{<:Union{Missing, Real}})
    _warn_ambiguous_matrix()
    return _coalesce_nan(X)
end
_to_colmajor(v::ColVecs) = _coalesce_nan(v.X)
_to_colmajor(v::RowVecs) = _coalesce_nan(Matrix(ColVecs(v)))
_to_colmajor(v::AbstractVector{<:AbstractVector}) = _coalesce_nan(reduce(hcat, v))
_to_colmajor(v::StateSpaceSet) = Matrix(ColVecs(v))

# Type piracy: extends `dimension` (from StateSpaceSets) to the rest of `_Input`.
dimension(v::ColVecs) = size(v.X, 1)
dimension(v::RowVecs) = size(v.X, 2)
dimension(v::AbstractVector{<:AbstractVector}) = length(first(v))
function dimension(X::AbstractMatrix{<:Union{Missing, Real}})
    _warn_ambiguous_matrix()
    return size(X, 1)
end

# Like _to_colmajor but also accepts a plain vector of scalars (reshapes to 1×N).
function _targets_to_colmajor(y::AbstractVector{<:Union{Missing, Real}})
    _coalesce_nan(reshape(y, 1, length(y)))
end
function _targets_to_colmajor(y::AbstractMatrix{<:Union{Missing, Real}})
    @warn "Passing a raw `AbstractMatrix` for y is ambiguous. " *
          "Use `ColVecs(y)` for column-major (dims × samples) or " *
          "`RowVecs(y)` / `StateSpaceSet(y)` for row-major (samples × dims) " *
          "to suppress this warning."
    return _coalesce_nan(y)
end
_targets_to_colmajor(y::_Input) = _to_colmajor(y)

# Normalise user-supplied time-overlay data to a (dims × times) column-major Matrix.
_normalize_yt(::Nothing, ::Type) = nothing
_normalize_yt(yt::ColVecs, F::Type) = Matrix{F}(_coalesce_nan(yt.X))
_normalize_yt(yt::StateSpaceSet, F::Type) = Matrix{F}(ColVecs(yt).X)
_normalize_yt(yt::RowVecs, F::Type) = Matrix{F}(_coalesce_nan(ColVecs(yt).X))
function _normalize_yt(yt::AbstractVector{<:AbstractVector}, F::Type)
    Matrix{F}(_coalesce_nan(reduce(hcat, yt)))
end
function _normalize_yt(yt::AbstractMatrix, F::Type)
    @warn "Passing a raw `AbstractMatrix` for yt is ambiguous. " *
          "Use `StateSpaceSet(yt)` (times × dims) or `ColVecs(yt)` (dims × times) " *
          "to suppress this warning."
    return Matrix{F}(_coalesce_nan(yt))
end

"""
    _align_yz(Z, Y) -> Y

Align `Y` (`dims × N`) to `Z` (`dims × n`).

!!! warning
    If `N > n`, this drops `Y`'s first `N - n` columns and warns. If `N < n`,
    it throws.
"""
function _align_yz(Z::AbstractMatrix, Y::AbstractMatrix)
    n = size(Z, 2)   # post-embedding phase count
    N = size(Y, 2)   # raw data sample count
    N == n && return Y
    N < n && throw(
        DimensionMismatch(
        "y has $N samples but z has $n; need at least as many y samples as phase points"
    )
    )
    @warn "y has $N samples but z has $n; using the last $n y samples."
    return Y[:, (end - n + 1):end]
end
