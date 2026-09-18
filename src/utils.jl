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

## Missing-data ingestion ##

# `missing`/`NaN` standardization: every numeric routine downstream expects `AbstractFloat`,
# so a `missing`-eltype array is coalesced to `NaN` here, at the ingestion boundary (the
# `_to_colmajor`/`_targets_to_colmajor`/`_normalize_yt` methods below). Identity otherwise.
_coalesce_nan(X::AbstractArray) = X
function _coalesce_nan(X::AbstractArray{>:Missing})
    T = nonmissingtype(eltype(X))
    T <: AbstractFloat || throw(ArgumentError(
        "cannot represent a `missing` entry as `NaN` for element type $T (only " *
        "AbstractFloat types support NaN); convert to a float type first, e.g. " *
        "`Float64.(X)`, before ingestion."
    ))
    return coalesce.(X, T(NaN))
end

## Shared input type aliases ##

# Accepted multi-point input types. Preferred forms skip the ambiguity warning below.
# `Missing`-union eltypes are accepted here (e.g. `Matrix(df)` from a `DataFrame` with
# gaps) and coalesced to `NaN` by `_coalesce_nan` inside the coercion helpers below.
const _Input = Union{
    AbstractMatrix{<:Union{Missing, Real}},
    AbstractVector{<:AbstractVector},
    ColVecs,
    RowVecs,
    StateSpaceSet
}

# `_Input`, or a plain target vector
const _Target = Union{_Input, AbstractVector{<:Union{Missing, Real}}}

## Input coercion helpers ##

# Converts any accepted input type to a (dims × samples) column-major AbstractMatrix.
function _to_colmajor(X::AbstractMatrix{<:Union{Missing, Real}})
    @warn "Passing a raw `AbstractMatrix` is ambiguous. " *
          "Use `ColVecs(X)` for column-major (dims × samples) or " *
          "`RowVecs(X)` / `StateSpaceSet(X)` for row-major (samples × dims) " *
          "to suppress this warning."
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
    @warn "Passing a raw `AbstractMatrix` is ambiguous. " *
          "Use `ColVecs(X)` for column-major (dims × samples) or " *
          "`RowVecs(X)` / `StateSpaceSet(X)` for row-major (samples × dims) " *
          "to suppress this warning."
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

## NaN masking helpers ##

# `true` for each column of `X` (dims × samples) with no `NaN` entry.
_finite_cols(X::AbstractMatrix) = vec(.!any(isnan, X; dims = 1))

"""
    _finite_pair_mask(X, Y, label) -> BitVector

Column mask (`true` = keep) where neither `X` nor `Y` (both `dims × n`, same `n`) has a
NaN entry in that column. Shared by [`_drop_nan_pairs`](@ref), `_finite_columns`
(encoding/fit.jl, self-paired), and `Decoder`'s fit (decoding/fit.jl), which derives its
mask from a row subset of `Y` but applies it elsewhere. `label` names the pairs in the
thrown error/warning.
"""
function _finite_pair_mask(X::AbstractMatrix, Y::AbstractMatrix, label::AbstractString)
    n = size(X, 2)
    n == 0 && throw(ArgumentError("$label has no columns to fit on"))
    keep = _finite_cols(X) .& _finite_cols(Y)
    count(keep) == 0 && throw(ArgumentError(
        "every column of $label has a NaN entry; nothing left to fit on"
    ))
    count(keep) < n && @warn "$(n - count(keep)) / $n columns of $label contain NaN; " *
          "excluding them from the fit." maxlog=10
    return keep
end

"""
    _drop_nan_pairs(X, Y, label) -> (X′, Y′)

Drop columns where `X` or `Y` has any NaN entry, via [`_finite_pair_mask`](@ref) — excludes
incomplete training pairs before fitting a `GaussianProcess`.
"""
function _drop_nan_pairs(X::AbstractMatrix, Y::AbstractMatrix, label::AbstractString)
    keep = _finite_pair_mask(X, Y, label)
    return X[:, keep], Y[:, keep]
end

## StateSpaceSet arithmetic and broadcasting ##
# Type piracy on DynamicalSystemsBase.StateSpaceSet.

Base.diff(X::StateSpaceSet, n::Integer = 1) = X[(1 + n):end] - X[1:(end - n)]

Base.:+(X::StateSpaceSet, Y::StateSpaceSet) = StateSpaceSet(vec(X) .+ vec(Y))
Base.:-(X::StateSpaceSet, Y::StateSpaceSet) = StateSpaceSet(vec(X) .- vec(Y))
Base.:-(X::StateSpaceSet) = StateSpaceSet(.-vec(X))
Base.:*(a::Number, X::StateSpaceSet) = StateSpaceSet(a .* vec(X))
Base.:*(X::StateSpaceSet, a::Number) = StateSpaceSet(vec(X) .* a)
Base.:/(X::StateSpaceSet, a::Number) = StateSpaceSet(vec(X) ./ a)
Base.:\(a::Number, X::StateSpaceSet) = StateSpaceSet(a .\ vec(X))

# StateSpaceSet's default broadcast style applies `f` to each point (e.g. an SVector),
# not each scalar, so `log.(X)` fails. This style makes broadcasting act elementwise on
# the underlying Matrix instead.
struct StateSpaceSetStyle <: Broadcast.BroadcastStyle end
Base.BroadcastStyle(::Type{<:StateSpaceSet}) = StateSpaceSetStyle()
Base.BroadcastStyle(s::StateSpaceSetStyle, ::Broadcast.AbstractArrayStyle) = s

_unwrap_ssset(x::StateSpaceSet) = Matrix(x)
function _unwrap_ssset(bc::Broadcast.Broadcasted)
    Broadcast.broadcasted(bc.f, map(_unwrap_ssset, bc.args)...)
end
_unwrap_ssset(x) = x

function Base.copy(bc::Broadcast.Broadcasted{StateSpaceSetStyle})
    StateSpaceSet(copy(_unwrap_ssset(bc)))
end

## Lag-difference helpers ##
# Package-local n-lag difference for plain arrays — not a `Base.diff` extension, since
# that would be piracy on `AbstractArray` itself.

_lagdiff(A::AbstractVector{<:Real}, n::Integer = 1) = A[(1 + n):end] .- A[1:(end - n)]
function _lagdiff(A::AbstractArray{<:Real}, n::Integer = 1; dims::Integer)
    selectdim(A, dims, (1 + n):size(A, dims)) .- selectdim(A, dims, 1:(size(A, dims) - n))
end

## Output-coupling group resolution ##
# NOTE: loads after HeteroscedasticGPs (see DelayDynamics.jl) — the MultiOutput specs
# below need to already be in scope.

"""
    _resolve_corr(all_vars, corr, vars_corr) -> (vars_indep, vars_corr, coupling)

Resolve which of `all_vars` are coupled. `corr` is `nothing`, a `Bool`, or a coupling
strategy ([`Independent`](@ref)/[`DualPCA`](@ref)/[`ResidualPCA`](@ref)). `vars_corr` is
`nothing` (couple all variables) or an explicit subset.

`corr === nothing` resolves to `true` if `vars_corr` is given, else `false`. A coupled
set of ≤1 variable falls back to `Independent()`.
"""
function _resolve_corr(
        all_vars::Vector{Int},
        corr::Union{Nothing, Bool, MultiOutput},
        vars_corr::Union{Nothing, AbstractVector{Int}}
)
    corr === nothing && (corr = vars_corr !== nothing)
    corr_mo = _as_multioutput(corr)
    corr_mo isa Independent && return (all_vars, Int[], Independent())
    if vars_corr === nothing
        length(all_vars) <= 1 && return (all_vars, Int[], Independent())
        return (Int[], all_vars, corr_mo)
    end
    cv = sort(unique(filter(∈(all_vars), collect(Int, vars_corr))))
    length(cv) <= 1 && return (all_vars, Int[], Independent())
    return (sort(setdiff(all_vars, cv)), cv, corr_mo)
end

## Plain z-score fitting ##

"""
    _fit_std(Y) -> (std, Y_std)

Fit a `ZScoreTransform` on `Y` (`dims × samples`). The only place this package ever fits
one — a narrower view comes from slicing an existing fit ([`_slice_std`](@ref)), never
from fitting again.

!!! warning
    A row with `NaN` entries has its mean/scale estimated from that row's finite entries
    only, not the whole row — one `NaN` does not poison the other rows' statistics.
"""
function _fit_std(Y::AbstractMatrix{T}) where {T <: AbstractFloat}
    if any(isnan, Y)
        d = size(Y, 1)
        μ = Vector{T}(undef, d)
        σ = Vector{T}(undef, d)
        for i in 1:d
            row = filter(!isnan, view(Y, i, :))
            length(row) >= 2 || throw(ArgumentError(
                "row $i of $d has fewer than 2 finite entries; cannot fit a z-score on it"
            ))
            μ[i] = mean(row)
            σ[i] = std(row)
        end
        std_t = ZScoreTransform(d, 2, μ, σ)
        return std_t, StatsBase.transform(std_t, Y)
    end
    std_t = StatsBase.fit(ZScoreTransform, Y; dims = 2)
    return std_t, StatsBase.transform(std_t, Y)
end

"""
    _slice_std(std, vars) -> ZScoreTransform

Restrict an already-fit `std` to rows `vars`. Since `ZScoreTransform` stats are
per-row-independent, this gives the same numbers as fitting fresh on `Y[vars, :]`, for
the cost of a slice instead of a second pass.
"""
function _slice_std(std::ZScoreTransform{T}, vars::Vector{Int}) where {T}
    ZScoreTransform(length(vars), std.dims, std.mean[vars], std.scale[vars])
end

## Target-space "warped GP" transform ##

"""
    _asinh_target(Y, asinh) -> (Yt, std)

Fit and apply the `asinh=true` target transform: `asinh(zscore(y))`. `asinh=false` is a
no-op. Unlike log/Box-Cox, `asinh` is defined for zero/negative values too, needed since
`DeltaMode` targets are signed increments — see [1].

Fits `std` on all rows of `Y`, not just the caller's rows — cheap, and lets
`extend_phase` reuse it for its full-width input block.

[1] - Snelson, Ghahramani & Rasmussen. "Warped Gaussian Processes". NeurIPS, 2003.
"""
function _asinh_target(Y::AbstractMatrix, asinh::Bool)
    asinh || return Y, nothing
    std, Y_std = _fit_std(Y)
    Y_std .= Base.asinh.(Y_std)   # `Base.` needed: the `asinh` kwarg shadows the function here
    return Y_std, std
end

"""
    _apply_target_transform(std, Y, vars) -> Yt

Re-apply an already-fit `std` to `Y`: `vars` rows get `asinh(zscore(·))`, other rows
pass through unchanged. Unlike [`_asinh_target`](@ref), never fits.
"""
function _apply_target_transform(std::ZScoreTransform, Y::AbstractMatrix, vars::Vector{Int})
    Yt = copy(Y)
    Yt[vars, :] .= asinh.(StatsBase.transform(std, Y[vars, :]))
    return Yt
end

"""
    _inverse_sample(std, ζ, idx = eachindex(std.mean))

Exact inverse of the `asinh(zscore(·))` warp for a sampled value `ζ`: `sinh`, then
destandardize. `idx` selects which of `std`'s rows `ζ` corresponds to.
"""
function _inverse_sample(std::ZScoreTransform, ζ, idx = eachindex(std.mean))
    sinh.(ζ) .* std.scale[idx] .+ std.mean[idx]
end
