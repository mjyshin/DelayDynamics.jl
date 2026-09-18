## Missing-data ingestion ##

# `missing`/`NaN` standardization: every numeric routine downstream expects `AbstractFloat`,
# so a `missing`-eltype array is coalesced to `NaN` here, at the ingestion boundary (the
# `_to_colmajor`/`_targets_to_colmajor`/`_normalize_yt` methods in types.jl). Identity
# otherwise. Past this point nothing in the package ever sees `Missing` again — every
# submodule (DiffusionMaps, PaCMAPs, HeteroscedasticGPs, ...) is `Real`-only by contract
# and is free to error on its own terms if that contract is ever violated.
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

## NaN masking helpers ##
# Callers use these to keep `NaN` away from a submodule entirely (excluded before
# fitting/predicting), not to make a submodule tolerate it.

# `true` for each column of `X` (dims × samples) with no `NaN` entry.
_finite_cols(X::AbstractMatrix) = vec(.!any(isnan, X; dims = 1))

# Shared guard clause for a NaN-exclusion mask: throw if nothing survives, @warn if some
# (but not all) columns were dropped. Used by `_finite_pair_mask` below and by
# `_finite_columns` (encoding/fit.jl), so both take exactly one NaN scan per call.
function _validate_mask(keep::BitVector, n::Integer, label::AbstractString)
    n == 0 && throw(ArgumentError("$label has no columns to fit on"))
    count(keep) == 0 && throw(ArgumentError(
        "every column of $label has a NaN entry; nothing left to fit on"
    ))
    count(keep) < n && @warn "$(n - count(keep)) / $n columns of $label contain NaN; " *
          "excluding them from the fit." maxlog=10
    return keep
end

"""
    _finite_pair_mask(X, Y, label) -> BitVector

Column mask (`true` = keep) where neither `X` nor `Y` (both `dims × n`, same `n`) has a
NaN entry in that column. Shared by [`_drop_nan_pairs`](@ref). `label` names the pairs in
the thrown error/warning.
"""
function _finite_pair_mask(X::AbstractMatrix, Y::AbstractMatrix, label::AbstractString)
    _validate_mask(_finite_cols(X) .& _finite_cols(Y), size(X, 2), label)
end

"""
    _drop_nan_pairs(X, Y, label) -> (X′, Y′)

Drop columns where `X` or `Y` has any NaN entry, via [`_finite_pair_mask`](@ref) — excludes
incomplete training pairs before fitting a `GaussianProcess`.
"""
function _drop_nan_pairs(X::AbstractMatrix, Y::AbstractMatrix, label::AbstractString)
    keep = _finite_pair_mask(X, Y, label)
    return all(keep) ? (X, Y) : (X[:, keep], Y[:, keep])
end
