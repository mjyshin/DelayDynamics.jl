## Cross-type constructors for vector-of-vectors types ##
#
# TYPE PIRACY: these extend constructors from AbstractGPs (ColVecs, RowVecs)
# and DynamicalSystemsBase (StateSpaceSet) with argument types from the other
# package. Revisit if upstream packages add conflicting methods.

Base.Matrix(cv::ColVecs) = cv.X
Base.Matrix(rv::RowVecs) = rv.X

ColVecs(rv::RowVecs) = ColVecs(Matrix(rv.X'))
ColVecs(s::StateSpaceSet) = ColVecs(permutedims(Matrix(s)))

RowVecs(cv::ColVecs) = RowVecs(Matrix(cv.X'))
RowVecs(s::StateSpaceSet) = RowVecs(Matrix(s))

StateSpaceSet(rv::RowVecs) = StateSpaceSet(rv.X)
StateSpaceSet(cv::ColVecs) = StateSpaceSet(Matrix(cv.X'))


## Shared input type aliases ##

# Accepted multi-point input types — preferred forms suppress the ambiguity warning.
const _Input = Union{
    AbstractMatrix{<:Real},
    AbstractVector{<:AbstractVector},
    ColVecs,
    RowVecs,
    StateSpaceSet,
}

# Like `_Input` but also accepts a plain vector of scalar targets (1-D output).
const _Target = Union{_Input, AbstractVector{<:Real}}


## Input coercion helpers ##

# Converts any accepted input type to a (dims × samples) column-major AbstractMatrix.
function _to_colmajor(X::AbstractMatrix{<:Real})
    @warn "Passing a raw `AbstractMatrix` is ambiguous. " *
        "Use `ColVecs(X)` for column-major (dims × samples) or " *
        "`RowVecs(X)` / `StateSpaceSet(X)` for row-major (samples × dims) " *
        "to suppress this warning."
    return X
end
_to_colmajor(v::ColVecs) = v.X
_to_colmajor(v::RowVecs) = Matrix(ColVecs(v))
_to_colmajor(v::AbstractVector{<:AbstractVector}) = reduce(hcat, v)
_to_colmajor(v::StateSpaceSet) = Matrix(ColVecs(v))

# Like _to_colmajor but also accepts a plain vector of scalars (reshapes to 1×N).
_targets_to_colmajor(y::AbstractVector{<:Real}) = reshape(y, 1, length(y))
function _targets_to_colmajor(y::AbstractMatrix{<:Real})
    @warn "Passing a raw `AbstractMatrix` for y is ambiguous. " *
        "Use `ColVecs(y)` for column-major (dims × samples) or " *
        "`RowVecs(y)` / `StateSpaceSet(y)` for row-major (samples × dims) " *
        "to suppress this warning."
    return y
end
_targets_to_colmajor(y::_Input) = _to_colmajor(y)

# Normalise user-supplied time-overlay data to a (dims × times) column-major Matrix.
_normalize_yt(::Nothing, ::Type) = nothing
_normalize_yt(yt::ColVecs, F::Type) = Matrix{F}(yt.X)
_normalize_yt(yt::StateSpaceSet, F::Type) = Matrix{F}(ColVecs(yt).X)
_normalize_yt(yt::RowVecs, F::Type) = Matrix{F}(ColVecs(yt).X)
_normalize_yt(yt::AbstractVector{<:AbstractVector}, F::Type) = Matrix{F}(reduce(hcat, yt))
function _normalize_yt(yt::AbstractMatrix, F::Type)
    @warn "Passing a raw `AbstractMatrix` for yt is ambiguous. " *
        "Use `StateSpaceSet(yt)` (times × dims) or `ColVecs(yt)` (dims × times) " *
        "to suppress this warning."
    return Matrix{F}(yt)
end

# Align Y (dims×N) to Z (dims×n): warn if sizes differ, throw if Y shorter.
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


## StateSpaceSet arithmetic ##
# TYPE PIRACY on DynamicalSystemsBase.StateSpaceSet.

Base.diff(X::StateSpaceSet, n::Integer = 1) = X[(1 + n):end] - X[1:(end - n)]

Base.:+(X::StateSpaceSet, Y::StateSpaceSet) = StateSpaceSet(vec(X) .+ vec(Y))
Base.:-(X::StateSpaceSet, Y::StateSpaceSet) = StateSpaceSet(vec(X) .- vec(Y))
Base.:-(X::StateSpaceSet) = StateSpaceSet(.-vec(X))
Base.:*(a::Number, X::StateSpaceSet) = StateSpaceSet(a .* vec(X))
Base.:*(X::StateSpaceSet, a::Number) = StateSpaceSet(vec(X) .* a)
Base.:/(X::StateSpaceSet, a::Number) = StateSpaceSet(vec(X) ./ a)
Base.:\(a::Number, X::StateSpaceSet) = StateSpaceSet(a .\ vec(X))


## Lag-difference helpers ##
#
# Package-local n-lag difference for plain arrays (NOT a `Base.diff` extension —
# that would be type piracy on both `Base.diff` and `AbstractArray{<:Real}`, which
# risks invalidating unrelated compiled code that calls `Base.diff`).

_lagdiff(A::AbstractVector{<:Real}, n::Integer = 1) = A[(1 + n):end] .- A[1:(end - n)]
_lagdiff(A::AbstractArray{<:Real}, n::Integer = 1; dims::Integer) =
    selectdim(A, dims, (1 + n):size(A, dims)) .- selectdim(A, dims, 1:(size(A, dims) - n))


## Output-coupling group resolution ##
#
# Splits the two orthogonal notions the old `corr` kwarg conflated:
#   * `corr::MultiOutput`  — *how* outputs couple (the strategy/spec)
#   * `vars_corr`          — *which* variables couple (subset, or `nothing` = all)
# into the `(vars_indep, vars_corr, coupling)` triple used by the Propagator /
# Decoder constructors. The independent block is always fit with `Independent()`;
# the coupled block with the returned `coupling` spec.
#
# NOTE: this file is included after HeteroscedasticGPs (see DelayDynamics.jl) so
# the MultiOutput specs referenced below are already in scope.

"""
    _resolve_corr(all_vars, corr, vars_corr) -> (vars_indep, vars_corr, coupling)

Resolve which of `all_vars` are coupled. `corr` is `nothing` (unset), a `Bool`, or
a coupling strategy ([`Independent`](@ref)/[`DualPCA`](@ref)/[`ResidualPCA`](@ref));
`vars_corr` is either `nothing` (couple all variables) or an explicit subset of
indices. When `corr` is left unset (`nothing`), it defaults to `false` if
`vars_corr` is also unset, but to `true` if `vars_corr` is given explicitly —
going out of your way to name a coupled subset implies you want it coupled. If
the coupled set resolves to ≤1 variable it is moved to the independent block (a
single output cannot be coupled with itself), and the coupling degrades to
`Independent()`.
"""
function _resolve_corr(
        all_vars::Vector{Int},
        corr::Union{Nothing, Bool, MultiOutput},
        vars_corr::Union{Nothing, AbstractVector{Int}},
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

Fit a `ZScoreTransform` on `Y` (`dims × samples`, all rows) and return it alongside the
standardized data. Shared low-level primitive: used by `Embedding` to build its own
`std_data` stage, and by the propagator's `extend_phase` input-block fitting (see
`_extended_input` in `propagation/train.jl`) — each fits its own independent instance from
its own data, no state is shared between the two callers.
"""
function _fit_std(Y::AbstractMatrix{T}) where {T <: AbstractFloat}
    std = StatsBase.fit(ZScoreTransform, Y; dims = 2)
    return std, StatsBase.transform(std, Y)
end


## Target-space "warped GP" transform ##
#
# Independent of any Embedding: Decoder/Propagator can self-fit this directly from their
# own regression target `y`, so `Decoder(z, y; asinh=true)` / `Propagator(z, y; asinh=true)`
# work standalone. `asinh(zscore(y))` stabilizes variance and (unlike log/Box-Cox) is
# defined for zero/negative targets — necessary since DeltaMode targets are signed
# increments. See "Warped Gaussian Processes" (Snelson, Ghahramani & Rasmussen 2003) for the
# general idea of fitting a GP on a monotonically-warped target and inverting the warp on
# the way back out.

"""
    TargetTransform{T}

A self-contained, invertible `asinh(zscore(y))` transform for a GP regression target,
fit once at `Decoder`/`Propagator` training time. Wraps a `ZScoreTransform` fit on the
target's `vars` rows; `asinh` is applied on top (its mere presence on a
`TransformedDecoder`/`TransformedDataPropagator` implies the warp was used).
"""
struct TargetTransform{T <: AbstractFloat}
    std::ZScoreTransform{T, Vector{T}}
end

"""
    _fit_target_transform(Y, vars) -> TargetTransform

Fit a fresh `ZScoreTransform` on `Y[vars, :]` — the same recipe `_fit_std` uses for the
embedding's own `std_data`, just applied to a GP's regression target instead.
"""
_fit_target_transform(Y::AbstractMatrix, vars::Vector{Int}) =
    TargetTransform(StatsBase.fit(ZScoreTransform, Y[vars, :]; dims = 2))

"""
    _apply_target_transform(tr, Y, vars) -> Yt

Return a copy of `Y` with `asinh(zscore(y))` applied to the `vars` rows; other rows are
passed through unchanged.
"""
function _apply_target_transform(tr::TargetTransform, Y::AbstractMatrix, vars::Vector{Int})
    Yt = copy(Y)
    Yt[vars, :] .= asinh.(StatsBase.transform(tr.std, Y[vars, :]))
    return Yt
end

"""
    _inverse_sample(tr, ζ, idx = eachindex(tr.std.mean))

Exact inverse of `_apply_target_transform`'s warp for an already-sampled value `ζ`
(vector or matrix): `sinh` then destandardize. `idx` gives the positions, within the
`vars` the transform was originally fit on, that the rows/entries of `ζ` correspond to —
needed because callers may query only a subset of a decoder's/propagator's output
variables. Deterministic map — sampling commutes with it exactly, so this is applied
to a single drawn sample, never to a distribution's moments.
"""
_inverse_sample(tr::TargetTransform, ζ, idx = eachindex(tr.std.mean)) =
    sinh.(ζ) .* tr.std.scale[idx] .+ tr.std.mean[idx]
