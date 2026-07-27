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
    StateSpaceSet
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

# `dimension` (from StateSpaceSets, re-exported) already has methods for
# `AbstractStateSpaceSet`/`AbstractVector{<:Real}`. These fill in the rest of `_Input`.
# This is TYPE PIRACY, for the same reason as the cross-type constructors above: neither
# `dimension` nor `ColVecs`/`RowVecs`/`AbstractMatrix`/`AbstractVector{<:AbstractVector}`
# are ours.
# `ColVecs`/`RowVecs` are themselves `AbstractVector{<:AbstractVector}`. Their own
# methods below are picked over the generic one by ordinary dispatch specificity.
dimension(v::ColVecs) = size(v.X, 1)
dimension(v::RowVecs) = size(v.X, 2)
dimension(v::AbstractVector{<:AbstractVector}) = length(first(v))
function dimension(X::AbstractMatrix{<:Real})
    @warn "Passing a raw `AbstractMatrix` is ambiguous. " *
          "Use `ColVecs(X)` for column-major (dims × samples) or " *
          "`RowVecs(X)` / `StateSpaceSet(X)` for row-major (samples × dims) " *
          "to suppress this warning."
    return size(X, 1)
end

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

## StateSpaceSet broadcasting ##
# TYPE PIRACY on DynamicalSystemsBase.StateSpaceSet.
#
# StateSpaceSet <: AbstractVector{V} inherits the default array broadcast style. Under
# this style, `f.(X)` applies `f` directly to each point `V` (e.g. an SVector), not to
# each scalar entry. So e.g. `log.(X)` fails, since `log(::SVector)` has no method. Give
# StateSpaceSet its own style instead, so broadcasting operates elementwise on the
# underlying `Matrix`, then repackages the result as a `StateSpaceSet`. This rewrites the
# whole (possibly fused) broadcast tree, not just its top node. That is what lets this
# handle chained/mixed expressions like `log.(X) .+ 1` in one pass.

struct StateSpaceSetStyle <: Broadcast.BroadcastStyle end
Base.BroadcastStyle(::Type{<:StateSpaceSet}) = StateSpaceSetStyle()
Base.BroadcastStyle(s::StateSpaceSetStyle, ::Broadcast.AbstractArrayStyle) = s

_unwrap_ssset(x::StateSpaceSet) = Matrix(x)
_unwrap_ssset(bc::Broadcast.Broadcasted) = Broadcast.broadcasted(bc.f, map(_unwrap_ssset, bc.args)...)
_unwrap_ssset(x) = x

Base.copy(bc::Broadcast.Broadcasted{StateSpaceSetStyle}) = StateSpaceSet(copy(_unwrap_ssset(bc)))

## Lag-difference helpers ##
#
# Package-local n-lag difference for plain arrays. This is NOT a `Base.diff` extension.
# That would be type piracy on both `Base.diff` and `AbstractArray{<:Real}`, which risks
# invalidating unrelated compiled code that calls `Base.diff`.

_lagdiff(A::AbstractVector{<:Real}, n::Integer = 1) = A[(1 + n):end] .- A[1:(end - n)]
function _lagdiff(A::AbstractArray{<:Real}, n::Integer = 1; dims::Integer)
    selectdim(A, dims, (1 + n):size(A, dims)) .- selectdim(A, dims, 1:(size(A, dims) - n))
end

## Output-coupling group resolution ##
#
# Splits the two orthogonal notions the old `corr` kwarg conflated:
#   * `corr::MultiOutput`  — *how* outputs couple (the strategy/spec)
#   * `vars_corr`          — *which* variables couple (subset, or `nothing` = all)
# into the `(vars_indep, vars_corr, coupling)` triple used by the Propagator /
# Decoder constructors. The independent block is always fit with `Independent()`.
# The coupled block is fit with the returned `coupling` spec.
#
# NOTE: this file is included after HeteroscedasticGPs (see DelayDynamics.jl). This
# ensures the MultiOutput specs referenced below are already in scope.

"""
    _resolve_corr(all_vars, corr, vars_corr) -> (vars_indep, vars_corr, coupling)

Resolve which of `all_vars` are coupled. `corr` is `nothing` (unset), a `Bool`, or
a coupling strategy ([`Independent`](@ref)/[`DualPCA`](@ref)/[`ResidualPCA`](@ref)).
`vars_corr` is either `nothing` (couple all variables) or an explicit subset of
indices.

When `corr` is left unset (`nothing`), it defaults to `false` if `vars_corr` is
also unset. It defaults to `true` if `vars_corr` is given explicitly — naming a
coupled subset implies you want it coupled.

If the coupled set resolves to ≤1 variable, it is moved to the independent block
(a single output cannot be coupled with itself). The coupling then degrades to
`Independent()`.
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

Fit a `ZScoreTransform` on `Y` (`dims × samples`, all rows). Return it alongside the
standardized data. This is the one place any `ZScoreTransform` in this package is ever
fit. `Embedding` (its `std_data` stage), `Decoder`/`Propagator`'s `asinh=true` target
transform, and `Propagator`'s `extend_phase=true` input-block transform all go through
this. Every narrower view (a subset of rows) is obtained by *slicing* an already-fit
`std` via [`_slice_std`](@ref), never by fitting again.
"""
function _fit_std(Y::AbstractMatrix{T}) where {T <: AbstractFloat}
    std = StatsBase.fit(ZScoreTransform, Y; dims = 2)
    return std, StatsBase.transform(std, Y)
end

"""
    _slice_std(std, vars) -> ZScoreTransform

Restrict an already-fit `std` to the rows `vars`. `mean`/`scale` are computed
per-row-independently by `StatsBase.fit(ZScoreTransform, ...)`. So this gives numbers
identical to fitting fresh on `Y[vars, :]` directly, at the cost of an array slice
instead of a second pass over the data. This is how a `Propagator`'s `extend_phase`
input-block `std` (fit on all `Di` rows) and its `asinh` target-transform `std` (needed
only on `vars` rows) end up being *the same fit*, never two.
"""
function _slice_std(std::ZScoreTransform{T}, vars::Vector{Int}) where {T}
    ZScoreTransform(length(vars), std.dims, std.mean[vars], std.scale[vars])
end

## Target-space "warped GP" transform ##
#
# Independent of any Embedding: Decoder/Propagator can self-fit this directly from their
# own regression target `y`. This lets `Decoder(z, y; asinh=true)` / `Propagator(z, y;
# asinh=true)` work standalone. `asinh(zscore(y))` stabilizes variance. Unlike log/Box-Cox,
# it is also defined for zero/negative targets — necessary since DeltaMode targets are
# signed increments. See "Warped Gaussian Processes" (Snelson, Ghahramani & Rasmussen
# 2003) for the general idea: fit a GP on a monotonically-warped target, then invert the
# warp on the way back out.
#
# There is deliberately no wrapper type here (no more `TargetTransform`). A bare
# `ZScoreTransform`, stored under the field name `.std` on `TransformedDataPropagator`/
# `TransformedDecoder`/`TransformedFiniteDecoder`, carries everything needed to invert a
# sample. Its mere presence on one of those types already signals "asinh was used."

"""
    _asinh_target(Y, asinh) -> (Yt, std)

The recipe behind every `asinh=true` target transform. `Decoder` and `Propagator` (plain
or `extend_phase`) all call this. `asinh=false` is a no-op (`Yt === Y`, `std = nothing`).

Otherwise, this fits `std` on *all* rows of `Y` via [`_fit_std`](@ref) — not just the
rows a particular caller cares about. This is cheap, and it lets `extend_phase` reuse
this same `std` for its full-`Di`-row input block. It then returns the fully
`asinh`-warped `Yt`.

Downstream GP-fitting code only ever reads the rows it was told to
(`vars_indep`/`vars_corr` ⊆ the caller's own `vars`). So warping extra rows nobody reads
is harmless. Callers that need a `TargetTransform`-shaped result for inversion
book-keeping slice `std` themselves via [`_slice_std`](@ref) — `std` here is always
full-width, unsliced.
"""
function _asinh_target(Y::AbstractMatrix, asinh::Bool)
    asinh || return Y, nothing
    std, Y_std = _fit_std(Y)
    Y_std .= Base.asinh.(Y_std)   # `Base.` needed: the `asinh` kwarg shadows the function here
    return Y_std, std
end

"""
    _apply_target_transform(std, Y, vars) -> Yt

Re-apply an *already-fit* `std` (typically [`_slice_std`](@ref)'d to `vars`) to a `Y`
that may have more rows than `std` has statistics for. `vars` rows get
`asinh(zscore(·))`. Other rows pass through raw. Unlike [`_asinh_target`](@ref), which
fits, this never fits. Its only use is `_forward_y` in `propagation/predict.jl`,
re-warping a freshly-observed rollout `y` against the transform a
`TransformedDataPropagator` was fit with.
"""
function _apply_target_transform(std::ZScoreTransform, Y::AbstractMatrix, vars::Vector{Int})
    Yt = copy(Y)
    Yt[vars, :] .= asinh.(StatsBase.transform(std, Y[vars, :]))
    return Yt
end

"""
    _inverse_sample(std, ζ, idx = eachindex(std.mean))

Exact inverse of the `asinh(zscore(·))` warp for an already-sampled value `ζ` (vector or
matrix): apply `sinh`, then destandardize. `idx` gives the positions, within the `vars`
`std` was fit/sliced to, that the rows/entries of `ζ` correspond to. This is needed
because callers may query only a subset of a decoder's/propagator's output variables.
This is a deterministic map, and sampling commutes with it exactly. So it is applied to
a single drawn sample, never to a distribution's moments.
"""
function _inverse_sample(std::ZScoreTransform, ζ, idx = eachindex(std.mean))
    sinh.(ζ) .* std.scale[idx] .+ std.mean[idx]
end
