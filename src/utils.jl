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


## Lag-difference overloads ##
# Extend Base.diff with an n-lag variant for plain arrays.

Base.diff(A::AbstractVector{<:Real}, n::Integer = 1) = A[(1 + n):end] .- A[1:(end - n)]
Base.diff(A::AbstractArray{<:Real}, n::Integer = 1; dims::Integer) =
    selectdim(A, dims, (1 + n):size(A, dims)) .- selectdim(A, dims, 1:(size(A, dims) - n))


## Corr group resolution ##

# Resolve `corr` kwarg → (vars_indep, vars_corr, corr_strategy).
# `corr` may be false (all indep), true/:dual/:residual (all corr, using that
# strategy), or a vector of variable indices (that subset is corr, via :dual;
# the rest indep). If the corr set resolves to ≤1 variable, it is silently
# moved to indep (a single output can't be "correlated" with itself).
function _resolve_corr(
        all_vars::Vector{Int},
        corr::Union{Bool, Symbol, AbstractVector{Int}},
    )
    if corr === false
        return all_vars, Int[], false
    elseif corr === true || corr === :dual || corr === :residual
        strategy = corr === :residual ? :residual : :dual
        length(all_vars) <= 1 && return all_vars, Int[], false
        return Int[], all_vars, strategy
    elseif corr isa AbstractVector{Int}
        corr_v = sort(unique(corr))
        corr_v = filter(v -> v ∈ all_vars, corr_v)
        length(corr_v) <= 1 && return all_vars, Int[], false
        indep_v = sort(setdiff(all_vars, corr_v))
        return indep_v, corr_v, :dual
    else
        throw(ArgumentError(
            "Invalid corr: $corr. Valid: false, true, :dual, :residual, or a vector of ≥2 variable indices."))
    end
end
