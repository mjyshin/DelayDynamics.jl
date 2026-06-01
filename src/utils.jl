#=======================================================#
#= Cross-type constructors for vector-of-vectors types =#
#=======================================================#
#
# TYPE PIRACY: these extend constructors from AbstractGPs (ColVecs, RowVecs)
# and DynamicalSystemsBase (StateSpaceSet) with argument types from the other
# package. Revisit if upstream packages add conflicting methods.

Base.Matrix(cv::ColVecs) = cv.X
Base.Matrix(rv::RowVecs) = rv.X

ColVecs(rv::RowVecs)      = ColVecs(Matrix(rv.X'))
ColVecs(s::StateSpaceSet) = ColVecs(permutedims(Matrix(s)))

RowVecs(cv::ColVecs)      = RowVecs(Matrix(cv.X'))
RowVecs(s::StateSpaceSet) = RowVecs(Matrix(s))

StateSpaceSet(rv::RowVecs) = StateSpaceSet(rv.X)
StateSpaceSet(cv::ColVecs) = StateSpaceSet(Matrix(cv.X'))


#==============================#
#= Shared input type aliases  =#
#==============================#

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


#==============================#
#= Input coercion helpers     =#
#==============================#

# Converts any accepted input type to a (dims × samples) column-major AbstractMatrix.
function _to_colmajor(X::AbstractMatrix{<:Real})
    @warn "Passing a raw `AbstractMatrix` is ambiguous. " *
          "Use `ColVecs(X)` for column-major (dims × samples) or " *
          "`RowVecs(X)` / `StateSpaceSet(X)` for row-major (samples × dims) " *
          "to suppress this warning."
    return X
end
_to_colmajor(v::ColVecs)                          = v.X
_to_colmajor(v::RowVecs)                          = Matrix(ColVecs(v))
_to_colmajor(v::AbstractVector{<:AbstractVector}) = reduce(hcat, v)
_to_colmajor(v::StateSpaceSet)                    = Matrix(ColVecs(v))

# Like _to_colmajor but also accepts a plain vector of scalars (reshapes to 1×N).
_targets_to_colmajor(y::AbstractVector{<:Real})  = reshape(y, 1, length(y))
function _targets_to_colmajor(Y::AbstractMatrix{<:Real})
    @warn "Passing a raw `AbstractMatrix` for Y is ambiguous. " *
          "Use `ColVecs(Y)` for column-major (dims × samples) or " *
          "`RowVecs(Y)` / `StateSpaceSet(Y)` for row-major (samples × dims) " *
          "to suppress this warning."
    return Y
end
_targets_to_colmajor(Y::_Input) = _to_colmajor(Y)

# Normalise user-supplied time-overlay data to a (dims × times) column-major Matrix.
_normalize_yt(::Nothing,                            ::Type)  = nothing
_normalize_yt(yt::ColVecs,                          F::Type) = Matrix{F}(yt.X)
_normalize_yt(yt::StateSpaceSet,                    F::Type) = Matrix{F}(ColVecs(yt).X)
_normalize_yt(yt::RowVecs,                          F::Type) = Matrix{F}(ColVecs(yt).X)
_normalize_yt(yt::AbstractVector{<:AbstractVector}, F::Type) = Matrix{F}(reduce(hcat, yt))
function _normalize_yt(yt::AbstractMatrix, F::Type)
    @warn "Passing a raw `AbstractMatrix` for yt is ambiguous. " *
          "Use `StateSpaceSet(yt)` (times × dims) or `ColVecs(yt)` (dims × times) " *
          "to suppress this warning."
    return Matrix{F}(yt)
end

# Align Ymat (dims×N) to Zmat (dims×N): warn if sizes differ, throw if Y shorter.
function _align_yz(Zmat::AbstractMatrix, Ymat::AbstractMatrix)
    n_z = size(Zmat, 2)
    n_y = size(Ymat, 2)
    n_y == n_z && return Ymat
    n_y < n_z  && throw(DimensionMismatch(
        "Y has $n_y samples but Z has $n_z; need at least as many Y samples as phase points"
    ))
    @warn "Y has $n_y samples but Z has $n_z; using the last $n_z Y samples."
    return Ymat[:, end - n_z + 1 : end]
end


#==============================#
#= StateSpaceSet arithmetic   =#
#==============================#
# TYPE PIRACY on DynamicalSystemsBase.StateSpaceSet.

Base.diff(X::StateSpaceSet, n::Integer=1)   = X[1+n:end] - X[1:end-n]

Base.:+(X::StateSpaceSet, Y::StateSpaceSet) = StateSpaceSet(vec(X) .+ vec(Y))
Base.:-(X::StateSpaceSet, Y::StateSpaceSet) = StateSpaceSet(vec(X) .- vec(Y))
Base.:-(X::StateSpaceSet)                   = StateSpaceSet(.-vec(X))
Base.:*(a::Number, X::StateSpaceSet)        = StateSpaceSet(a .* vec(X))
Base.:*(X::StateSpaceSet, a::Number)        = StateSpaceSet(vec(X) .* a)
Base.:/(X::StateSpaceSet, a::Number)        = StateSpaceSet(vec(X) ./ a)
Base.:\(a::Number, X::StateSpaceSet)        = StateSpaceSet(a .\ vec(X))


#==============================#
#= Lag-difference overloads   =#
#==============================#
# Extend Base.diff with an n-lag variant for plain arrays.

Base.diff(A::AbstractVector{<:Real}, n::Integer=1) = A[1+n:end] .- A[1:end-n]
Base.diff(A::AbstractArray{<:Real}, n::Integer=1; dims::Integer) =
    selectdim(A, dims, 1+n:size(A, dims)) .- selectdim(A, dims, 1:size(A, dims)-n)
