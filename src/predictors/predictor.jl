#==============================#
#= Predictor: ensemble of GPs =#
#==============================#

"""
    Predictor{T<:AbstractFloat, P, D, K, G<:GaussianProcess{T, P}}

Ensemble of GPs arranged as a `(D × K)` matrix: `D` output variables (rows),
`K` time-step lags (columns). Element type `G` is the concrete GP type.

# Type parameters
- `T`: floating-point precision shared by every GP
- `P`: input (phase) dimension of every GP
- `D`: number of output variables (rows of `models`)
- `K`: number of time-step lags (columns of `models`)
- `G`: concrete GP element type
"""
struct Predictor{T<:AbstractFloat, P, D, K, G<:GaussianProcess{T, P}}
    models::Matrix{G}        # (D × K)

    function Predictor{T, P, D, K, G}(models::Matrix{G}) where {T, P, D, K, G<:GaussianProcess{T, P}}
        size(models) == (D, K) || throw(DimensionMismatch(
            "models has size $(size(models)) but Predictor declared (D, K) = ($D, $K)"
        ))
        new{T, P, D, K, G}(models)
    end
end

# Infer all parameters from a 2D matrix of GPs.
function Predictor(models::AbstractMatrix{G}) where {T, P, G<:GaussianProcess{T, P}}
    D, K = size(models)
    return Predictor{T, P, D, K, G}(Matrix(models))
end

# Vector of GPs → (D × 1) matrix (one GP per output var, single lag).
Predictor(models::AbstractVector{G}) where {T, P, G<:GaussianProcess{T, P}} =
    Predictor(reshape(Vector(models), :, 1))

# Vector of equally-shaped Predictors → (D × ΣK) by horizontal concatenation.
function Predictor(preds::AbstractVector{<:Predictor{T, P}}) where {T, P}
    isempty(preds) && throw(ArgumentError("Cannot build Predictor from empty list."))
    return Predictor(reduce(hcat, [p.models for p ∈ preds]))
end


#====================#
#= Query interface  =#
#====================#

Base.eltype(::Predictor{T}) where {T} = T
Base.size(::Predictor{T, P, D, K}) where {T, P, D, K} = (D, K)
Base.size(p::Predictor, i::Int) = size(p)[i]
Base.length(p::Predictor) = length(p.models)
Base.getindex(p::Predictor, args...) = getindex(p.models, args...)

"""
    indim(p::Predictor) -> Int

Phase-space (input) dimension common to every GP in the ensemble.
"""
MultivariateStats.indim(::Predictor{T, P}) where {T, P} = P

"""
    outdim(p::Predictor) -> Int

Number of output variables (rows of the GP matrix).
"""
MultivariateStats.outdim(::Predictor{T, P, D}) where {T, P, D} = D


#==============================#
#= Input coercion helpers     =#
#==============================#
#
# Mirrors HeteroscedasticGPs._to_colmajor but adds StateSpaceSet dispatch.
# Produces a (dims × samples) column-major AbstractMatrix.
# Used by both the callable below and train.jl.

function _inputs_to_colmajor(X::AbstractMatrix{<:Real})
    @warn "Passing a raw `AbstractMatrix` for X is ambiguous. " *
          "Use `ColVecs(X)` for column-major (dims × samples) or " *
          "`RowVecs(X)` / `StateSpaceSet(X)` for row-major (samples × dims) " *
          "to suppress this warning."
    return X
end
_inputs_to_colmajor(v::ColVecs)                          = Matrix(v)
_inputs_to_colmajor(v::RowVecs)                          = Matrix(ColVecs(v))
_inputs_to_colmajor(v::AbstractVector{<:AbstractVector}) = reduce(hcat, v)
_inputs_to_colmajor(v::StateSpaceSet)                    = Matrix(ColVecs(v))

# Accepted multi-point input types (preferred forms suppress the warning).
const _XInput = Union{
    AbstractMatrix{<:Real},
    AbstractVector{<:AbstractVector},
    ColVecs,
    RowVecs,
    StateSpaceSet,
}

# yt overlay coercion: normalise user-supplied time-overlay data to a (dims × times)
# column-major Matrix, or return nothing.  Preferred input types are StateSpaceSet
# (times × dims), ColVecs (dims × times), or AbstractVector{<:AbstractVector}
# (each element is the override vector for one timestep).
_normalize_yt(::Nothing,                          ::Type)  = nothing
_normalize_yt(yt::ColVecs,                        F::Type) = Matrix{F}(yt.X)
_normalize_yt(yt::StateSpaceSet,                  F::Type) = Matrix{F}(ColVecs(yt).X)
_normalize_yt(yt::RowVecs,                        F::Type) = Matrix{F}(ColVecs(yt).X)
_normalize_yt(yt::AbstractVector{<:AbstractVector}, F::Type) = Matrix{F}(reduce(hcat, yt))
function _normalize_yt(yt::AbstractMatrix, F::Type)
    @warn "Passing a raw `AbstractMatrix` for yt is ambiguous. " *
          "Use `StateSpaceSet(yt)` (times × dims, row-major) or " *
          "`ColVecs(yt)` (dims × times, column-major) to suppress this warning."
    return Matrix{F}(yt)
end


#==============================#
#= Callable / FinitePredictor =#
#==============================#

"""
    FinitePredictor{T, P, D, K, G}

A [`Predictor`](@ref) pinned at K input points, one per lag column, stored as
a `P × K` matrix `xs`. Returned by `pred(x)` (single point broadcast across
lags) or `pred(X)` (one point per lag column).

Use `i` to select output-variable rows and `j` to select lag columns.
"""
struct FinitePredictor{T<:AbstractFloat, P, D, K, G<:GaussianProcess{T, P}}
    predictor::Predictor{T, P, D, K, G}
    xs::Matrix{T}   # P × K; column j is the input for GP column j

    function FinitePredictor(
        p::Predictor{T, P, D, K, G},
        xs::AbstractMatrix{<:Real},
    ) where {T, P, D, K, G}
        size(xs) == (P, K) || throw(DimensionMismatch(
            "xs has size $(size(xs)) but expected (P=$P) × (K=$K)"
        ))
        new{T, P, D, K, G}(p, Matrix{T}(xs))
    end
end

"""
    (p::Predictor)(x::AbstractVector{<:Real}) -> FinitePredictor

Pin at a single input point `x` (broadcast to all K lags). Use `i` and `j`
kwargs to select a sub-block of the `(D × K)` GP matrix.

    (p::Predictor{…, K})(X) -> FinitePredictor      (K > 1)

Pin at K input points, one per lag column. `X` is accepted as `ColVecs(M)`,
`RowVecs(M)`, `StateSpaceSet`, `AbstractVector{<:AbstractVector}`, or a raw
`AbstractMatrix` (dims × K, with an ambiguity warning).

    (p::Predictor{…, 1})(X) -> BatchFinitePredictor

Evaluate the single-lag GPs at all N input points in `X`. Same accepted forms
as above, with dims × N. Stat methods return `length(i) × N`; no `j` keyword.

# Examples
```julia
mean(pred(x))                      # (D × K) — same point for all lags
mean(pred(x); i=2:3, j=1:2)       # (2 × 2) sub-block

mean(pred(ColVecs(X)))             # (D × K) — column j evaluated at X[:,j]  (K > 1)
mean(pred(ColVecs(X)); i=1:D)     # (D × N) — all N samples  (K = 1)
```
"""
function (p::Predictor{T, P, D, K})(x::AbstractVector{<:Real}) where {T, P, D, K}
    return FinitePredictor(p, repeat(convert(Vector{T}, x), 1, K))
end

function (p::Predictor{T, P, D, K})(X::_XInput) where {T, P, D, K}
    Xmat = _inputs_to_colmajor(X)
    size(Xmat, 1) == P || throw(DimensionMismatch(
        "X is $(size(Xmat, 1))-dimensional but Predictor expects P = $P"
    ))
    size(Xmat, 2) == K || throw(DimensionMismatch(
        "X has $(size(Xmat, 2)) samples but Predictor expects K = $K"
    ))
    return FinitePredictor(p, Matrix{T}(Xmat))
end

# K=1: batch evaluation over N samples → BatchFinitePredictor
function (p::Predictor{T, P, D, 1})(X::_XInput) where {T, P, D}
    Xmat = _inputs_to_colmajor(X)
    size(Xmat, 1) == P || throw(DimensionMismatch(
        "X is $(size(Xmat, 1))-dimensional but Predictor expects P = $P"
    ))
    return BatchFinitePredictor(p, Xmat)
end

Base.size(::FinitePredictor{T, P, D, K}) where {T, P, D, K} = (D, K)
Base.size(fp::FinitePredictor, d::Int) = size(fp)[d]

# Coerce Int selectors to unit ranges so length() and enumerate() work uniformly.
_idx(s::Int)                   = s:s
_idx(s::AbstractVector{<:Int}) = s


#================================#
#= FinitePredictor statistics    =#
#================================#
#
# All methods return a StateSpaceSet: length(j) points of dim length(i).
# The working matrix is allocated as length(j) × length(i) (n × dims) so
# StateSpaceSet(out) needs no transpose.

function Statistics.mean(
    fp::FinitePredictor{T, P, D, K};
    i::Union{Int, AbstractVector{<:Int}} = 1:D,
    j::Union{Int, AbstractVector{<:Int}} = 1:K,
) where {T, P, D, K}
    is, js = _idx(i), _idx(j)
    out = Matrix{T}(undef, length(js), length(is))
    @inbounds for (ii, iv) ∈ enumerate(is), (jj, jv) ∈ enumerate(js)
        out[jj, ii] = mean(fp.predictor.models[iv, jv](view(fp.xs, :, jv)))
    end
    return StateSpaceSet(out; warn=false)
end

function Statistics.var(
    fp::FinitePredictor{T, P, D, K};
    i::Union{Int, AbstractVector{<:Int}} = 1:D,
    j::Union{Int, AbstractVector{<:Int}} = 1:K,
) where {T, P, D, K}
    is, js = _idx(i), _idx(j)
    out = Matrix{T}(undef, length(js), length(is))
    @inbounds for (ii, iv) ∈ enumerate(is), (jj, jv) ∈ enumerate(js)
        out[jj, ii] = var(fp.predictor.models[iv, jv](view(fp.xs, :, jv)))
    end
    return StateSpaceSet(out; warn=false)
end

function Statistics.std(
    fp::FinitePredictor{T, P, D, K};
    i::Union{Int, AbstractVector{<:Int}} = 1:D,
    j::Union{Int, AbstractVector{<:Int}} = 1:K,
) where {T, P, D, K}
    is, js = _idx(i), _idx(j)
    out = Matrix{T}(undef, length(js), length(is))
    @inbounds for (ii, iv) ∈ enumerate(is), (jj, jv) ∈ enumerate(js)
        out[jj, ii] = sqrt(var(fp.predictor.models[iv, jv](view(fp.xs, :, jv))))
    end
    return StateSpaceSet(out; warn=false)
end

function StatsBase.mean_and_var(
    fp::FinitePredictor{T, P, D, K};
    i::Union{Int, AbstractVector{<:Int}} = 1:D,
    j::Union{Int, AbstractVector{<:Int}} = 1:K,
) where {T, P, D, K}
    is, js = _idx(i), _idx(j)
    μ_out  = Matrix{T}(undef, length(js), length(is))
    σ²_out = Matrix{T}(undef, length(js), length(is))
    @inbounds for (ii, iv) ∈ enumerate(is), (jj, jv) ∈ enumerate(js)
        d = fp.predictor.models[iv, jv](view(fp.xs, :, jv))
        μ_out[jj, ii]  = mean(d)
        σ²_out[jj, ii] = var(d)
    end
    return StateSpaceSet(μ_out; warn=false), StateSpaceSet(σ²_out; warn=false)
end

function StatsBase.mean_and_std(
    fp::FinitePredictor{T, P, D, K};
    i::Union{Int, AbstractVector{<:Int}} = 1:D,
    j::Union{Int, AbstractVector{<:Int}} = 1:K,
) where {T, P, D, K}
    is, js = _idx(i), _idx(j)
    μ_out = Matrix{T}(undef, length(js), length(is))
    σ_out = Matrix{T}(undef, length(js), length(is))
    @inbounds for (ii, iv) ∈ enumerate(is), (jj, jv) ∈ enumerate(js)
        d = fp.predictor.models[iv, jv](view(fp.xs, :, jv))
        μ_out[jj, ii] = mean(d)
        σ_out[jj, ii] = sqrt(max(var(d), zero(T)))
    end
    return StateSpaceSet(μ_out; warn=false), StateSpaceSet(σ_out; warn=false)
end

function Base.rand(
    rng::Random.AbstractRNG,
    fp::FinitePredictor{T, P, D, K};
    i::Union{Int, AbstractVector{<:Int}} = 1:D,
    j::Union{Int, AbstractVector{<:Int}} = 1:K,
) where {T, P, D, K}
    is, js = _idx(i), _idx(j)
    out = Matrix{T}(undef, length(js), length(is))
    @inbounds for (ii, iv) ∈ enumerate(is), (jj, jv) ∈ enumerate(js)
        out[jj, ii] = rand(rng, fp.predictor.models[iv, jv](view(fp.xs, :, jv)))
    end
    return StateSpaceSet(out; warn=false)
end
Base.rand(fp::FinitePredictor; kwargs...) = rand(Random.default_rng(), fp; kwargs...)


#====================================#
#= FinitePredictor Normal building  =#
#====================================#
#
# Returns a (length(is) × length(js)) matrix of marginal Normal distributions.
# Used as the core building block by FiniteDataPropagator and FinitePhasePropagator
# stats methods to avoid duplicating GP evaluation logic.

"""
    Distributions.Normal(fp::FinitePredictor; i, j) -> Matrix{Normal{T}}

Return a `length(i) × length(j)` matrix of marginal `Normal` distributions, one
per (output-variable row, lag column) pair. The `i` and `j` kwargs select
sub-blocks of the `(D × K)` GP matrix (default: all).
"""
function Distributions.Normal(
    fp::FinitePredictor{T, P, D, K};
    i::Union{Int, AbstractVector{<:Int}} = 1:D,
    j::Union{Int, AbstractVector{<:Int}} = 1:K,
) where {T, P, D, K}
    is, js = _idx(i), _idx(j)
    out = Matrix{Normal{T}}(undef, length(is), length(js))
    @inbounds for (ii, iv) ∈ enumerate(is), (jj, jv) ∈ enumerate(js)
        d = fp.predictor.models[iv, jv](view(fp.xs, :, jv))
        out[ii, jj] = Normal(mean(d), sqrt(max(var(d), zero(T))))
    end
    return out
end


#==========================================#
#= BatchFinitePredictor (D × 1, N points) =#
#==========================================#

"""
    BatchFinitePredictor{T, P, D, G}

A `(D × 1)` [`Predictor`](@ref) evaluated at `N` input points. Returned by
`pred(X)` when `pred` has `K = 1`. Each of the `D` output-variable GPs is
queried at every column of `xs`.

Use the `i` keyword to select a subset of output rows; output is a
`StateSpaceSet` of N points of dim `length(i)`.
"""
struct BatchFinitePredictor{T<:AbstractFloat, P, D, G<:GaussianProcess{T, P}}
    predictor::Predictor{T, P, D, 1, G}
    xs::Matrix{T}   # P × N; column n is the n-th evaluation point

    function BatchFinitePredictor(
        p::Predictor{T, P, D, 1, G},
        xs::AbstractMatrix{<:Real},
    ) where {T, P, D, G}
        size(xs, 1) == P || throw(DimensionMismatch(
            "xs has $(size(xs, 1)) rows but Predictor expects P = $P"
        ))
        new{T, P, D, G}(p, Matrix{T}(xs))
    end
end

Base.size(bfp::BatchFinitePredictor) = size(bfp.predictor)
Base.size(bfp::BatchFinitePredictor, d::Int) = size(bfp)[d]

# All methods return a StateSpaceSet: N points of dim length(i).
# Working matrix is N × length(i) so StateSpaceSet(out) needs no transpose.

function Statistics.mean(
    bfp::BatchFinitePredictor{T, P, D};
    i::Union{Int, AbstractVector{<:Int}} = 1:D,
) where {T, P, D}
    is = _idx(i)
    N = size(bfp.xs, 2)
    out = Matrix{T}(undef, N, length(is))
    @inbounds for (ii, iv) in enumerate(is), n in 1:N
        out[n, ii] = mean(bfp.predictor.models[iv, 1](view(bfp.xs, :, n)))
    end
    return StateSpaceSet(out; warn=false)
end

function Statistics.var(
    bfp::BatchFinitePredictor{T, P, D};
    i::Union{Int, AbstractVector{<:Int}} = 1:D,
) where {T, P, D}
    is = _idx(i)
    N = size(bfp.xs, 2)
    out = Matrix{T}(undef, N, length(is))
    @inbounds for (ii, iv) in enumerate(is), n in 1:N
        out[n, ii] = var(bfp.predictor.models[iv, 1](view(bfp.xs, :, n)))
    end
    return StateSpaceSet(out; warn=false)
end

function Statistics.std(
    bfp::BatchFinitePredictor{T, P, D};
    i::Union{Int, AbstractVector{<:Int}} = 1:D,
) where {T, P, D}
    is = _idx(i)
    N = size(bfp.xs, 2)
    out = Matrix{T}(undef, N, length(is))
    @inbounds for (ii, iv) in enumerate(is), n in 1:N
        out[n, ii] = sqrt(var(bfp.predictor.models[iv, 1](view(bfp.xs, :, n))))
    end
    return StateSpaceSet(out; warn=false)
end

function StatsBase.mean_and_var(
    bfp::BatchFinitePredictor{T, P, D};
    i::Union{Int, AbstractVector{<:Int}} = 1:D,
) where {T, P, D}
    is = _idx(i)
    N = size(bfp.xs, 2)
    μ_out  = Matrix{T}(undef, N, length(is))
    σ²_out = Matrix{T}(undef, N, length(is))
    @inbounds for (ii, iv) in enumerate(is), n in 1:N
        d = bfp.predictor.models[iv, 1](view(bfp.xs, :, n))
        μ_out[n, ii]  = mean(d)
        σ²_out[n, ii] = var(d)
    end
    return StateSpaceSet(μ_out; warn=false), StateSpaceSet(σ²_out; warn=false)
end

function StatsBase.mean_and_std(
    bfp::BatchFinitePredictor{T, P, D};
    i::Union{Int, AbstractVector{<:Int}} = 1:D,
) where {T, P, D}
    is = _idx(i)
    N = size(bfp.xs, 2)
    μ_out = Matrix{T}(undef, N, length(is))
    σ_out = Matrix{T}(undef, N, length(is))
    @inbounds for (ii, iv) in enumerate(is), n in 1:N
        d = bfp.predictor.models[iv, 1](view(bfp.xs, :, n))
        μ_out[n, ii] = mean(d)
        σ_out[n, ii] = sqrt(max(var(d), zero(T)))
    end
    return StateSpaceSet(μ_out; warn=false), StateSpaceSet(σ_out; warn=false)
end

function Base.rand(
    rng::Random.AbstractRNG,
    bfp::BatchFinitePredictor{T, P, D};
    i::Union{Int, AbstractVector{<:Int}} = 1:D,
) where {T, P, D}
    is = _idx(i)
    N = size(bfp.xs, 2)
    out = Matrix{T}(undef, N, length(is))
    @inbounds for (ii, iv) in enumerate(is), n in 1:N
        out[n, ii] = rand(rng, bfp.predictor.models[iv, 1](view(bfp.xs, :, n)))
    end
    return StateSpaceSet(out; warn=false)
end
Base.rand(bfp::BatchFinitePredictor; kwargs...) = rand(Random.default_rng(), bfp; kwargs...)
