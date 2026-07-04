## NoStage ##

"""
    NoStage

Sentinel singleton for a "skipped" pipeline stage. When an `Encoder` field has type
`NoStage`, the corresponding `apply!` is compiled away to a memcpy (or no-op when the
buffer aliases the input) — no branch, no allocation.

Using a concrete singleton type (instead of `Nothing`) keeps the `Encoder` field
*type-stable* even when stages are absent. Methods dispatch on `::NoStage` directly.
"""
struct NoStage end

const _NO = NoStage()

## AsinhStage ##

"""
    AsinhStage

Sentinel singleton for an active elementwise `asinh` stage, applied to the (already
z-scored) raw data right after `std_data`. Either `AsinhStage()` or `NoStage()` occupies
the `Encoder`'s `asinh_data` field — same zero-cost-dispatch convention as [`NoStage`](@ref)
elsewhere in the pipeline.
"""
struct AsinhStage end

const _ASINH = AsinhStage()

## DelayReducer ##

"""
    DelayReducer{T, R}

A per-variable dimensionality reducer applied to selected input rows after delay
embedding. `delay` enumerates the input rows that are reduced; `reducers` holds one
fitted reducer per entry of `delay`, all of identical concrete type `R`. The shared `R`
lets Julia generate one specialized inner loop for the whole sweep.

`R` will typically be `PCA{T}`, `DiffusionMap{T}`, or `UMAP.UMAPResult`.
"""
struct DelayReducer{T <: AbstractFloat, R}
    delay::Vector{Int}
    reducers::Vector{R}
    outdims::Vector{Int}    # outdim of each reducer, cached for layout math

    function DelayReducer{T, R}(delay::Vector{Int}, reducers::Vector{R}) where {T, R}
        length(delay) == length(reducers) ||
            throw(DimensionMismatch("delay and reducers must have equal length"))
        outdims = Int[_reducer_outdim(r) for r in reducers]
        return new{T, R}(delay, reducers, outdims)
    end
end
function DelayReducer(::Type{T}, delay::Vector{Int}, reducers::Vector{R}) where {
        T <: AbstractFloat, R}
    DelayReducer{T, R}(delay, reducers)
end

## PhaseReducer ##

"""
    PhaseReducer{T, R}

A global (post-concatenation) dimensionality reducer. Wraps a single fitted reducer of
concrete type `R`. The wrapper exists for symmetry with `DelayReducer` and to give the
encoder a single type to dispatch against.
"""
struct PhaseReducer{T <: AbstractFloat, R}
    reducer::R

    PhaseReducer{T, R}(reducer::R) where {T, R} = new{T, R}(reducer)
end
function PhaseReducer(::Type{T}, reducer::R) where {T <: AbstractFloat, R}
    PhaseReducer{T, R}(reducer)
end

## Reducer outdim ##

# Each supported reducer type exposes its output dimension. Defined here so the same
# helper can be used in both DelayReducer and PhaseReducer layout math.
_reducer_outdim(r::PCA) = MultivariateStats.outdim(r)
_reducer_outdim(r::DiffusionMap) = MultivariateStats.outdim(r)
_reducer_outdim(r::UMAP.UMAPResult) = length(r.embedding[1])

## Encoder ##

"""
    Encoder{T, A0, R0, R1}

A typed pipeline of encoding stages from `dim_data`-dimensional raw data to a phase-space
representation. The pipeline is:

    Y ─ std_data ─ asinh_data ─ delay-embed ─ reducer_delay ─ reducer_phase ─ std_phase ─→ Z

`A0` is either `AsinhStage` or `NoStage`; `R0`/`R1` are either a concrete fitted reducer or
`NoStage`. The type parameters let Julia specialize `predict!` to the exact pipeline at
compile time. `std_data` and `std_phase` are always active `ZScoreTransform` stages.

# Type parameters
- `T`: element type (e.g. `Float32`, `Float64`)
- `A0`: optional elementwise data transform (`AsinhStage` or `NoStage`)
- `R0`: per-variable reducer (`DelayReducer{T,R}` or `NoStage`)
- `R1`: phase reducer (`PhaseReducer{T,R}` or `NoStage`)

# Fields
- `d`, `τ`: delay-embedding dimension and lag
- `dim_data`: number of input rows (ambient data dimension)
- `delay`: indices of rows that get delay-embedded; non-`delay` rows pass through as 1×n′
- `dim_phase`: cached phase-space dimension (output rows of `predict`)
- `std_data`, `asinh_data`, `reducer_delay`, `std_delay`, `reducer_phase`, `std_phase`: the
  stages. `asinh_data` is `AsinhStage()` only when `Embedding(...; asinh=true)` was used.
  `std_delay` z-scores the per-variable-reduced representation; it is only fit (else
  `NoStage`) when a `reducer_delay` was applied *and* a `reducer_phase` follows.
"""
struct Encoder{T <: AbstractFloat, A0, R0, S1, R1}
    d::Int
    τ::Int
    dim_data::Int
    delay::Vector{Int}
    dim_phase::Int

    std_data::ZScoreTransform{T, Vector{T}}
    asinh_data::A0
    reducer_delay::R0
    std_delay::S1
    reducer_phase::R1
    std_phase::ZScoreTransform{T, Vector{T}}

    function Encoder{T}(
            d::Int,
            τ::Int,
            dim_data::Int,
            delay::Vector{Int},
            dim_phase::Int,
            std_data::ZScoreTransform{T, Vector{T}},
            asinh_data::A0,
            reducer_delay::R0,
            std_delay::S1,
            reducer_phase::R1,
            std_phase::ZScoreTransform{T, Vector{T}}
    ) where {T <: AbstractFloat, A0, R0, S1, R1}
        d > 0 || throw(ArgumentError("d must be a positive integer, got $d"))
        τ > 0 || throw(ArgumentError("τ must be a positive integer, got $τ"))
        dim_data > 0 || throw(ArgumentError("dim_data must be positive, got $dim_data"))
        dim_phase > 0 || throw(ArgumentError("dim_phase must be positive, got $dim_phase"))
        all(1 .≤ delay .≤ dim_data) ||
            throw(ArgumentError("every delay index must satisfy 1 ≤ v ≤ $dim_data"))
        issorted(delay) && allunique(delay) ||
            throw(ArgumentError("delay must be sorted and unique"))

        return new{T, A0, R0, S1, R1}(
            d, τ, dim_data, delay, dim_phase,
            std_data, asinh_data, reducer_delay, std_delay, reducer_phase, std_phase
        )
    end
end

"""
    has_asinh(enc::Encoder) -> Bool

Whether `enc`'s pipeline applies `asinh` after `std_data` (i.e. `Embedding(...;
asinh=true)` was used to fit it).
"""
has_asinh(enc::Encoder) = enc.asinh_data isa AsinhStage

## Query interface ##

Base.eltype(::Encoder{T}) where {T} = T

"""
    indim(enc::Encoder) -> Int

Ambient input dimension (number of rows in `Y`).
"""
MultivariateStats.indim(enc::Encoder) = enc.dim_data

"""
    outdim(enc::Encoder) -> Int

Phase-space dimension (`dimension` of the `StateSpaceSet` returned by `predict(enc, Y)`).
"""
MultivariateStats.outdim(enc::Encoder) = enc.dim_phase

Base.size(enc::Encoder) = (indim(enc), outdim(enc))
Base.size(enc::Encoder, i::Int) = size(enc)[i]

## Delay-embed math ##

"""
    delay_rows(dim_data, delay, d) -> Int

Number of rows produced by the delay-embedding stage.

Rows in `delay` are expanded into `d` lagged copies (one row each); rows not in `delay`
pass through as a single row. Total = `d * length(delay) + (dim_data - length(delay))`.
"""
function delay_rows(dim_data::Int, delay::AbstractVector{Int}, d::Int)
    d * length(delay) + (dim_data - length(delay))
end

"""
    delay_window(d, τ) -> Int

Number of input time points needed to produce ONE delay-embedded column. This is the
minimum buffer width consumed by `predict_step!`.
"""
delay_window(d::Int, τ::Int) = (d - 1) * τ + 1

## UMAP usage detection ##

# UMAP's spectral init isn't thread-safe; forecast loops must downgrade to serial
# execution when the encoder uses a UMAP reducer anywhere in the pipeline.
_stage_uses_umap(::NoStage) = false
_stage_uses_umap(::DelayReducer{T, <:UMAP.UMAPResult}) where {T} = true
_stage_uses_umap(::DelayReducer) = false
_stage_uses_umap(::PhaseReducer{T, <:UMAP.UMAPResult}) where {T} = true
_stage_uses_umap(::PhaseReducer) = false

"""
    uses_umap(enc::Encoder) -> Bool

True if any pipeline stage (delay or phase reduction) uses UMAP. Caller code that wants
to thread the encoder must disable parallelism in that case.
"""
function uses_umap(enc::Encoder)
    _stage_uses_umap(enc.reducer_delay) || _stage_uses_umap(enc.reducer_phase)
end

## ConsensusUMAP reducer extensions ##
#
# Defined here (not inline above) because ConsensusUMAP lives in a submodule
# loaded after encoder.jl.

_reducer_outdim(c::ConsensusUMAP) = outdim(c)
_stage_uses_umap(::DelayReducer{T, <:ConsensusUMAP}) where {T} = true
_stage_uses_umap(::PhaseReducer{T, <:ConsensusUMAP}) where {T} = true

## Support predict() on a raw (non-Consensus) UMAP result ##
#
# Extends MultivariateStats.predict for UMAP.UMAPResult so encoder stages that
# wrap a raw UMAP result work alongside ConsensusUMAP.

function _match_umap_dtype(u::UMAP.UMAPResult, X::AbstractMatrix)
    X isa typeof(u.data) ? X : convert(typeof(u.data), X)
end

function MultivariateStats.predict(umap::UMAP.UMAPResult, X::AbstractMatrix{<:Real})
    Xq = _match_umap_dtype(umap, X)
    return reduce(hcat, UMAP.transform(umap, Xq).embedding)
end
function MultivariateStats.predict(umap::UMAP.UMAPResult, x::AbstractVector{<:Real})
    Xq = _match_umap_dtype(umap, reshape(x, :, 1))
    return UMAP.transform(umap, Xq).embedding[1]
end
