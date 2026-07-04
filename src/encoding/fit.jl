## Embedding ##

"""
    Embedding{T<:AbstractFloat, Di, P}

A fitted encoder paired with its phase-space representation
`z = predict(encoder, y)`. The element type is unified to `T` for type
stability and to enable single-precision pipelines.

`z` is a `StateSpaceSet` — an ordered collection of fixed-dimensional points
where each "point" is a time sample. Index `embedding.z[t]` returns an
`SVector{P, T}`; `embedding.z[:, j]` returns the `j`-th phase coordinate's
timeseries.

# Type parameters
- `T`: floating-point element type.
- `Di`: input (ambient) dimension — `indim(encoder)`.
- `P`: phase-space dimension — `outdim(encoder)`.

# Fields
- `encoder::Encoder{T}` — the fitted encoder pipeline
- `z::StateSpaceSet{P, T}` — phase-space embedding (`n′` time samples in `P` dims)
"""
struct Embedding{T <: AbstractFloat, Di, P}
    encoder::Encoder{T}
    z::StateSpaceSet{P, T}

    function Embedding(
            encoder::Encoder{T},
            z::StateSpaceSet{P, T}
    ) where {T <: AbstractFloat, P}
        Di = indim(encoder)
        outdim(encoder) == P || throw(
            DimensionMismatch(
            "z has dim $P but outdim(encoder) = $(outdim(encoder))"
        )
        )
        return new{T, Di, P}(encoder, z)
    end
end

Base.eltype(::Embedding{T}) where {T} = T
Base.size(emb::Embedding) = size(emb.encoder)
Base.size(emb::Embedding, i::Int) = size(emb)[i]
Base.length(emb::Embedding) = length(emb.z)

## Embedding constructor ##

"""
    Embedding(y, d, τ=1; delay=1:ndims, …) -> Embedding

Fit the encoding pipeline on training data `y` and return an [`Embedding`](@ref).

Preferred inputs: `StateSpaceSet`, `ColVecs`, `RowVecs`, or
`AbstractVector{<:AbstractVector}` (each element is one sample). A plain
`AbstractMatrix` is also accepted but interpreted as `(dims × samples)` and
triggers a warning.

See [`_fit_embedding`](@ref) for the full keyword reference.
"""
function Embedding(y::_Input, d::Int, τ::Int = 1; kwargs...)
    _fit_embedding(_to_colmajor(y), d, τ; kwargs...)
end

function Embedding(y::AbstractVector{<:Real}, d::Int, τ::Int = 1; kwargs...)
    _fit_embedding(reshape(y, 1, :), d, τ; kwargs...)
end

## Fitting helpers ##
#
# Each helper takes the data to fit on plus user options and returns a tuple
# `(stage, out)`: `stage` is either a concrete fitted stage or `NoStage()`,
# `out` is the data after applying that stage. This keeps fit and apply in sync.
#
# `_fit_std` itself lives in `utils.jl` — it's a plain numeric helper with no
# `Embedding`-specific coupling, shared with the propagator's `extend_phase` fitting.

## Reducer specs ##
#
# SciML/MLJ-style spec objects selecting the dimensionality-reduction stage,
# each bundling its own hyperparameters. Passed as `reducer_delay=…` /
# `reducer_phase=…`; pass `nothing` to skip the stage.

"""
    Reducer

Supertype for dimensionality-reduction specs: [`PCAReducer`](@ref),
[`UMAPReducer`](@ref), [`DMapReducer`](@ref). `nothing` skips the reduction stage.
"""
abstract type Reducer end

"""
    PCAReducer(; n_components=nothing, pratio=0.9, kwargs=NamedTuple())

PCA reduction. `n_components` sets the output dimension (`maxoutdim`); when it is
`nothing`, `pratio` (explained-variance ratio) selects it. Extra `kwargs` are
forwarded to `MultivariateStats.fit(PCA, …)`.
"""
struct PCAReducer <: Reducer
    n_components::Union{Nothing, Int}
    pratio::Float64
    kwargs::NamedTuple
end
function PCAReducer(; n_components::Union{Nothing, Int} = nothing, pratio::Real = 0.9,
        kwargs::NamedTuple = NamedTuple())
    PCAReducer(n_components, Float64(pratio), kwargs)
end

"""
    UMAPReducer(; n_components=nothing, pratio=0.9, n_neighbors=32, kwargs=NamedTuple())

Consensus-UMAP reduction. When `n_components` is `nothing`, the output dimension is
estimated from a preliminary PCA at variance ratio `pratio`. Extra `kwargs` are
forwarded to `fit(ConsensusUMAP, …)`.
"""
struct UMAPReducer <: Reducer
    n_components::Union{Nothing, Int}
    pratio::Float64
    n_neighbors::Int
    kwargs::NamedTuple
end
function UMAPReducer(; n_components::Union{Nothing, Int} = nothing, pratio::Real = 0.9,
        n_neighbors::Int = 32, kwargs::NamedTuple = NamedTuple())
    UMAPReducer(n_components, Float64(pratio), n_neighbors, kwargs)
end

"""
    DMapReducer(; n_components=nothing, pratio=0.9, n_neighbors=32,
                kernel=VariableBandwidth(), kwargs=NamedTuple())

Diffusion-map reduction. When `n_components` is `nothing`, the output dimension is
estimated from a preliminary PCA at variance ratio `pratio`. `kernel` selects the
diffusion kernel ([`DiffusionKernel`](@ref)). Extra `kwargs` are forwarded to
`fit(DiffusionMap, …)`.
"""
struct DMapReducer <: Reducer
    n_components::Union{Nothing, Int}
    pratio::Float64
    n_neighbors::Int
    kernel::DiffusionKernel
    kwargs::NamedTuple
end
function DMapReducer(; n_components::Union{Nothing, Int} = nothing, pratio::Real = 0.9,
        n_neighbors::Int = 32, kernel::DiffusionKernel = VariableBandwidth(),
        kwargs::NamedTuple = NamedTuple())
    DMapReducer(n_components, Float64(pratio), n_neighbors, kernel, kwargs)
end

# PCA keyword bundle. When `n_components` is set it is authoritative (`maxoutdim`);
# only fall back to the `pratio` variance cutoff when it is not — otherwise
# `fit(PCA; maxoutdim=k, pratio=0.9)` would cap at min(k, dims-for-0.9) and silently
# undershoot the requested `k` (matches the UMAP/DMap `_reducer_nc` semantics).
function _pca_kw(spec::Reducer)
    kw = spec.kwargs
    if spec.n_components === nothing
        haskey(kw, :pratio) || (kw = (; kw..., pratio = spec.pratio))
    else
        kw = merge(kw, (; maxoutdim = spec.n_components))
    end
    return kw
end

# Output dimension for UMAP/DMap: explicit n_components, else a preliminary PCA estimate.
function _reducer_nc(spec::Reducer, B)
    spec.n_components === nothing ?
    size(MultivariateStats.fit(MultivariateStats.PCA, B; pratio = spec.pratio), 2) :
    spec.n_components
end

# Fit one reducer on a data block.
_fit_one_reducer(spec::PCAReducer, B) = MultivariateStats.fit(PCA, B; _pca_kw(spec)...)
function _fit_one_reducer(spec::UMAPReducer, B)
    MultivariateStats.fit(ConsensusUMAP, B, _reducer_nc(spec, B);
        n_neighbors = spec.n_neighbors, spec.kwargs...)
end
function _fit_one_reducer(spec::DMapReducer, B)
    MultivariateStats.fit(DiffusionMap, B, _reducer_nc(spec, B); kernel = spec.kernel,
        n_neighbors = spec.n_neighbors, spec.kwargs...)
end

function _fit_delay_reducer(
        X::AbstractMatrix{T},
        delay::Vector{Int},
        dim_data::Int,
        d::Int,
        spec::Reducer
) where {T <: AbstractFloat}
    isempty(delay) && return _NO, copy(X)
    blocks = _extract_delay_blocks(X, delay, dim_data, d)
    reducers = [_fit_one_reducer(spec, B) for B in blocks]
    dr = DelayReducer(T, delay, reducers)
    Z_out = _apply_delay_reducer_alloc(dr, X, d, dim_data)
    return dr, Z_out
end

function _fit_phase_reducer(Z_in::AbstractMatrix{T}, spec::Reducer) where {T <:
                                                                           AbstractFloat}
    reducer = _fit_one_reducer(spec, Z_in)
    pr = PhaseReducer(T, reducer)
    Z = Matrix{T}(MultivariateStats.predict(reducer, Z_in))
    return pr, Z
end

function _extract_delay_blocks(
        X::AbstractMatrix{T}, delay::Vector{Int}, dim_data::Int, d::Int
) where {T}
    blocks = Vector{Matrix{T}}(undef, length(delay))
    row = 1
    vi = 1
    for i in 1:dim_data
        if vi ≤ length(delay) && delay[vi] == i
            blocks[vi] = Matrix{T}(view(X, row:(row + d - 1), :))
            row += d
            vi += 1
        else
            row += 1
        end
    end
    return blocks
end

function _apply_delay_reducer_alloc(
        dr::DelayReducer{T, R}, Z_in::AbstractMatrix{T}, d::Int, dim_data::Int
) where {T, R}
    rrows = _after_reducer_rows(dr, dim_data, dr.delay, d)
    Z_out = Matrix{T}(undef, rrows, size(Z_in, 2))
    apply_delay_reducer!(Z_out, dr, Z_in, d, dim_data)
    return Z_out
end

function _normalise_delay(delay, dim_data::Int)
    isnothing(delay) && return Int[]
    delay isa Int && return [delay]
    out = sort(unique(Int.(delay)))
    all(1 .≤ out .≤ dim_data) ||
        throw(ArgumentError("each delay index must satisfy 1 ≤ v ≤ $dim_data, got $out"))
    return out
end

## Core fit entry point ##

"""
    _fit_embedding(Y, d, τ=1; kwargs...) -> Embedding{T}

Fit the encoding pipeline on training data `Y` (`dim_data × N`, element type `T`) and
return an [`Embedding`](@ref) containing the fitted [`Encoder`](@ref) and its
phase-space representation `z`.

The pipeline applies these stages in order:
1. `std_data` — z-score each input variable.
2. `asinh_data` (optional) — elementwise `asinh`, variance-stabilizing/tail-compressing.
3. Delay embedding of the selected `delay` rows into `d`-step windows.
4. `reducer_delay` — per-variable dimensionality reduction across the delay window.
5. `reducer_phase` — global dimensionality reduction to the final phase space.
6. `std_phase` — z-score the final phase coordinates.

# Keyword arguments

## Stage toggles
- `delay`: which input row indices to delay-embed (default: all rows). Pass
  `nothing` or an empty vector to skip delay embedding entirely.
- `asinh::Bool=false`: apply `asinh` to the z-scored raw data before delay embedding —
  stabilizes variance and compresses heavy tails/outliers ahead of the (distance- or
  covariance-based) delay-embedding and reduction stages. Purely an input-conditioning
  choice; independent of any `asinh` used by [`Decoder`](@ref)/[`Propagator`](@ref) targets.
- `reducer_delay::Union{Nothing,Reducer}=nothing`: per-variable reduction applied to
  each delay block. `nothing` skips reduction; [`PCAReducer`](@ref), [`UMAPReducer`](@ref),
  [`DMapReducer`](@ref) select the method. Each spec bundles its own hyperparameters
  (`n_components`, `pratio`, `n_neighbors`, `kernel`, extra `kwargs`).
- `reducer_phase::Union{Nothing,Reducer}=PCAReducer()`: global reduction from the
  concatenated representation to phase space. Same spec types as `reducer_delay`.
"""
function _fit_embedding(
        Y::AbstractMatrix{T},
        d::Int,
        τ::Int = 1;
        delay::Union{Nothing, Int, AbstractVector{Int}} = 1:size(Y, 1),
        asinh::Bool = false,
        reducer_delay::Union{Nothing, Reducer} = nothing,
        reducer_phase::Union{Nothing, Reducer} = PCAReducer()
) where {T <: AbstractFloat}
    dim_data = size(Y, 1)
    N = size(Y, 2)
    n = N - (d - 1) * τ
    n > 0 || throw(ArgumentError("Y must have more than (d-1)τ = $((d - 1) * τ) columns"))

    delay_vec = _normalise_delay(delay, dim_data)

    s0, Y_std = _fit_std(Y)
    a0 = asinh ? _ASINH : _NO
    apply!(Y_std, a0, Y_std)

    drows = delay_rows(dim_data, delay_vec, d)
    X = Matrix{T}(undef, drows, n)
    delay_embed!(X, Y_std, d, τ, delay_vec)

    r0, Z_delay = isnothing(reducer_delay) ? (_NO, copy(X)) :
                  _fit_delay_reducer(X, delay_vec, dim_data, d, reducer_delay)

    # Standardize between the delay reducer and the phase reducer, but only when it
    # earns its keep: a delay reduction actually happened (`r0` is a real reducer, not
    # NoStage — which also covers the empty-`delay` case) AND a phase reducer follows
    # (otherwise the mandatory `std_phase` below already standardizes this data).
    s1, Z_delay = (r0 isa DelayReducer && !isnothing(reducer_phase)) ?
                  _fit_std(Z_delay) : (_NO, Z_delay)

    r1, Z_phase = isnothing(reducer_phase) ? (_NO, copy(Z_delay)) :
                  _fit_phase_reducer(Z_delay, reducer_phase)

    s2, Z_final = _fit_std(Z_phase)

    dim_phase = size(Z_final, 1)
    enc = Encoder{T}(d, τ, dim_data, delay_vec, dim_phase, s0, a0, r0, s1, r1, s2)

    return Embedding(enc, StateSpaceSet(Matrix{T}(transpose(Z_final))))
end

predict(emb::Embedding, y::_Input) = predict(emb.encoder, y)
predict(emb::Embedding, y::AbstractVector{<:Real}) = predict(emb.encoder, y)
