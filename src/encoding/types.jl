## NoStage ##

"""
    NoStage

Sentinel for a skipped pipeline stage. An `Encoder` field of type `NoStage`
makes its `apply!` compile to a plain copy (or a no-op) — no branch, no
allocation, and no `Nothing` check at the call site.
"""
struct NoStage end

const _NO = NoStage()

## DelayReducer ##

"""
    DelayReducer{T, R}

A per-variable dimensionality reducer applied after delay embedding. Variable `i` is a
`d[i]`-row block. `vars_reduced_delay` lists the variables actually reduced, one fitted
reducer per entry; the rest pass through as raw `d[i]`-row blocks (see
[`apply_delay_reducer!`](@ref)).

`R` is typically `PCA{T}`, `DiffusionMap{T}`, `UMAP.UMAPResult` or (for a `d = 1` clock row)
[`SeasonalFeatures{T}`](@ref), or a wider type when variables use different reducers.
"""
struct DelayReducer{T <: AbstractFloat, R}
    vars_reduced_delay::Vector{Int}
    reducers::Vector{R}
    outdims::Vector{Int}    # outdim of each reducer, cached for layout math

    function DelayReducer{T, R}(vars::Vector{Int}, reducers::Vector{R}) where {T, R}
        length(vars) == length(reducers) ||
            throw(DimensionMismatch("vars and reducers must have equal length"))
        issorted(vars) && allunique(vars) ||
            throw(ArgumentError("vars must be sorted and unique"))
        outdims = Int[_reducer_outdim(r) for r in reducers]
        return new{T, R}(vars, reducers, outdims)
    end
end
function DelayReducer(::Type{T}, vars::Vector{Int},
        reducers::Vector{R}) where {T <: AbstractFloat, R}
    DelayReducer{T, R}(vars, reducers)
end

## PhaseReducer ##

"""
    PhaseReducer{T, R}

Dimensionality reduction applied to one or more disjoint, independently-pooled
row groups of the post-delay-reduction matrix. `vars_reduced_phase[k]` is group `k`'s data
variables (groups left with fewer than 2 pooled rows are dropped), and `pos_reduced_phase[k]` gives
the rows pooled into `reducers[k]`; `pos_passthrough` gives the rows that pass through
unchanged. Output layout: `vcat(predict(reducers[1], ...), ...,
predict(reducers[end], ...), passthrough rows)` — see
[`apply_phase_reducer!`](@ref).

`outdims`/`outdim` cache each reducer's output width, since
`MultivariateStats.predict`'s return type isn't inferrable — callers read
these `Int` fields instead of `size(predict(...), 1)`.
"""
struct PhaseReducer{T <: AbstractFloat, R}
    vars_reduced_phase::Vector{Vector{Int}}
    pos_reduced_phase::Vector{Vector{UnitRange{Int}}}
    reducers::Vector{R}
    outdims::Vector{Int}
    pos_passthrough::Vector{UnitRange{Int}}
    outdim::Int

    function PhaseReducer{T, R}(
            vars_reduced_phase::Vector{Vector{Int}},
            pos_reduced_phase::Vector{Vector{UnitRange{Int}}}, reducers::Vector{R},
            pos_passthrough::Vector{UnitRange{Int}}) where {T, R}
        length(vars_reduced_phase) == length(pos_reduced_phase) == length(reducers) ||
            throw(DimensionMismatch(
                "vars_reduced_phase, pos_reduced_phase and reducers must have equal length"))
        outdims = Int[_reducer_outdim(r) for r in reducers]
        outdim = sum(outdims; init = 0) + sum(length, pos_passthrough; init = 0)
        new{T, R}(vars_reduced_phase, pos_reduced_phase,
            reducers, outdims, pos_passthrough, outdim)
    end
end
function PhaseReducer(::Type{T}, vars_reduced_phase::Vector{Vector{Int}},
        pos_reduced_phase::Vector{Vector{UnitRange{Int}}}, reducers::Vector{R},
        pos_passthrough::Vector{UnitRange{Int}}) where {T <: AbstractFloat, R}
    PhaseReducer{T, R}(vars_reduced_phase, pos_reduced_phase, reducers, pos_passthrough)
end

## AbstractReducer outdim ##

# Shared by DelayReducer and PhaseReducer layout math.
_reducer_outdim(model::PCA) = size(model, 2)
_reducer_outdim(model::DiffusionMap) = MultivariateStats.outdim(model)
_reducer_outdim(model::UMAP.UMAPResult) = size(model.embedding, 1)
_reducer_outdim(model::PaCMAP) = outdim(model)

## NadarayaWatson ##

"""
    NadarayaWatson{T, K, I}

A fitted [`SurrogateReducer`](@ref). `predict` returns the Nadaraya–Watson estimate at a
query: the Gaussian-weighted mean of the targets `Z` of its `n_neighbors` nearest training
inputs (bandwidth `bandwidth`), so every output is a convex combination of training
outputs. `inner` is the fitted inner reducer (`save_inner = true`) or `nothing`; `predict`
never calls it.
"""
struct NadarayaWatson{T <: AbstractFloat, K <: NNTree, I}
    tree::K
    Z::Matrix{T}
    bandwidth::T
    n_neighbors::Int
    inner::I
end

MultivariateStats.indim(s::NadarayaWatson) = length(first(s.tree.data))
MultivariateStats.outdim(s::NadarayaWatson) = size(s.Z, 1)
_reducer_outdim(s::NadarayaWatson) = outdim(s)

# Weights are shifted by the nearest squared distance before `exp`: the normalized weights
# are unchanged, and a query far from every training input cannot underflow to 0/0.
function _nw_mean(s::NadarayaWatson{T}, idx::AbstractVector{Int}, dist::AbstractVector) where {T}
    d²_min = minimum(dist)^2
    w = [exp(-(d^2 - d²_min) / (2 * s.bandwidth^2)) for d in dist]
    return view(s.Z, :, idx) * (w ./ sum(w))
end

function MultivariateStats.predict(s::NadarayaWatson, x::AbstractVector{<:Real})
    idx, dist = knn(s.tree, x, s.n_neighbors)
    return _nw_mean(s, idx, dist)
end
function MultivariateStats.predict(s::NadarayaWatson{T}, X::AbstractMatrix{<:Real}) where {T}
    idxs, dists = knn(s.tree, X, s.n_neighbors)
    out = Matrix{T}(undef, outdim(s), size(X, 2))
    for j in axes(X, 2)
        out[:, j] = _nw_mean(s, idxs[j], dists[j])
    end
    return out
end

## Encoder ##

"""
    Encoder{T, A0, R0, S1, R1}

A typed pipeline of encoding stages, from `dim_data`-dimensional raw data to
a phase-space representation:

    Y ─ transform ─ std_data ─ delay-embed ─ reducer_delay ─ reducer_phase ─ std_phase ─→ Z

`std_data`/`std_phase` are always active. Every other stage is `NoStage` when
absent, so `predict!` specializes to the exact pipeline at compile time.

# Type parameters
- `T`: element type (e.g. `Float32`, `Float64`)
- `A0`: per-variable data transform ([`RowTransform`](@ref) or `NoStage`)
- `R0`: per-variable reducer (`DelayReducer{T,R}` or `NoStage`)
- `S1`: z-score between the two reducers (`ZScoreTransform` or `NoStage`)
- `R1`: phase reducer (`PhaseReducer{T,R}` or `NoStage`)

# Fields
- `d`, `τ`: delay dimension and lag, one entry per input variable; `d[i] = 1` is one row
  (`τ[i] = 1` there)
- `dim_data`: ambient input dimension (rows of `Y`)
- `dim_phase`: cached output dimension of `predict`
- `transform`, `std_data`, `reducer_delay`, `std_delay`, `reducer_phase`,
  `std_phase`: the stages. `std_delay` is fit only when a `reducer_delay` ran
  *and* a `reducer_phase` follows.
"""
struct Encoder{T <: AbstractFloat, A0, R0, S1, R1}
    d::Vector{Int}
    τ::Vector{Int}
    dim_data::Int
    dim_phase::Int

    transform::A0
    std_data::ZScoreTransform{T, Vector{T}}
    reducer_delay::R0
    std_delay::S1
    reducer_phase::R1
    std_phase::ZScoreTransform{T, Vector{T}}

    function Encoder{T}(
            d::Vector{Int},
            τ::Vector{Int},
            dim_data::Int,
            dim_phase::Int,
            transform::A0,
            std_data::ZScoreTransform{T, Vector{T}},
            reducer_delay::R0,
            std_delay::S1,
            reducer_phase::R1,
            std_phase::ZScoreTransform{T, Vector{T}}
    ) where {T <: AbstractFloat, A0, R0, S1, R1}
        dim_data > 0 || throw(ArgumentError("dim_data must be positive, got $dim_data"))
        dim_phase > 0 || throw(ArgumentError("dim_phase must be positive, got $dim_phase"))
        length(d) == dim_data || throw(DimensionMismatch(
            "d has $(length(d)) entries, expected dim_data = $dim_data"))
        length(τ) == dim_data || throw(DimensionMismatch(
            "τ has $(length(τ)) entries, expected dim_data = $dim_data"))
        all(>(0), d) || throw(ArgumentError("every entry of d must be positive, got $d"))
        all(>(0), τ) || throw(ArgumentError("every entry of τ must be positive, got $τ"))

        return new{T, A0, R0, S1, R1}(
            d, τ, dim_data, dim_phase,
            transform, std_data, reducer_delay, std_delay, reducer_phase, std_phase
        )
    end
end

# `enc` with its data transform removed: it encodes data that is already in transformed
# units (`u`), as the rollout's buffers are. See `Dynamics`.
function _untransformed(enc::Encoder{T}) where {T}
    Encoder{T}(enc.d, enc.τ, enc.dim_data, enc.dim_phase, _NO,
        enc.std_data, enc.reducer_delay, enc.std_delay, enc.reducer_phase, enc.std_phase)
end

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
    delay_rows(d) -> Int

Number of rows produced by delay embedding: variable `i` expands to `d[i]` lagged copies.
"""
delay_rows(d::AbstractVector{Int}) = sum(d; init = 0)

"""
    delay_window(d, τ) -> Int

Number of input time points needed to produce one delay-embedded column —
the minimum buffer width [`predict_step!`](@ref) consumes. For per-variable
`d`/`τ`, this is the deepest window across every delayed variable; shallower
variables use a sub-range of it (see [`delay_embed!`](@ref)). Return `1`
when every `d[i] = 1`.
"""
delay_window(d::Int, τ::Int) = (d - 1) * τ + 1
function delay_window(d::AbstractVector{Int}, τ::AbstractVector{Int})
    isempty(d) ? 1 : maximum(delay_window(di, τi) for (di, τi) in zip(d, τ))
end

"""
    _var_row_spans(vars, outdims, d) -> Vector{UnitRange{Int}}

Row span (into the `reducer_delay`-stage matrix) contributed by each
original variable: `outdims[k]` if reduced (`i = vars[k]`), else `d[i]`. Pass
`vars = outdims = Int[]` when there is no `reducer_delay` stage.
"""
function _var_row_spans(vars::Vector{Int}, outdims::Vector{Int}, d::Vector{Int})
    spans = Vector{UnitRange{Int}}(undef, length(d))
    row = 1
    ri = 1
    @inbounds for i in eachindex(d)
        if ri ≤ length(vars) && vars[ri] == i
            w = outdims[ri]
            ri += 1
        else
            w = d[i]
        end
        spans[i] = row:(row + w - 1)
        row += w
    end
    return spans
end

"""
    _merge_var_ranges(spans, var_idxs) -> Vector{UnitRange{Int}}

Fold `spans[var_idxs]` into maximal contiguous row ranges. `var_idxs` must be
sorted and unique (as produced by `_parse_vars`).
"""
function _merge_var_ranges(spans::Vector{UnitRange{Int}}, var_idxs::Vector{Int})
    isempty(var_idxs) && return UnitRange{Int}[]
    ranges = UnitRange{Int}[]
    start = spans[var_idxs[1]].start
    stop = spans[var_idxs[1]].stop
    @inbounds for k in 2:length(var_idxs)
        if var_idxs[k] == var_idxs[k - 1] + 1
            stop = spans[var_idxs[k]].stop
        else
            push!(ranges, start:stop)
            start = spans[var_idxs[k]].start
            stop = spans[var_idxs[k]].stop
        end
    end
    push!(ranges, start:stop)
    return ranges
end

## Unreduced-variable detection (feeds Propagator's extend_phase de-duplication) ##

_vars_reduced_delay(::NoStage) = Int[]
_vars_reduced_delay(dr::DelayReducer) = dr.vars_reduced_delay
_outdims_reduced_delay(::NoStage) = Int[]
_outdims_reduced_delay(dr::DelayReducer) = dr.outdims

_span_unreduced(::NoStage, ::UnitRange{Int}) = true
function _span_unreduced(pr::PhaseReducer, span::UnitRange{Int})
    any(r -> span.start ≥ r.start && span.stop ≤ r.stop, pr.pos_passthrough)
end

"""
    _vars_unreduced(enc::Encoder) -> Vector{Int}

Original variable indices whose contribution to `enc`'s phase output `Z` is
entirely raw/passthrough. Used by `Propagator(emb, y; extend_phase=true)`
(see [`_vars_reduced`](@ref), `propagation/types.jl`) to avoid prepending a
variable that already appears raw inside `emb.z`.
"""
function _vars_unreduced(enc::Encoder)
    vars_reduced_delay = _vars_reduced_delay(enc.reducer_delay)
    outdims_reduced_delay = _outdims_reduced_delay(enc.reducer_delay)
    spans = _var_row_spans(vars_reduced_delay, outdims_reduced_delay, enc.d)
    return filter(
        v -> v ∉ vars_reduced_delay && _span_unreduced(enc.reducer_phase, spans[v]), 1:enc.dim_data)
end

"""
    _vars_reduced(enc::Encoder) -> Vector{Int}

The variables reduced by either reducer: the complement of [`_vars_unreduced`](@ref), the subset
`Propagator(emb, y; extend_phase=true)` prepends alongside `emb.z`.
"""
_vars_reduced(enc::Encoder) = sort(setdiff(1:enc.dim_data, _vars_unreduced(enc)))

## Seasonal clock rows ##

_vars_seasonal(enc::Encoder) = _vars_seasonal(enc.reducer_delay)
_vars_seasonal(::NoStage) = Int[]
function _vars_seasonal(dr::DelayReducer)
    dr.vars_reduced_delay[findall(r -> r isa SeasonalFeatures, dr.reducers)]
end

# `(row, increment)` of every Seasonal clock row of `enc`
_clock_increments(enc::Encoder{T}) where {T} = _clock_increments(T, enc.reducer_delay)
_clock_increments(::Type{T}, ::NoStage) where {T} = Tuple{Int, T}[]
function _clock_increments(::Type{T}, dr::DelayReducer) where {T}
    Tuple{Int, T}[(v, r.increment)
                  for (v, r) in zip(dr.vars_reduced_delay, dr.reducers)
                  if r isa SeasonalFeatures]
end

## UMAP usage detection ##

# UMAP.jl's `transform` runs NearestNeighborDescent's `@threads :static` search for 4096 or
# more training points, which Base forbids nested or concurrent. A `NadarayaWatson` never calls
# its inner reducer.
_stage_uses_umap(::NoStage) = false
# Runtime check, not type-parameter dispatch: `DelayReducer{T,R}`'s `R` can be a small
# Union across mixed reducer specs, where a parametric check would miss a UMAP reducer.
function _stage_uses_umap(dr::DelayReducer)
    any(r -> r isa UMAP.UMAPResult || r isa ConsensusUMAP, dr.reducers)
end
function _stage_uses_umap(pr::PhaseReducer)
    any(r -> r isa UMAP.UMAPResult || r isa ConsensusUMAP, pr.reducers)
end

"""
    uses_umap(enc::Encoder) -> Bool

True if any pipeline stage calls UMAP at predict time (a [`SurrogateReducer`](@ref) over
UMAP does not). Callers that thread the encoder must disable parallelism in that case.
"""
function uses_umap(enc::Encoder)
    _stage_uses_umap(enc.reducer_delay) || _stage_uses_umap(enc.reducer_phase)
end

## ConsensusUMAP / ConsensusPaCMAP reducer extension ##
# Defined here, not above, since these types live in a submodule loaded later.
_reducer_outdim(model::ConsensusUMAP) = outdim(model)
_reducer_outdim(model::ConsensusPaCMAP) = outdim(model)
