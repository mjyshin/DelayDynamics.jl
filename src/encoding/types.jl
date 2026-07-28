## NoStage ##

"""
    NoStage

Sentinel singleton for a "skipped" pipeline stage. When an `Encoder` field has type
`NoStage`, the corresponding `apply!` compiles away to a memcpy. It compiles to a
no-op when the buffer aliases the input. There is no branch and no allocation.

A concrete singleton type (instead of `Nothing`) keeps the `Encoder` field
*type-stable* even when stages are absent. Methods dispatch on `::NoStage` directly.
"""
struct NoStage end

const _NO = NoStage()

## AsinhStage ##

"""
    AsinhStage

Sentinel singleton for an active elementwise `asinh` stage. It applies to the
(already z-scored) raw data right after `std_data`. The `Encoder`'s `asinh_data` field
holds either `AsinhStage()` or `NoStage()`. This is the same zero-cost-dispatch
convention as [`NoStage`](@ref) elsewhere in the pipeline.
"""
struct AsinhStage end

const _ASINH = AsinhStage()

## DelayReducer ##

"""
    DelayReducer{T, R}

A per-variable dimensionality reducer applied to a subset of input rows after delay
embedding. `delay` lists every row that was delay-embedded (`d[i]` rows each, `d`
aligned with `delay`). `vars` (⊆ `delay`) lists the subset that is actually reduced.
Each entry of `vars` has one fitted reducer. When every `vars_delay` entry uses the same
`reducer_delay` spec (the common case), `R` is one concrete type and Julia generates a
single specialized inner loop for the whole sweep — same as [`PhaseReducer`](@ref), `R`
can also become a small `Union` of concrete types when `vars_delay` entries use
different reducer specs; this is tolerated by the type system (`predict`/
`_reducer_outdim` dispatch resolves correctly per-element regardless), at the cost of
the inner loop union-splitting rather than fully specializing. Delayed variables in
`delay` but not in `vars` pass through as raw `d[i]`-row blocks (see
[`apply_delay_reducer!`](@ref)).

`R` is typically `PCA{T}`, `DiffusionMap{T}`, or `UMAP.UMAPResult`.
"""
struct DelayReducer{T <: AbstractFloat, R}
    delay::Vector{Int}
    vars::Vector{Int}
    reducers::Vector{R}
    outdims::Vector{Int}    # outdim of each reducer, cached for layout math

    function DelayReducer{T, R}(
            delay::Vector{Int}, vars::Vector{Int}, reducers::Vector{R}) where {T, R}
        length(vars) == length(reducers) ||
            throw(DimensionMismatch("vars and reducers must have equal length"))
        issubset(vars, delay) ||
            throw(ArgumentError("vars must be a subset of delay"))
        outdims = Int[_reducer_outdim(r) for r in reducers]
        return new{T, R}(delay, vars, reducers, outdims)
    end
end
function DelayReducer(::Type{T}, delay::Vector{Int}, vars::Vector{Int},
        reducers::Vector{R}) where {T <: AbstractFloat, R}
    DelayReducer{T, R}(delay, vars, reducers)
end

## PhaseReducer ##

"""
    PhaseReducer{T, R}

Dimensionality reduction applied to one or more independently-pooled, disjoint subsets
("groups") of rows of the post-delay-reduction matrix. `sel_ranges[k]` gives the row
ranges (into that matrix) pooled and fed to `reducers[k]`. `rest_ranges` gives the row
ranges (shared across all groups) that pass through unchanged. This is the complement of
every group's union. `outdims[k]` caches `reducers[k]`'s output width; `outdim` caches
the total output width. `MultivariateStats.predict`'s return type isn't inferrable. So
every consumer of its output size must read these `Int` fields, not
`size(predict(...), 1)`. Otherwise the resulting `Any` poisons the downstream view/range
arithmetic in `apply_phase_reducer!`/`apply_phase_reducer_step!` with dynamic dispatch on
every call (same reasoning as `DelayReducer.outdims`). The output layout is
`vcat(predict(reducers[1], ...), ..., predict(reducers[end], ...), passthrough rows in
original variable order)` — see [`apply_phase_reducer!`](@ref). The common single-group
case (the default: every variable pooled into one reducer) is
`sel_ranges = [[full_width_range]]`, `reducers = [reducer]`, `rest_ranges = []`. This has
the same structural cost as before, with one extra `Vector` nesting level.
"""
struct PhaseReducer{T <: AbstractFloat, R}
    sel_ranges::Vector{Vector{UnitRange{Int}}}
    reducers::Vector{R}
    outdims::Vector{Int}
    rest_ranges::Vector{UnitRange{Int}}
    outdim::Int

    function PhaseReducer{T, R}(sel_ranges::Vector{Vector{UnitRange{Int}}}, reducers::Vector{R},
            rest_ranges::Vector{UnitRange{Int}}) where {T, R}
        length(sel_ranges) == length(reducers) ||
            throw(DimensionMismatch("sel_ranges and reducers must have equal length"))
        outdims = Int[_reducer_outdim(r) for r in reducers]
        outdim = sum(outdims; init = 0) + sum(length, rest_ranges; init = 0)
        new{T, R}(sel_ranges, reducers, outdims, rest_ranges, outdim)
    end
end
function PhaseReducer(::Type{T}, sel_ranges::Vector{Vector{UnitRange{Int}}},
        reducers::Vector{R}, rest_ranges::Vector{UnitRange{Int}}) where {T <: AbstractFloat, R}
    PhaseReducer{T, R}(sel_ranges, reducers, rest_ranges)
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

`A0` is either `AsinhStage` or `NoStage`. `R0`/`R1` are either a concrete fitted reducer or
`NoStage`. The type parameters let Julia specialize `predict!` to the exact pipeline at
compile time. `std_data` and `std_phase` are always active `ZScoreTransform` stages.

# Type parameters
- `T`: element type (e.g. `Float32`, `Float64`)
- `A0`: optional elementwise data transform (`AsinhStage` or `NoStage`)
- `R0`: per-variable reducer (`DelayReducer{T,R}` or `NoStage`)
- `R1`: phase reducer (`PhaseReducer{T,R}` or `NoStage`)

# Fields
- `d`, `τ`: delay-embedding dimension and lag, one entry per element of `delay` (a
  uniform scalar input broadcasts to every entry — today's default)
- `dim_data`: number of input rows (ambient data dimension)
- `delay`: indices of rows that get delay-embedded. Non-`delay` rows pass through as 1×n′
- `dim_phase`: cached phase-space dimension (output rows of `predict`)
- `std_data`, `asinh_data`, `reducer_delay`, `std_delay`, `reducer_phase`, `std_phase`: the
  stages. `asinh_data` is `AsinhStage()` only when `Embedding(...; asinh=true)` was used.
  `std_delay` z-scores the per-variable-reduced representation. It is only fit (else
  `NoStage`) when a `reducer_delay` was applied *and* a `reducer_phase` follows.
"""
struct Encoder{T <: AbstractFloat, A0, R0, S1, R1}
    d::Vector{Int}
    τ::Vector{Int}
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
            d::Vector{Int},
            τ::Vector{Int},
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
        dim_data > 0 || throw(ArgumentError("dim_data must be positive, got $dim_data"))
        dim_phase > 0 || throw(ArgumentError("dim_phase must be positive, got $dim_phase"))
        all(1 .≤ delay .≤ dim_data) ||
            throw(ArgumentError("every delay index must satisfy 1 ≤ v ≤ $dim_data"))
        issorted(delay) && allunique(delay) ||
            throw(ArgumentError("delay must be sorted and unique"))
        length(d) == length(delay) || throw(DimensionMismatch(
            "d has $(length(d)) entries, expected length(delay) = $(length(delay))"))
        length(τ) == length(delay) || throw(DimensionMismatch(
            "τ has $(length(τ)) entries, expected length(delay) = $(length(delay))"))
        all(>(0), d) || throw(ArgumentError("every entry of d must be positive, got $d"))
        all(>(0), τ) || throw(ArgumentError("every entry of τ must be positive, got $τ"))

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

Rows in `delay` are expanded into `d` lagged copies each (one row each; `d` a uniform
scalar, or an `AbstractVector{Int}` aligned with `delay` for a per-variable window
depth). Rows not in `delay` pass through as a single row. Total =
`sum(d) + (dim_data - length(delay))` (`d * length(delay) + ...` in the uniform-scalar
case).
"""
function delay_rows(dim_data::Int, delay::AbstractVector{Int}, d::Int)
    d * length(delay) + (dim_data - length(delay))
end
function delay_rows(dim_data::Int, delay::AbstractVector{Int}, d::AbstractVector{Int})
    sum(d; init = 0) + (dim_data - length(delay))
end

"""
    delay_window(d, τ) -> Int

Number of input time points needed to produce ONE delay-embedded column. This is the
minimum buffer width consumed by `predict_step!`. For per-variable `d`/`τ`
(`AbstractVector{Int}`, aligned with `delay`), this is the *maximum* window across every
delayed variable — the shared raw-data buffer must be sized for the variable that needs
the deepest history; variables with a smaller window simply use a sub-range of it (see
[`delay_embed!`](@ref)). `= 1` when `d`/`τ` is empty (no delay embedding at all).
"""
delay_window(d::Int, τ::Int) = (d - 1) * τ + 1
function delay_window(d::AbstractVector{Int}, τ::AbstractVector{Int})
    isempty(d) ? 1 : maximum(delay_window(di, τi) for (di, τi) in zip(d, τ))
end

"""
    _var_row_spans(dim_data, delay, vars, outdims, d) -> Vector{UnitRange{Int}}

Row span (into the matrix produced by the `reducer_delay` stage) contributed by each
original variable `1:dim_data`. The width is `1` if the variable is not in `delay`
(never delayed), `d[vi]` if it is in `delay` but not in `vars` (delayed, not reduced,
`vi` its position in `delay`), or `outdims[k]` if it is in `vars` (delayed and reduced,
`k` its position in `vars`). Pass `vars = outdims = Int[]` when there is no
`reducer_delay` stage — every delayed variable then gets width `d[vi]`.

Used once at fit time to translate a `vars_phase` selection (indices into `1:dim_data`)
into row ranges of the pre-`reducer_phase` matrix.
"""
function _var_row_spans(
        dim_data::Int, delay::Vector{Int}, vars::Vector{Int},
        outdims::Vector{Int}, d::Vector{Int}
)
    spans = Vector{UnitRange{Int}}(undef, dim_data)
    row = 1
    vi = 1
    ri = 1
    @inbounds for i in 1:dim_data
        if vi ≤ length(delay) && delay[vi] == i
            if ri ≤ length(vars) && vars[ri] == i
                w = outdims[ri]
                ri += 1
            else
                w = d[vi]
            end
            spans[i] = row:(row + w - 1)
            row += w
            vi += 1
        else
            spans[i] = row:row
            row += 1
        end
    end
    return spans
end

"""
    _merge_var_ranges(spans, var_idxs) -> Vector{UnitRange{Int}}

Fold `spans[var_idxs]` (in original-variable order) into maximal contiguous row ranges.
`spans` is built by a single forward walk over `1:dim_data`. So two variables adjacent in
*index* (`var_idxs[k+1] == var_idxs[k] + 1`) always have row-adjacent spans. This reduces
to merging consecutive-integer runs of `var_idxs`, independent of the widths in `spans`.
`var_idxs` must be sorted and unique (as produced by `_normalise_vars`).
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

_delay_reduced_vars(::NoStage) = Int[]
_delay_reduced_vars(dr::DelayReducer) = dr.vars
_delay_reduced_outdims(::NoStage) = Int[]
_delay_reduced_outdims(dr::DelayReducer) = dr.outdims

# A variable's post-reducer_delay row span (from `_var_row_spans`) is always either
# wholly inside one `sel_ranges` group's selection or wholly inside one `rest_ranges`
# element. It is never split across the two, since `_fit_phase_reducer` builds both from
# the same per-variable `spans`. So checking full containment against `rest_ranges` is
# sufficient.
_span_unreduced(::NoStage, ::UnitRange{Int}) = true
function _span_unreduced(pr::PhaseReducer, span::UnitRange{Int})
    any(r -> span.start ≥ r.start && span.stop ≤ r.stop, pr.rest_ranges)
end

"""
    _unreduced_vars(enc::Encoder) -> Vector{Int}

Original variable indices (subset of `1:enc.dim_data`) whose contribution to `enc`'s
phase output `Z` is entirely raw/passthrough. `reducer_delay` and `reducer_phase` never
touch these variables. Used by `Propagator(emb, y; extend_phase=true)` (see
[`_reduced_vars`](@ref) and its `vars_extend` mechanism, `propagation/types.jl`) to avoid
prepending a variable that already appears raw inside `emb.z`.
"""
function _unreduced_vars(enc::Encoder)
    dr_vars = _delay_reduced_vars(enc.reducer_delay)
    dr_outdims = _delay_reduced_outdims(enc.reducer_delay)
    spans = _var_row_spans(enc.dim_data, enc.delay, dr_vars, dr_outdims, enc.d)
    return filter(
        v -> v ∉ dr_vars && _span_unreduced(enc.reducer_phase, spans[v]), 1:enc.dim_data)
end

"""
    _reduced_vars(enc::Encoder) -> Vector{Int}

Complement of [`_unreduced_vars`](@ref) — the variable subset `Propagator(emb, y;
extend_phase=true)` prepends (raw, standardized) alongside `emb.z` as its `vars_extend`
(see `propagation/types.jl`'s `ExtendedData*Propagator`).
"""
_reduced_vars(enc::Encoder) = sort(setdiff(1:enc.dim_data, _unreduced_vars(enc)))

## UMAP usage detection ##

# UMAP's spectral init isn't thread-safe. Forecast loops must downgrade to serial
# execution when the encoder uses a UMAP reducer anywhere in the pipeline.
_stage_uses_umap(::NoStage) = false
# Runtime element check, not a type-parameter dispatch: `DelayReducer{T,R}`'s `R` can be
# a small `Union` when `vars_delay` entries use different reducer specs (see
# `DelayReducer`'s docstring), in which case `DelayReducer{T,Union{...}} <: DelayReducer{
# T,<:UMAP.UMAPResult}` is false even when a UMAP reducer is present among `dr.reducers`.
# A parametric-dispatch check would silently miss that case. Mirrors `PhaseReducer`'s
# check below, which has always been runtime-based.
_stage_uses_umap(dr::DelayReducer) =
    any(r -> r isa UMAP.UMAPResult || r isa ConsensusUMAP, dr.reducers)
_stage_uses_umap(pr::PhaseReducer) =
    any(r -> r isa UMAP.UMAPResult || r isa ConsensusUMAP, pr.reducers)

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
