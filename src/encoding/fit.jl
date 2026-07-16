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
    PCAReducer(; n_components=nothing, pratio=0.9, min_components=2, kwargs=NamedTuple())

PCA reduction. `n_components` sets the output dimension (`maxoutdim`); when it is
`nothing`, `pratio` (explained-variance ratio) selects it. Either way, the output is
floored to at least `min_components` dimensions (with a `@warn`) — pass
`min_components=1` to allow a 1-D (or lower-than-default) output. Extra `kwargs` are
forwarded to `MultivariateStats.fit(PCA, …)`.
"""
struct PCAReducer <: Reducer
    n_components::Union{Nothing, Int}
    pratio::Float64
    min_components::Int
    kwargs::NamedTuple
end
function PCAReducer(; n_components::Union{Nothing, Int} = nothing, pratio::Real = 0.9,
        min_components::Int = 2, kwargs::NamedTuple = NamedTuple())
    min_components ≥ 1 ||
        throw(ArgumentError("min_components must be ≥ 1, got $min_components"))
    PCAReducer(n_components, Float64(pratio), min_components, kwargs)
end

"""
    UMAPReducer(; n_components=nothing, pratio=0.9, n_neighbors=32, min_components=2,
                kwargs=NamedTuple())

Consensus-UMAP reduction. When `n_components` is `nothing`, the output dimension is
estimated from a preliminary PCA at variance ratio `pratio`. Either way, the output is
floored to at least `min_components` dimensions (with a `@warn`) — pass
`min_components=1` to allow a 1-D (or lower-than-default) output. Extra `kwargs` are
forwarded to `fit(ConsensusUMAP, …)`.
"""
struct UMAPReducer <: Reducer
    n_components::Union{Nothing, Int}
    pratio::Float64
    n_neighbors::Int
    min_components::Int
    kwargs::NamedTuple
end
function UMAPReducer(; n_components::Union{Nothing, Int} = nothing, pratio::Real = 0.9,
        n_neighbors::Int = 32, min_components::Int = 2, kwargs::NamedTuple = NamedTuple())
    min_components ≥ 1 ||
        throw(ArgumentError("min_components must be ≥ 1, got $min_components"))
    UMAPReducer(n_components, Float64(pratio), n_neighbors, min_components, kwargs)
end

"""
    DMapReducer(; n_components=nothing, pratio=0.9, n_neighbors=32,
                kernel=VariableBandwidth(), min_components=2, kwargs=NamedTuple())

Diffusion-map reduction. When `n_components` is `nothing`, the output dimension is
estimated from a preliminary PCA at variance ratio `pratio`. Either way, the output is
floored to at least `min_components` dimensions (with a `@warn`) — pass
`min_components=1` to allow a 1-D (or lower-than-default) output. `kernel` selects the
diffusion kernel ([`DiffusionKernel`](@ref)). Extra `kwargs` are forwarded to
`fit(DiffusionMap, …)`.
"""
struct DMapReducer <: Reducer
    n_components::Union{Nothing, Int}
    pratio::Float64
    n_neighbors::Int
    kernel::DiffusionKernel
    min_components::Int
    kwargs::NamedTuple
end
function DMapReducer(; n_components::Union{Nothing, Int} = nothing, pratio::Real = 0.9,
        n_neighbors::Int = 32, kernel::DiffusionKernel = VariableBandwidth(),
        min_components::Int = 2, kwargs::NamedTuple = NamedTuple())
    min_components ≥ 1 ||
        throw(ArgumentError("min_components must be ≥ 1, got $min_components"))
    DMapReducer(n_components, Float64(pratio), n_neighbors, kernel, min_components, kwargs)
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

# Floor a selected component count `nc` to `spec.min_components`, @warn'ing when it kicks in.
# `available` is the input dimension (size(B, 1)); the floor can't exceed it. Returns the
# (possibly raised) count — equal to `nc` when no flooring was needed. Shared by
# _reducer_nc (UMAP/DMap) and _fit_one_reducer(::PCAReducer) so the warn/clamp logic and
# message text stay in one place.
function _floor_nc(spec::Reducer, nc::Int, available::Int)
    nc ≥ spec.min_components && return nc
    cap = min(spec.min_components, available)
    @warn "$(nameof(typeof(spec))) selected $nc component(s) " *
          "(min_components=$(spec.min_components)); flooring to $cap" *
          (cap < spec.min_components ?
           " — the requested min_components exceeds the available $available input " *
           "dimension(s)." :
           " — pass min_components=1 to allow a lower-dimensional (even 1-D) output.")
    return cap
end

# Output dimension for UMAP/DMap: explicit n_components, else a preliminary PCA estimate.
# Either way, floored to spec.min_components (@warn'd) — see _fit_one_reducer(::PCAReducer)
# below for why this can't just be folded into the `fit(PCA; pratio=...)` call above.
#
# NOTE: an earlier version of this replaced the `fit(PCA, ...)` call below with a
# hand-rolled `eigvals`/`svdvals`-only cutoff to avoid computing the (here, discarded)
# projection matrix. Reverted after adversarial review: for this domain's typical block
# sizes (small `d`, larger `n`), the covariance-matrix formation both versions perform
# dominates the cost — the eigenvector computation this was meant to skip is not the
# bottleneck — so the rewrite bought no measurable speedup while adding real fragility
# (it silently re-derives `MultivariateStats`'s unexported cumulative-variance cutoff
# semantics, which could diverge on a future MultivariateStats release). Not worth it.
function _reducer_nc(spec::Reducer, B)
    nc = spec.n_components === nothing ?
         size(MultivariateStats.fit(MultivariateStats.PCA, B; pratio = spec.pratio), 2) :
         spec.n_components
    return _floor_nc(spec, nc, size(B, 1))
end

# Fit one reducer on a data block. `fit(PCA; maxoutdim=k, pratio=p)` (both given) caps at
# min(k, pratio-selected-count) — a ceiling, not a floor — so min_components can't be
# enforced within a single fit call; fit once (as `_pca_kw` already would), and only if the
# result undershoots the floor, refit with `maxoutdim` forced. The refit both strips any
# caller-supplied `pratio` out of `spec.kwargs` (via a public-API NamedTuple comprehension —
# not an unexported Base internal) *and* pins `pratio = 1.0`, so neither a `kwargs.pratio`
# nor MultivariateStats' default `pratio = 0.99` variance cutoff can re-cap the output back
# below the floor — the refit yields exactly `cap` components up to the block's numerical
# rank (a genuinely rank-deficient block can still deliver fewer; PCA cannot manufacture
# components past its rank). Mirrors the VBDM pilot-bandwidth floor precedent
# (DiffusionMaps/fit.jl): detect degenerate, refit with a @warn, pay the retry cost only
# when it's actually needed.
function _fit_one_reducer(spec::PCAReducer, B)
    M = MultivariateStats.fit(PCA, B; _pca_kw(spec)...)
    p = size(M, 2)
    cap = _floor_nc(spec, p, size(B, 1))
    cap == p && return M
    kw = NamedTuple(k => v for (k, v) in pairs(spec.kwargs) if k !== :pratio)
    return MultivariateStats.fit(PCA, B; kw..., maxoutdim = cap, pratio = 1.0)
end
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
        vars::Vector{Int},
        dim_data::Int,
        d::Int,
        spec::Reducer
) where {T <: AbstractFloat}
    if isempty(vars)
        return _NO, copy(X)
    end
    if d ≤ 1
        @warn "reducer_delay needs a delay window d > 1 to reduce (got d=$d); skipping — " *
              "delayed variables are kept at their raw (unreduced) value."
        return _NO, copy(X)
    end
    blocks = _extract_delay_blocks(X, delay, vars, dim_data, d)
    reducers = [_fit_one_reducer(spec, B) for B in blocks]
    dr = DelayReducer(T, delay, vars, reducers)
    Z_out = _apply_delay_reducer_alloc(dr, X, d, dim_data)
    return dr, Z_out
end

"""
    _fit_phase_reducer(Z_in, spec, sel_ranges, rest_ranges) -> (PhaseReducer or NoStage, Z)

Fit `spec` on the rows of `Z_in` named by `sel_ranges` (gathered into one contiguous block
only when fragmented across >1 run — a single run is fed directly as a view, no copy) and
reassemble `Z = vcat(reduced_block, passthrough rows named by rest_ranges in order)`. Skips
fitting (returns `NoStage`, `Z_in` unchanged) when the pooled selection has 0 rows — an
explicit `vars_phase=[]`, silently, matching the `delay=nothing`/`vars_delay=[]` precedent
elsewhere — or exactly 1 row, with a `@warn` in that case since reducing a single row to
fewer dimensions is meaningless and, unlike an empty selection, isn't something the caller
deliberately asked for.
"""
function _fit_phase_reducer(
        Z_in::AbstractMatrix{T}, spec::Reducer,
        sel_ranges::Vector{UnitRange{Int}}, rest_ranges::Vector{UnitRange{Int}}
) where {T <: AbstractFloat}
    nsel = sum(length, sel_ranges; init = 0)
    if nsel == 0
        return _NO, copy(Z_in)
    end
    if nsel == 1
        @warn "reducer_phase needs more than 1 pooled row to reduce (got 1); skipping — " *
              "the selected variable is kept at its raw (unreduced) value."
        return _NO, copy(Z_in)
    end
    n = size(Z_in, 2)
    Zsel = length(sel_ranges) == 1 ? view(Z_in, only(sel_ranges), :) :
           _gather_ranges!(Matrix{T}(undef, nsel, n), Z_in, sel_ranges)
    reducer = _fit_one_reducer(spec, Zsel)
    pr = PhaseReducer(T, reducer, sel_ranges, rest_ranges)

    outdim_r = pr.outdim
    rrows = outdim_r + sum(length, rest_ranges; init = 0)
    Z = Matrix{T}(undef, rrows, n)
    copyto!(view(Z, 1:outdim_r, :), MultivariateStats.predict(reducer, Zsel))
    _gather_ranges!(view(Z, (outdim_r + 1):rrows, :), Z_in, rest_ranges)
    return pr, Z
end

function _extract_delay_blocks(
        X::AbstractMatrix{T}, delay::Vector{Int}, vars::Vector{Int}, dim_data::Int, d::Int
) where {T}
    blocks = Vector{Matrix{T}}(undef, length(vars))
    row = 1
    vi = 1
    ri = 1
    @inbounds for i in 1:dim_data
        if vi ≤ length(delay) && delay[vi] == i
            if ri ≤ length(vars) && vars[ri] == i
                blocks[ri] = Matrix{T}(view(X, row:(row + d - 1), :))
                ri += 1
            end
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

"""
    _normalise_vars(vars, base_vec, var_name, base_name) -> Vector{Int}

Normalize a `vars_delay`/`vars_phase` selector: `nothing` means "everything in
`base_vec`" (today's all-or-nothing default, preserved exactly); otherwise sorts,
dedupes, and requires the result to be a subset of `base_vec` (`vars_delay ⊆ delay`,
`vars_phase ⊆ 1:dim_data`). `var_name`/`base_name` are only used for the error message.
"""
function _normalise_vars(
        vars, base_vec::Vector{Int}, var_name::AbstractString, base_name::AbstractString
)
    isnothing(vars) && return copy(base_vec)
    v = vars isa Int ? [vars] : sort(unique(Int.(vars)))
    issubset(v, base_vec) ||
        throw(ArgumentError("$var_name must be a subset of $base_name, got $v"))
    return v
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
- `vars_delay::Union{Nothing,Int,AbstractVector{Int}}=nothing`: which of the `delay`-embedded
  variables actually get reduced by `reducer_delay`. `nothing` (default) reduces every
  variable in `delay` — today's all-or-nothing behavior. Must be a subset of `delay`; the
  rest of `delay` stays as raw `d`-row delay windows. Ignored (with a `@warn`) if
  `reducer_delay` is `nothing`.
- `reducer_phase::Union{Nothing,Reducer}=PCAReducer()`: reduction pooling the rows named by
  `vars_phase` (default: everything) into phase space. Same spec types as `reducer_delay`.
- `vars_phase::Union{Nothing,Int,AbstractVector{Int}}=nothing`: which *original* `1:dim_data`
  variables get pooled into the single `reducer_phase` call. `nothing` (default) pools
  every variable — today's "one global reducer" behavior. Variables not selected pass
  through unchanged at whatever width they already have (1 row if never delayed, `d` rows
  if delayed-but-not-reduced, or the `reducer_delay` outdim if delayed-and-reduced).
  Ignored (with a `@warn`) if `reducer_phase` is `nothing`.
"""
function _fit_embedding(
        Y::AbstractMatrix{T},
        d::Int,
        τ::Int = 1;
        delay::Union{Nothing, Int, AbstractVector{Int}} = 1:size(Y, 1),
        asinh::Bool = false,
        reducer_delay::Union{Nothing, Reducer} = nothing,
        vars_delay::Union{Nothing, Int, AbstractVector{Int}} = nothing,
        reducer_phase::Union{Nothing, Reducer} = PCAReducer(),
        vars_phase::Union{Nothing, Int, AbstractVector{Int}} = nothing
) where {T <: AbstractFloat}
    dim_data = size(Y, 1)
    N = size(Y, 2)
    n = N - (d - 1) * τ
    n > 0 || throw(ArgumentError("Y must have more than (d-1)τ = $((d - 1) * τ) columns"))

    vars_delay !== nothing && isnothing(reducer_delay) && @warn "vars_delay was given but " *
        "reducer_delay is `nothing` — ignoring vars_delay, nothing to reduce."
    vars_phase !== nothing && isnothing(reducer_phase) && @warn "vars_phase was given but " *
        "reducer_phase is `nothing` — ignoring vars_phase, nothing to reduce."

    delay_vec = _normalise_delay(delay, dim_data)
    vars_delay_vec = _normalise_vars(vars_delay, delay_vec, "vars_delay", "delay")

    s0, Y_std = _fit_std(Y)
    a0 = asinh ? _ASINH : _NO
    apply!(Y_std, a0, Y_std)

    drows = delay_rows(dim_data, delay_vec, d)
    X = Matrix{T}(undef, drows, n)
    delay_embed!(X, Y_std, d, τ, delay_vec)

    r0, Z_delay = isnothing(reducer_delay) ? (_NO, copy(X)) :
                  _fit_delay_reducer(X, delay_vec, vars_delay_vec, dim_data, d, reducer_delay)

    # Standardize between the delay reducer and the phase reducer, but only when it
    # earns its keep: a delay reduction actually happened (`r0` is a real reducer, not
    # NoStage — which also covers the empty-`vars_delay` and `d≤1` cases) AND a phase
    # reducer follows (otherwise the mandatory `std_phase` below already standardizes this
    # data).
    s1, Z_delay = (r0 isa DelayReducer && !isnothing(reducer_phase)) ?
                  _fit_std(Z_delay) : (_NO, Z_delay)

    r1, Z_phase = if isnothing(reducer_phase)
        (_NO, copy(Z_delay))
    else
        r0_vars = r0 isa DelayReducer ? r0.vars : Int[]
        r0_outdims = r0 isa DelayReducer ? r0.outdims : Int[]
        vars_phase_vec = _normalise_vars(vars_phase, collect(1:dim_data), "vars_phase", "1:dim_data")
        spans = _var_row_spans(dim_data, delay_vec, r0_vars, r0_outdims, d)
        sel_ranges = _merge_var_ranges(spans, vars_phase_vec)
        rest_ranges = _merge_var_ranges(spans, sort(setdiff(1:dim_data, vars_phase_vec)))
        _fit_phase_reducer(Z_delay, reducer_phase, sel_ranges, rest_ranges)
    end

    s2, Z_final = _fit_std(Z_phase)

    dim_phase = size(Z_final, 1)
    enc = Encoder{T}(d, τ, dim_data, delay_vec, dim_phase, s0, a0, r0, s1, r1, s2)

    return Embedding(enc, StateSpaceSet(Matrix{T}(transpose(Z_final))))
end

predict(emb::Embedding, y::_Input) = predict(emb.encoder, y)
predict(emb::Embedding, y::AbstractVector{<:Real}) = predict(emb.encoder, y)
