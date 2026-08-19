## Embedding ##

"""
    Embedding{T<:AbstractFloat, Di, P}

A fitted encoder paired with its phase-space representation
`z = predict(encoder, y)`. The element type is unified to `T` for type
stability and to enable single-precision pipelines.

`z` is a `StateSpaceSet` — an ordered collection of fixed-dimensional points,
where each "point" is a time sample. Index `embedding.z[t]` to get an
`SVector{P, T}`. Index `embedding.z[:, j]` to get the `j`-th phase coordinate's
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
`AbstractMatrix` is also accepted. It is interpreted as `(dims × samples)`
and triggers a warning.

`d`/`τ` are each either a scalar `Int` (uniform embedding dimension/lag for every
delayed variable — the default) or an `AbstractVector{Int}` with one entry per element
of the normalized `delay` selection (a per-variable embedding dimension/lag). See
[`_fit_embedding`](@ref) for the full keyword reference.
"""
function Embedding(
        y::_Input, d::Union{Int, AbstractVector{Int}},
        τ::Union{Int, AbstractVector{Int}} = 1; kwargs...)
    _fit_embedding(_to_colmajor(y), d, τ; kwargs...)
end

function Embedding(
        y::AbstractVector{<:Real}, d::Union{Int, AbstractVector{Int}},
        τ::Union{Int, AbstractVector{Int}} = 1; kwargs...)
    _fit_embedding(reshape(y, 1, :), d, τ; kwargs...)
end

## Fitting helpers ##
#
# Each helper takes the data to fit on plus user options and returns a tuple
# `(stage, out)`. `stage` is either a concrete fitted stage or `NoStage()`.
# `out` is the data after applying that stage. This keeps fit and apply in sync.
#
# `_fit_std` itself lives in `utils.jl`. It is a plain numeric helper with no
# `Embedding`-specific coupling, shared with the propagator's `extend_phase` fitting.

## Reducer specs ##
#
# SciML/MLJ-style spec objects that select the dimensionality-reduction stage.
# Each bundles its own hyperparameters. Pass as `reducer_delay=…` /
# `reducer_phase=…`. Pass `nothing` to skip the stage.

"""
    Reducer

Supertype for dimensionality-reduction specs: [`PCAReducer`](@ref),
[`UMAPReducer`](@ref), [`DMapReducer`](@ref). `nothing` skips the reduction stage.
"""
abstract type Reducer end

# Reject `kwargs` keys that duplicate an explicit named field (e.g. `n_neighbors`), or
# that duplicate the *downstream* keyword a field maps to under a different name (e.g.
# `n_components` maps to `fit(PCA, ...)`'s `maxoutdim`). `_fit_one_reducer` either splats
# `spec.kwargs...` last, or merges it with the field-derived kwarg — either way, a
# duplicate key there would silently clobber the named field's value instead, with no
# error and no warning: two routes to the same knob, one of them winning silently. Called
# from constructors where a field name (or its downstream spelling) coincides with a valid
# `fit(...)` keyword, to force a single unambiguous route per parameter.
#
# `names` entries are either a bare `Symbol` (field name doubles as the downstream keyword
# name, e.g. `:n_neighbors`) or `field => downstream` (different spellings of the same
# knob, e.g. `:n_components => :maxoutdim`); either way, what's checked against `kwargs`
# is the downstream name, since that's the key that could actually collide.
function _check_no_kwargs_overlap(
        kwargs::NamedTuple, names::Union{Symbol, Pair{Symbol, Symbol}}...)
    as_pair(n::Symbol) = n => n
    as_pair(n::Pair{Symbol, Symbol}) = n
    dup = filter(p -> haskey(kwargs, p.second), map(as_pair, names))
    isempty(dup) && return nothing
    desc = join((p.first === p.second ? string(p.first) :
                 "$(p.first) (kwargs key :$(p.second))" for p in dup), ", ")
    throw(ArgumentError("kwargs=$(kwargs) duplicates the named field(s) $desc; " *
                         "pass $(join(first.(dup), ", ")) directly instead of via kwargs=(...)"))
end

"""
    PCAReducer(; n_components=nothing, pratio=0.9, min_components=2, kwargs=NamedTuple())

PCA reduction. `n_components` sets the output dimension (`maxoutdim`). When it is
`nothing`, `pratio` (explained-variance ratio) selects it instead. Either way, the
output is floored to at least `min_components` dimensions (with a `@warn`). Pass
`min_components=1` to allow a 1-D (or lower-than-default) output. Extra `kwargs` are
forwarded to `MultivariateStats.fit(PCA, …)`. If `n_components`/`pratio` is also passed as
its own keyword here, `kwargs` may not *additionally* re-specify it (as `maxoutdim`, the
downstream spelling of `n_components`, or as `pratio` itself) — that combination throws
`ArgumentError`, so there is exactly one route to each. Routing one of them through
`kwargs=(...)` alone (with the matching keyword left at its default) is fine.
"""
struct PCAReducer <: Reducer
    n_components::Union{Nothing, Int}
    pratio::Float64
    min_components::Int
    kwargs::NamedTuple
end
function PCAReducer(; n_components::Union{Nothing, Int} = nothing,
        pratio::Union{Nothing, Real} = nothing,
        min_components::Int = 2, kwargs::NamedTuple = NamedTuple())
    min_components ≥ 1 ||
        throw(ArgumentError("min_components must be ≥ 1, got $min_components"))
    # `nothing` means "not explicitly set" (see the matching comment on UMAPReducer).
    # `pratio`'s guard fires whenever *it itself* is explicitly set and duplicated in
    # kwargs, regardless of whether n_components is also set — not because pratio always
    # affects the fit (_pca_kw pins it to 1.0, unused, once n_components is set), but
    # because gating the guard on a third, unrelated argument would make the exact same
    # two-argument contradiction throw or not depending on something the caller may not
    # even be thinking about.
    guards = Union{Symbol, Pair{Symbol, Symbol}}[]
    n_components !== nothing && push!(guards, :n_components => :maxoutdim)
    pratio !== nothing && push!(guards, :pratio)
    _check_no_kwargs_overlap(kwargs, guards...)
    PCAReducer(n_components, Float64(something(pratio, 0.9)), min_components, kwargs)
end

"""
    UMAPReducer(; n_components=nothing, pratio=0.9, n_neighbors=nothing, n_consensus=1,
                n_median=1, min_components=2, kwargs=NamedTuple())

Consensus-UMAP reduction. When `n_components` is `nothing`, the output dimension is
estimated from a preliminary PCA at variance ratio `pratio`. Either way, the output is
floored to at least `min_components` dimensions (with a `@warn`). Pass
`min_components=1` to allow a 1-D (or lower-than-default) output. `n_neighbors`: k-NN
graph size passed to `fit(ConsensusUMAP, …)`. `nothing` (default) defers to `UMAP.jl`'s
own default (currently 15) — UMAP's `n_neighbors` is a fixed local/global-structure dial,
not a value that should scale with sample size (unlike [`DMapReducer`](@ref)'s).
`n_consensus`/`n_median`: forwarded to `fit(ConsensusUMAP, …)`'s stochasticity controls
(number of independent UMAP fits Procrustes-consensused, and number of `transform` calls
medianed per `predict`; see that docstring). Extra `kwargs` are forwarded to
`fit(ConsensusUMAP, …)` too (e.g. `metric` to pick the consensus metric). If
`n_neighbors`/`n_consensus`/`n_median` is also passed as its own keyword here, `kwargs`
may not *additionally* re-specify it — that combination throws `ArgumentError`, so there
is exactly one route to each. Routing one of them through `kwargs=(...)` alone (with the
matching keyword left at its default) is fine.
"""
struct UMAPReducer <: Reducer
    n_components::Union{Nothing, Int}
    pratio::Float64
    n_neighbors::Union{Nothing, Int}
    n_consensus::Int
    n_median::Int
    min_components::Int
    kwargs::NamedTuple
end
function UMAPReducer(; n_components::Union{Nothing, Int} = nothing, pratio::Real = 0.9,
        n_neighbors::Union{Nothing, Int} = nothing,
        n_consensus::Union{Nothing, Int} = nothing,
        n_median::Union{Nothing, Int} = nothing,
        min_components::Int = 2, kwargs::NamedTuple = NamedTuple())
    min_components ≥ 1 ||
        throw(ArgumentError("min_components must be ≥ 1, got $min_components"))
    # `nothing` here means "not explicitly set" (the field itself still resolves to a
    # concrete default below) — only flag an overlap for a field the caller actually
    # named, not for every field that merely has a default. Otherwise the kwargs=(...)
    # route would be rejected even when it's the *only* route used, which is not the
    # ambiguity this guards against.
    explicit = Tuple(n for (n, v) in ((:n_neighbors, n_neighbors), (:n_consensus, n_consensus),
        (:n_median, n_median)) if v !== nothing)
    _check_no_kwargs_overlap(kwargs, explicit...)
    UMAPReducer(n_components, Float64(pratio), n_neighbors,
        something(n_consensus, 1), something(n_median, 1), min_components, kwargs)
end

"""
    DMapReducer(; n_components=nothing, pratio=0.9, n_neighbors=nothing,
                kernel=VariableBandwidth(), min_components=2, kwargs=NamedTuple())

Diffusion-map reduction. When `n_components` is `nothing`, the output dimension is
estimated from a preliminary PCA at variance ratio `pratio`. Either way, the output is
floored to at least `min_components` dimensions (with a `@warn`). Pass
`min_components=1` to allow a 1-D (or lower-than-default) output. `kernel` selects the
diffusion kernel ([`DiffusionKernel`](@ref)). `n_neighbors`: k-NN graph size passed to
the wrapped `DiffusionMaps.fit`. `nothing` (default) defers to that function's own
`ceil(√n)` default (see `DiffusionMaps/fit.jl`) — no fixed constant is hardcoded here, so
this stays in sync with the lower-level default and works for any block size, including
small ones. Extra `kwargs` are forwarded to `fit(DiffusionMap, …)`. If `n_neighbors`/
`kernel` is also passed as its own keyword here, `kwargs` may not *additionally*
re-specify it — that combination throws `ArgumentError`, so there is exactly one route to
each. Routing one of them through `kwargs=(...)` alone (with the matching keyword left at
its default) is fine.

`n_components`/`pratio` here is *not* the same thing as `VariableBwDiffusionMap`'s `d`
(intrinsic dimension, forwarded via `kwargs` if you set it explicitly). `d` is a *local*
estimate — the dimension of the manifold near each point — used only to set the kernel's
bandwidth-normalization exponents so the discrete kernel sum converges to the correct
continuous operator. `n_components`/`pratio` is a *global* truncation choice — how many
of the (already-correctly-built) operator's eigenvectors to keep — currently based on a
preliminary linear PCA's variance-explained ratio on the raw input block, not on the
diffusion operator's own eigenvalue decay. Don't derive one from the other or force them
equal; `n_components ≥ ⌈d⌉` is a sensible floor (fewer coordinates than the manifold's own
dimension loses information), but `n_components >> d` is normal, especially for
forecasting use cases that need more eigenfunctions than just enough to embed the
manifold's coordinates. If you rely on `d`'s auto-estimate (`DiffusionMaps.fit`'s own BGH
sweep), sanity-check it: a selected bandwidth sitting at the sweep's boundary, or a `d`
that swings a lot under bootstrap resampling, means the estimate isn't trustworthy as-is.
"""
struct DMapReducer <: Reducer
    n_components::Union{Nothing, Int}
    pratio::Float64
    n_neighbors::Union{Nothing, Int}
    kernel::DiffusionKernel
    min_components::Int
    kwargs::NamedTuple
end
function DMapReducer(; n_components::Union{Nothing, Int} = nothing, pratio::Real = 0.9,
        n_neighbors::Union{Nothing, Int} = nothing,
        kernel::Union{Nothing, DiffusionKernel} = nothing,
        min_components::Int = 2, kwargs::NamedTuple = NamedTuple())
    min_components ≥ 1 ||
        throw(ArgumentError("min_components must be ≥ 1, got $min_components"))
    # See the matching comment in UMAPReducer: only flag an overlap for a field the
    # caller actually named, not merely because it has a default.
    explicit = Tuple(n for (n, v) in ((:n_neighbors, n_neighbors), (:kernel, kernel))
    if v !== nothing)
    _check_no_kwargs_overlap(kwargs, explicit...)
    DMapReducer(n_components, Float64(pratio), n_neighbors,
        something(kernel, VariableBandwidth()), min_components, kwargs)
end

# PCA keyword bundle. When `n_components` is set, it is authoritative (`maxoutdim`).
# Fall back to the `pratio` variance cutoff only when it is not set. Otherwise
# `fit(PCA; maxoutdim=k, pratio=0.9)` would cap at min(k, dims-for-0.9) and silently
# undershoot the requested `k` (matches the UMAP/DMap `_reducer_nc` semantics).
#
# `maxoutdim` is a *ceiling*, not a floor: MultivariateStats.fit(PCA, ...) always applies
# *some* `pratio` cutoff underneath it, defaulting to 0.99 when none is given — so merely
# adding `maxoutdim` (the original version of this function) was not enough to make
# `n_components` authoritative. Any caller-supplied `:pratio` is stripped from `kw` and
# `pratio` is pinned to 1.0, so neither a `kwargs.pratio` (already rejected at
# construction by `_check_no_kwargs_overlap`, but this also covers any other route
# `spec.kwargs` could reach one from) nor MultivariateStats' own 0.99 default can silently
# re-cap the output below the requested `n_components`.
function _pca_kw(spec::Reducer)
    kw = spec.kwargs
    if spec.n_components === nothing
        haskey(kw, :pratio) || (kw = (; kw..., pratio = spec.pratio))
    else
        kw = (; (k => v for (k, v) in pairs(kw) if k !== :pratio)...,
            maxoutdim = spec.n_components, pratio = 1.0)
    end
    return kw
end

# Floor a selected component count `nc` to `spec.min_components`, and `@warn` when it
# kicks in. `available` is the input dimension (size(B, 1)); the floor can't exceed it.
# Returns the (possibly raised) count, equal to `nc` when no flooring was needed. Shared
# by _reducer_nc (UMAP/DMap) and _fit_one_reducer(::PCAReducer) so the warn/clamp logic
# and message text stay in one place.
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
# Either way, floored to spec.min_components (@warn'd). See _fit_one_reducer(::PCAReducer)
# below for why this can't just be folded into the `fit(PCA; pratio=...)` call above.
#
# NOTE: an earlier version replaced the `fit(PCA, ...)` call below with a hand-rolled
# `eigvals`/`svdvals`-only cutoff, to avoid computing the (here, discarded) projection
# matrix. This was reverted after adversarial review. For this domain's typical block
# sizes (small `d`, larger `n`), the covariance-matrix formation both versions perform
# dominates the cost. The eigenvector computation this was meant to skip is not the
# bottleneck. So the rewrite bought no measurable speedup, while adding real fragility:
# it silently re-derives `MultivariateStats`'s unexported cumulative-variance cutoff
# semantics, which could diverge on a future MultivariateStats release. Not worth it.
function _reducer_nc(spec::Reducer, B)
    nc = spec.n_components === nothing ?
         size(MultivariateStats.fit(MultivariateStats.PCA, B; pratio = spec.pratio), 2) :
         spec.n_components
    return _floor_nc(spec, nc, size(B, 1))
end

# Fit one reducer on a data block. `fit(PCA; maxoutdim=k, pratio=p)` (both given) caps at
# min(k, pratio-selected-count). This is a ceiling, not a floor, so min_components can't
# be enforced within a single fit call. Fit once (as `_pca_kw` already would). Only if the
# result undershoots the floor, refit with `maxoutdim` forced. The refit strips any
# caller-supplied `pratio` out of `spec.kwargs` (via a public-API NamedTuple comprehension,
# not an unexported Base internal), and pins `pratio = 1.0`. So neither a `kwargs.pratio`
# nor MultivariateStats' default `pratio = 0.99` variance cutoff can re-cap the output
# back below the floor. The refit yields exactly `cap` components, up to the block's
# numerical rank (a genuinely rank-deficient block can still deliver fewer; PCA cannot
# manufacture components past its rank). This mirrors the VBDM pilot-bandwidth floor
# precedent (DiffusionMaps/fit.jl): detect degenerate, refit with a @warn, and pay the
# retry cost only when it's actually needed.
function _fit_one_reducer(spec::PCAReducer, B)
    M = MultivariateStats.fit(PCA, B; _pca_kw(spec)...)
    p = size(M, 2)
    cap = _floor_nc(spec, p, size(B, 1))
    if cap != p
        kw = NamedTuple(k => v for (k, v) in pairs(spec.kwargs) if k !== :pratio)
        M = MultivariateStats.fit(PCA, B; kw..., maxoutdim = cap, pratio = 1.0)
        p = size(M, 2)
    end
    # With _pca_kw now pinning pratio=1.0 whenever n_components is set, p can still fall
    # short of an explicitly requested n_components only for a reason no refit can fix:
    # the block's numerical rank. Checked against the *final* p (after any min_components
    # refit above), not the pre-refit one — otherwise a rank-deficient block could print
    # this warning alongside _floor_nc's own "flooring to cap" warning while the refit
    # silently failed to actually reach cap, a confusing pair of warnings that contradict
    # the returned size. Warn rather than silently returning fewer dimensions than asked.
    if spec.n_components !== nothing && p < spec.n_components
        @warn "PCAReducer requested n_components=$(spec.n_components) but the data's " *
              "numerical rank only supports $p component(s); returning $p instead."
    end
    return M
end
_nn_kw(spec::Reducer) = spec.n_neighbors === nothing ? (;) : (; n_neighbors = spec.n_neighbors)

function _fit_one_reducer(spec::UMAPReducer, B)
    MultivariateStats.fit(ConsensusUMAP, B, _reducer_nc(spec, B);
        _nn_kw(spec)..., n_consensus = spec.n_consensus, n_median = spec.n_median,
        spec.kwargs...)
end
function _fit_one_reducer(spec::DMapReducer, B)
    MultivariateStats.fit(DiffusionMap, B, _reducer_nc(spec, B); kernel = spec.kernel,
        _nn_kw(spec)..., spec.kwargs...)
end

"""
    _fit_delay_reducer(X, delay, vars, dim_data, d, specs) -> (DelayReducer or NoStage, Z)

Fit `specs[i]` independently on the `d[vi]`-row delay block of `vars[i]`, for every `i`.
`d` is aligned with `delay` (its full length), while `specs`/`vars` share their own
alignment (`length(vars)`) — these are two different index spaces. Degeneracy is decided
per variable: a variable whose delay window is `≤ 1` row cannot be reduced and is dropped
(with a `@warn`), falling through to a raw passthrough — matching the `_fit_phase_reducer`
per-group degeneracy pattern. Returns `NoStage`/`X` unchanged only if every requested
variable degenerates (this reproduces today's scalar-`d`, all-or-nothing behavior exactly
when `d` is uniform).
"""
function _fit_delay_reducer(
        X::AbstractMatrix{T},
        delay::Vector{Int},
        vars::Vector{Int},
        dim_data::Int,
        d::Vector{Int},
        specs::Vector{<:Reducer}
) where {T <: AbstractFloat}
    if isempty(vars)
        return _NO, copy(X)
    end
    blocks = _extract_delay_blocks(X, delay, vars, dim_data, d)
    kept_vars = Int[]
    kept_specs = Reducer[]
    kept_blocks = Matrix{T}[]
    for i in eachindex(vars)
        if size(blocks[i], 1) > 1
            push!(kept_vars, vars[i])
            push!(kept_specs, specs[i])
            push!(kept_blocks, blocks[i])
        else
            @warn "reducer_delay needs a delay window d > 1 to reduce variable " *
                  "$(vars[i]) (got d=$(size(blocks[i], 1))); skipping — kept at raw " *
                  "(unreduced) value."
        end
    end
    isempty(kept_vars) && return _NO, copy(X)
    reducers = [_fit_one_reducer(kept_specs[i], kept_blocks[i]) for i in eachindex(kept_blocks)]
    dr = DelayReducer(T, delay, kept_vars, reducers)
    Z_out = _apply_delay_reducer_alloc(dr, X, d, dim_data)
    return dr, Z_out
end

"""
    _fit_phase_reducer(Z_in, specs, groups_idx, spans, dim_data) -> (PhaseReducer or NoStage, Z)

Fit `specs[k]` independently on the pooled rows of `Z_in` named by `groups_idx[k]`, for
every group. Rows are gathered (via `spans`) into one contiguous block only when
fragmented across >1 run; a single run is fed directly as a view, with no copy. Then
reassemble `Z = vcat(reduced_block_1, ..., reduced_block_n, passthrough rows in original
variable order)`. Degeneracy is decided per group. A group whose pooled selection has 0
rows is dropped silently (matching the `vars_delay=[]` precedent elsewhere). A group with
exactly 1 row is dropped with a `@warn`, since reducing one row is meaningless and, unlike
an empty selection, isn't something the caller deliberately asked for. Either way, its
variable(s) fall through into the shared `rest_ranges` instead of being lost. Returns
`NoStage`/`Z_in` unchanged only if every group degenerates. `n_groups == 1` recovers
exactly the old single-group behavior.
"""
function _fit_phase_reducer(
        Z_in::AbstractMatrix{T}, specs::Vector{<:Reducer},
        groups_idx::Vector{Vector{Int}}, spans::Vector{UnitRange{Int}}, dim_data::Int
) where {T <: AbstractFloat}
    n = size(Z_in, 2)
    kept_sel_ranges = Vector{UnitRange{Int}}[]
    kept_specs = Reducer[]
    claimed = Int[]
    for (k, g) in enumerate(groups_idx)
        sr = _merge_var_ranges(spans, g)
        nsel = sum(length, sr; init = 0)
        if nsel == 0
            continue
        elseif nsel == 1
            @warn "reducer_phase group $k (vars $g) needs more than 1 pooled row to " *
                  "reduce (got 1); skipping — kept at raw (unreduced) value."
            continue
        end
        push!(kept_sel_ranges, sr)
        push!(kept_specs, specs[k])
        append!(claimed, g)
    end
    rest_ranges = _merge_var_ranges(spans, sort(setdiff(1:dim_data, claimed)))
    isempty(kept_sel_ranges) && return _NO, copy(Z_in)

    Zsels = Vector{Any}(undef, length(kept_sel_ranges))
    for (i, sr) in enumerate(kept_sel_ranges)
        nsel = sum(length, sr; init = 0)
        Zsels[i] = length(sr) == 1 ? view(Z_in, only(sr), :) :
                   _gather_ranges!(Matrix{T}(undef, nsel, n), Z_in, sr)
    end
    reducers = [_fit_one_reducer(kept_specs[i], Zsels[i]) for i in eachindex(kept_sel_ranges)]
    pr = PhaseReducer(T, kept_sel_ranges, reducers, rest_ranges)

    Z = Matrix{T}(undef, pr.outdim, n)
    row = 1
    for (i, Zsel) in enumerate(Zsels)
        od = pr.outdims[i]
        copyto!(view(Z, row:(row + od - 1), :), MultivariateStats.predict(pr.reducers[i], Zsel))
        row += od
    end
    _gather_ranges!(view(Z, row:pr.outdim, :), Z_in, rest_ranges)
    return pr, Z
end

function _extract_delay_blocks(
        X::AbstractMatrix{T}, delay::Vector{Int}, vars::Vector{Int},
        dim_data::Int, d::Vector{Int}
) where {T}
    blocks = Vector{Matrix{T}}(undef, length(vars))
    row = 1
    vi = 1
    ri = 1
    @inbounds for i in 1:dim_data
        if vi ≤ length(delay) && delay[vi] == i
            di = d[vi]
            if ri ≤ length(vars) && vars[ri] == i
                blocks[ri] = Matrix{T}(view(X, row:(row + di - 1), :))
                ri += 1
            end
            row += di
            vi += 1
        else
            row += 1
        end
    end
    return blocks
end

function _apply_delay_reducer_alloc(
        dr::DelayReducer{T, R}, Z_in::AbstractMatrix{T}, d::Vector{Int}, dim_data::Int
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
    _check_sorted_unique_for_pairing(raw, paramname)

Validate that `raw` — the caller's literal index-selector input (`vars_delay` or
`delay`), *before* normalization — is already sorted and duplicate-free. Required
whenever a positionally-paired companion vector (`reducer_delay`, `d`, `τ`) is supplied
as a `Vector`: `_normalise_vars`/`_normalise_delay` silently sort-and-dedupe their
output, so an out-of-order or duplicated raw input would otherwise silently mis-pair
`companion[k]` to the wrong variable, with no error. `nothing`/a bare `Int` are always
trivially sorted and pass without inspection.
"""
_check_sorted_unique_for_pairing(::Nothing, ::AbstractString) = nothing
_check_sorted_unique_for_pairing(::Integer, ::AbstractString) = nothing
function _check_sorted_unique_for_pairing(raw::AbstractVector, paramname::AbstractString)
    issorted(raw) && allunique(raw) || throw(ArgumentError(
        "$paramname must be sorted and unique to pair positionally with a Vector " *
        "companion (reducer_delay / d / τ) — got $paramname=$raw"))
    return nothing
end

"""
    _normalise_delay_dτ(x, n, paramname) -> Vector{Int}

Normalize `d`/`τ` against `n = length(delay_vec)`. A scalar `Integer` broadcasts
uniformly (`fill(x, n)`) — order-independent, since every delayed variable gets the same
value. An `AbstractVector` must have exactly `n` entries (`DimensionMismatch`
otherwise), each positive (`ArgumentError` otherwise); it is taken to be given in the
same order as the raw `delay` input, which callers must pre-sort when pairing a vector
(see [`_check_sorted_unique_for_pairing`](@ref)).
"""
function _normalise_delay_dτ(x, n::Int, paramname::AbstractString)
    v = x isa Integer ? fill(Int(x), n) : collect(Int.(x))
    length(v) == n || throw(DimensionMismatch(
        "$paramname has $(length(v)) entries but delay specifies $n variable(s)"))
    all(>(0), v) || throw(ArgumentError("every entry of $paramname must be positive, got $v"))
    return v
end

"""
    _normalise_vars(vars, base_vec, var_name, base_name) -> Vector{Int}

Normalize a `vars_delay`/`vars_phase` selector. `nothing` means "everything in
`base_vec`" (today's all-or-nothing default, preserved exactly). Otherwise, this sorts
and dedupes the input, and requires the result to be a subset of `base_vec` (`vars_delay
⊆ delay`, `vars_phase ⊆ 1:dim_data`). `var_name`/`base_name` are only used for the error
message.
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

"""
    _is_multi_group(vars_phase) -> Bool

`vars_phase` specifies multiple independent phase-pooling groups when it is a vector
containing at least one `AbstractVector` element (e.g. `[[1,2],[3,4]]` or the mixed
shorthand `[1:2, 3:4, 5, 6]`, where bare integers are singleton groups). A flat
vector/range of integers (`[1,2,3]`, `1:3`) or a bare `Int` is always a *single* group.
This matches today's selection semantics exactly, and is what keeps `vars_phase=[1,3]`
backward compatible.

This check is deliberately content-based, not `eltype`-based. `eltype([1:2, 3:4, 5, 6])
== Any` once scalars and ranges/vectors mix, since `Any` is their only common ancestor.
So an `eltype(v) <: AbstractVector` check would misclassify that exact mixed-shorthand
case as a single flat group.
"""
_is_multi_group(::Any) = false
_is_multi_group(v::AbstractVector) = !isempty(v) && any(x -> x isa AbstractVector, v)

"""
    _normalise_phase_groups(vars_phase, dim_data) -> Vector{Vector{Int}}

Normalize `vars_phase` into ≥1 disjoint, sorted, deduped groups, each a subset of
`1:dim_data`. `nothing`/a flat `Int`/`AbstractVector{<:Integer}` (including a `UnitRange`)
normalizes to exactly one group (today's semantics, via [`_normalise_vars`](@ref)). A
vector containing any `AbstractVector` element is read as multiple independent groups —
bare integers among them become singleton groups (`5` → `[5]`).
"""
function _normalise_phase_groups(vars_phase, dim_data::Int)
    if !_is_multi_group(vars_phase)
        return [_normalise_vars(vars_phase, collect(1:dim_data), "vars_phase", "1:dim_data")]
    end
    groups = Vector{Int}[]
    for g in vars_phase
        gv = g isa Integer ? [Int(g)] : sort(unique(Int.(g)))
        push!(groups, gv)
    end
    all(g -> issubset(g, 1:dim_data), groups) ||
        throw(ArgumentError("every vars_phase group must be a subset of 1:$dim_data"))
    seen = Int[]
    for (k, g) in enumerate(groups)
        overlap = intersect(g, seen)
        isempty(overlap) || throw(ArgumentError(
            "vars_phase groups must be disjoint — variable(s) $overlap claimed by " *
            "group $k and an earlier group"))
        append!(seen, g)
    end
    return groups
end

"""
    _normalise_phase_reducers(reducer_phase, n_groups) -> Vector{<:Reducer}

Pair `reducer_phase` with `n_groups` normalized [`_normalise_phase_groups`](@ref) groups.
A scalar `Reducer` broadcasts: the same spec is independently fit per group. A
`Vector{<:Reducer}` must match `n_groups` exactly, and pairs positionally (for per-group
hyperparameters, e.g. a different `pratio` per group).
"""
_normalise_phase_reducers(spec::Reducer, n_groups::Int) = fill(spec, n_groups)
function _normalise_phase_reducers(specs::AbstractVector{<:Reducer}, n_groups::Int)
    length(specs) == n_groups || throw(DimensionMismatch(
        "reducer_phase has $(length(specs)) entries but vars_phase specifies " *
        "$n_groups group(s)"))
    return collect(specs)
end

"""
    _normalise_delay_reducers(reducer_delay, n) -> Vector{<:Reducer}

Pair `reducer_delay` with `n = length(vars_delay_vec)` selected variables. Unlike
[`_normalise_phase_reducers`](@ref), there is no grouping/pooling concept here — every
`vars_delay` element is already its own independent reduction unit — so this is a plain
positional pairing. A scalar `Reducer` broadcasts: the same spec is independently fit
per variable. A `Vector{<:Reducer}` must match `n` exactly, and pairs positionally (for
per-variable hyperparameters, or entirely different reducer types per variable). Callers
must ensure `vars_delay` (or, when `vars_delay=nothing`, `delay`) is passed sorted and
duplicate-free when using the `Vector` form — see
[`_check_sorted_unique_for_pairing`](@ref).
"""
_normalise_delay_reducers(spec::Reducer, n::Int) = fill(spec, n)
function _normalise_delay_reducers(specs::AbstractVector{<:Reducer}, n::Int)
    length(specs) == n || throw(DimensionMismatch(
        "reducer_delay has $(length(specs)) entries but vars_delay specifies " *
        "$n variable(s)"))
    return collect(specs)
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

`d`/`τ` (embedding dimension/lag) are each either a scalar `Int` (uniform across every
delayed variable — the default) or an `AbstractVector{Int}` with one entry per element
of the normalized `delay` selection, for a per-variable window depth/lag. A vector `d`/`τ`
must be given in the same order as the raw `delay` input, which must itself be sorted and
duplicate-free in that case (`ArgumentError` otherwise — see
[`_check_sorted_unique_for_pairing`](@ref); this only applies when pairing a `Vector`,
never to the default scalar case).

Passing `delay=nothing`/`delay=[]` (no variable delay-embedded) now consumes no history
at all regardless of `d`/`τ` (`n′ = N`) — previously a scalar `d>1` still truncated `n′`
by `(d-1)τ` columns even though nothing was actually windowed.

# Keyword arguments

## Stage toggles
- `delay`: which input row indices to delay-embed (default: all rows). Pass
  `nothing` or an empty vector to skip delay embedding entirely.
- `asinh::Bool=false`: apply `asinh` to the z-scored raw data before delay embedding.
  This stabilizes variance and compresses heavy tails/outliers ahead of the (distance- or
  covariance-based) delay-embedding and reduction stages. It is purely an
  input-conditioning choice, independent of any `asinh` used by
  [`Decoder`](@ref)/[`Propagator`](@ref) targets.
- `reducer_delay::Union{Nothing,Reducer,AbstractVector{<:Reducer}}=PCAReducer()`:
  per-variable reduction applied to each delay block. `nothing` skips reduction.
  [`PCAReducer`](@ref), [`UMAPReducer`](@ref), and [`DMapReducer`](@ref) select the
  method. Each spec bundles its own hyperparameters (`n_components`, `pratio`,
  `n_neighbors`, `kernel`, extra `kwargs`). A scalar spec broadcasts: the same spec is
  independently fit per variable in `vars_delay`. A `Vector{<:Reducer}` must match
  `length(vars_delay)` exactly (after `vars_delay=nothing` normalizes to "every delayed
  variable") and pairs positionally, for per-variable hyperparameters or entirely
  different reducer types per variable — see `vars_delay` below for the ordering
  requirement this imposes.

  This is on by default for two reasons. First, delay-embedding intentionally goes to a
  *high* dimension for forecast accuracy. Second, per-variable reduction alone (leaving
  `reducer_phase=nothing`, i.e. no cross-variable pooling) keeps each variable's phase
  space independent, rather than mixed by one global reducer. In practice this gives more
  accurate forecasts than pooling everything, and is the main reason this reduction stage
  exists at all: purely to keep the GP input dimension practical, not to find the most
  compact representation.

  On smooth/autocorrelated data (the typical case), this routinely triggers
  `PCAReducer`'s `min_components` floor `@warn` (near-collinear delay lags collapse to 1
  component, then get floored back up). This is expected, not a bug. Pass
  `min_components=1` to allow the lower-dimensional output instead.
- `vars_delay::Union{Nothing,Int,AbstractVector{Int}}=nothing`: which of the
  `delay`-embedded variables actually get reduced by `reducer_delay`. `nothing` (default)
  reduces every variable in `delay` — today's all-or-nothing behavior. It must be a
  subset of `delay`. The rest of `delay` stays as raw `d`-row delay windows. Ignored
  (with a `@warn`) if `reducer_delay` is `nothing`.

  This selector is silently sorted and deduplicated when `reducer_delay` is a plain
  scalar spec (order doesn't matter — every selected variable gets the same spec). When
  `reducer_delay` is instead a `Vector`, that silent reordering would risk mis-pairing
  `reducer_delay[k]` to the wrong variable, so it is disallowed: `vars_delay` (or, when
  `vars_delay=nothing`, `delay` itself, which then determines the pairing order) must
  already be sorted ascending with no duplicates, or `_fit_embedding` throws an
  `ArgumentError` rather than silently mis-pairing.
- `reducer_phase::Union{Nothing,Reducer,AbstractVector}=nothing`: reduction pooling the
  rows named by `vars_phase` into phase space. Uses the same spec types as
  `reducer_delay`. A scalar spec broadcasts across every group in a multi-group
  `vars_phase` (each group independently fit). A `Vector{<:Reducer}` must match the group
  count, and pairs positionally, for per-group hyperparameters.
- `vars_phase::Union{Nothing,Int,AbstractVector}=nothing`: which *original* `1:dim_data`
  variables get pooled by `reducer_phase`. A flat `Int`/range/vector of integers —
  `nothing` (default), `5`, `1:3`, `[1,3]` — is always **one** pooled group. `nothing`
  pools every variable, matching today's "one global reducer" behavior. This is what
  keeps `vars_phase=[1,3]` backward compatible.

  A vector containing any nested `AbstractVector`/range element is read as **multiple
  independent, simultaneously-fit** groups instead. For example, `vars_phase=[1:2, 3:4,
  5, 6]` pools `(1,2)` with one reducer, `(3,4)` with another, and treats `5`/`6` as
  their own singleton groups (equivalent to `[[1,2],[3,4],[5],[6]]`).

  **This distinction is silent, not an error.** `vars_phase=[5,6]` is one pooled
  2-variable group, not two singleton groups. Wrap each as `vars_phase=[[5],[6]]` to get
  two independent groups.

  Variables not claimed by any group pass through unchanged, at whatever width they
  already have (1 row if never delayed, `d` rows if delayed-but-not-reduced, or the
  `reducer_delay` outdim if delayed-and-reduced). Groups must be pairwise disjoint
  (`ArgumentError` otherwise) and each a subset of `1:dim_data`. Ignored (with a `@warn`)
  if `reducer_phase` is `nothing`.
"""
function _fit_embedding(
        Y::AbstractMatrix{T},
        d::Union{Int, AbstractVector{Int}},
        τ::Union{Int, AbstractVector{Int}} = 1;
        delay::Union{Nothing, Int, AbstractVector{Int}} = 1:size(Y, 1),
        asinh::Bool = false,
        reducer_delay::Union{Nothing, Reducer, AbstractVector{<:Reducer}} = PCAReducer(),
        vars_delay::Union{Nothing, Int, AbstractVector{Int}} = nothing,
        reducer_phase::Union{Nothing, Reducer, AbstractVector} = nothing,
        vars_phase::Union{Nothing, Int, AbstractVector} = nothing
) where {T <: AbstractFloat}
    dim_data = size(Y, 1)
    N = size(Y, 2)

    (d isa AbstractVector || τ isa AbstractVector) &&
        _check_sorted_unique_for_pairing(delay, "delay")
    delay_vec = _normalise_delay(delay, dim_data)
    d_vec = _normalise_delay_dτ(d, length(delay_vec), "d")
    τ_vec = _normalise_delay_dτ(τ, length(delay_vec), "τ")

    n = N - (delay_window(d_vec, τ_vec) - 1)
    n > 0 || throw(ArgumentError("Y must have more than delay_window(d,τ)-1 = " *
        "$(delay_window(d_vec, τ_vec) - 1) columns"))

    vars_delay !== nothing && isnothing(reducer_delay) && @warn "vars_delay was given but " *
        "reducer_delay is `nothing` — ignoring vars_delay, nothing to reduce."

    if reducer_delay isa AbstractVector{<:Reducer}
        raw, nm = vars_delay !== nothing ? (vars_delay, "vars_delay") : (delay, "delay")
        _check_sorted_unique_for_pairing(raw, nm)
    end
    vars_delay_vec = _normalise_vars(vars_delay, delay_vec, "vars_delay", "delay")

    s0, Y_std = _fit_std(Y)
    a0 = asinh ? _ASINH : _NO
    apply!(Y_std, a0, Y_std)

    drows = delay_rows(dim_data, delay_vec, d_vec)
    X = Matrix{T}(undef, drows, n)
    delay_embed!(X, Y_std, d_vec, τ_vec, delay_vec)

    r0, Z_delay = if isnothing(reducer_delay)
        (_NO, copy(X))
    else
        specs_delay = _normalise_delay_reducers(reducer_delay, length(vars_delay_vec))
        _fit_delay_reducer(X, delay_vec, vars_delay_vec, dim_data, d_vec, specs_delay)
    end

    # Standardize between the delay reducer and the phase reducer, but only when it
    # earns its keep. This requires a delay reduction to have actually happened (`r0` is
    # a real reducer, not NoStage — which also covers the empty-`vars_delay` and `d≤1`
    # cases) AND a phase reducer to follow. Otherwise the mandatory `std_phase` below
    # already standardizes this data.
    s1, Z_delay = (r0 isa DelayReducer && !isnothing(reducer_phase)) ?
                  _fit_std(Z_delay) : (_NO, Z_delay)

    r1, Z_phase = if isnothing(reducer_phase)
        vars_phase !== nothing && @warn "vars_phase was given but reducer_phase is " *
            "`nothing` — ignoring vars_phase, nothing to reduce."
        (_NO, copy(Z_delay))
    else
        reducer_phase isa AbstractVector{<:Reducer} && !_is_multi_group(vars_phase) &&
            throw(ArgumentError("reducer_phase was given as a Vector of " *
                "$(length(reducer_phase)) reducers, but vars_phase does not specify that " *
                "many groups (got vars_phase=$vars_phase) — pass a matching vector-of-" *
                "vectors, or a scalar Reducer to broadcast across groups"))
        r0_vars = r0 isa DelayReducer ? r0.vars : Int[]
        r0_outdims = r0 isa DelayReducer ? r0.outdims : Int[]
        spans = _var_row_spans(dim_data, delay_vec, r0_vars, r0_outdims, d_vec)
        groups_idx = _normalise_phase_groups(vars_phase, dim_data)
        specs = _normalise_phase_reducers(reducer_phase, length(groups_idx))
        _fit_phase_reducer(Z_delay, specs, groups_idx, spans, dim_data)
    end

    s2, Z_final = _fit_std(Z_phase)

    dim_phase = size(Z_final, 1)
    enc = Encoder{T}(d_vec, τ_vec, dim_data, delay_vec, dim_phase, s0, a0, r0, s1, r1, s2)

    return Embedding(enc, StateSpaceSet(Matrix{T}(transpose(Z_final))))
end

predict(emb::Embedding, y::_Input) = predict(emb.encoder, y)
predict(emb::Embedding, y::AbstractVector{<:Real}) = predict(emb.encoder, y)
