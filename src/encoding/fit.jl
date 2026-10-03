## Embedding ##

"""
    Embedding{T<:AbstractFloat, Di, P}

A fitted encoder paired with its phase-space representation
`z = predict(encoder, y)`.

`z` is a `StateSpaceSet`: index `embedding.z[t]` for an `SVector{P, T}`, or
`embedding.z[:, j]` for the `j`-th phase coordinate's time series.

# Type parameters
- `T`: floating-point element type.
- `Di`: input (ambient) dimension — `indim(encoder)`.
- `P`: phase-space dimension — `outdim(encoder)`.

# Fields
- `encoder::Encoder{T}` — the fitted encoder pipeline
- `z::StateSpaceSet{P, T}` — phase-space embedding (`n′` time samples in `P` dims)

`plot(emb; idxs, t0, tgrad, talpha)` draws `z` against time or as a 2D/3D phase-space path
(needs Plots.jl; see `?RecipesBase.apply_recipe`).

!!! warning
    A `NaN`-containing delay point (from `missing`/`NaN` in the input) is excluded from
    `reduce_delay`/`reduce_phase` fitting, and comes out as a `NaN` phase coordinate in
    `z` — no out-of-sample extension is attempted on incomplete input.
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
`AbstractVector{<:AbstractVector}`. A plain `AbstractMatrix` is accepted too
(as `dims × samples`, with a warning).

`d`/`τ` are each a scalar `Int` (uniform for every delayed variable — the
default) or an `AbstractVector{Int}`, one entry per element of the
normalized `delay` selection. An entry `d[i] = 1` is one row, the same as leaving
that variable out of `delay`: the fitted [`Encoder`](@ref) stores only variables
with `d > 1`, so `Embedding(y, [3, 1, 3])` and `Embedding(y, 3; delay=[1, 3])` are
identical, and `reduce_delay` silently skips a `d = 1` variable. See [`_fit_embedding`](@ref) for the full
keyword reference.
"""
function Embedding(
        y::_Input, d::Union{Int, AbstractVector{Int}},
        τ::Union{Int, AbstractVector{Int}} = 1; kwargs...)
    _fit_embedding(_to_colmajor(y), d, τ; kwargs...)
end

function Embedding(
        y::AbstractVector{<:Union{Missing, Real}}, d::Union{Int, AbstractVector{Int}},
        τ::Union{Int, AbstractVector{Int}} = 1; kwargs...)
    _fit_embedding(_targets_to_colmajor(y), d, τ; kwargs...)
end

## Fitting helpers ##
# Each returns `(stage, out)`: a fitted stage or `NoStage()`, and the data after applying
# it. `_fit_std` itself lives in preproc/standardize.jl, shared with the propagator's
# `extend` fitting.

## Reducer specs ##
# SciML/MLJ-style spec objects selecting the dimensionality-reduction stage. Pass as
# reduce_delay=…/reduce_phase=…; `nothing` skips the stage.
#
# If a named field below (or its downstream spelling, e.g. n_components -> maxoutdim) is
# also set inside `kwargs`, construction throws `ArgumentError`.

"""
    Reducer

Supertype for dimensionality-reduction specs: [`PCAReducer`](@ref),
[`UMAPReducer`](@ref), [`DMapsReducer`](@ref), [`PaCMAPReducer`](@ref). `nothing` skips the
reduction stage.
"""
abstract type Reducer end

# `names` is a field `Symbol`, or `field => downstream` when the field has a different
# downstream keyword name (e.g. `:n_components => :maxoutdim`).
function _check_no_kwargs_overlap(
        kwargs::NamedTuple, names::Union{Symbol, Pair{Symbol, Symbol}}...)
    as_pair(n::Symbol) = n => n
    as_pair(n::Pair{Symbol, Symbol}) = n
    dup = filter(p -> haskey(kwargs, p.second), map(as_pair, names))
    isempty(dup) && return nothing
    desc = join(
        (p.first === p.second ? string(p.first) :
         "$(p.first) (kwargs key :$(p.second))" for p in dup),
        ", ")
    throw(ArgumentError("kwargs=$(kwargs) duplicates the named field(s) $desc; " *
                        "pass $(join(first.(dup), ", ")) directly instead of via kwargs=(...)"))
end

"""
    PCAReducer(; n_components=nothing, pratio=0.9, min_components=2, kwargs=NamedTuple())

PCA reduction.

- `n_components`: output dimension (`maxoutdim`). If `nothing`, `pratio`
  selects it. On smooth, autocorrelated data (near-collinear delay lags)
  this routinely returns fewer components than expected before flooring —
  expected, not a bug. If the block's numerical rank is below an explicit
  `n_components`, returns as many as the rank supports instead (`@warn`).
- `pratio`: explained-variance ratio, used when `n_components` is `nothing`.
- `min_components`: floor on the output dimension (`@warn`'d if it kicks in);
  pass `1` to allow a lower-dimensional output.
- `kwargs`: forwarded to `MultivariateStats.fit(PCA, …)`.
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
    # Flag an overlap only for a field the caller actually named, not merely because it
    # has a default.
    guards = Union{Symbol, Pair{Symbol, Symbol}}[]
    n_components !== nothing && push!(guards, :n_components => :maxoutdim)
    pratio !== nothing && push!(guards, :pratio)
    _check_no_kwargs_overlap(kwargs, guards...)
    PCAReducer(n_components, Float64(something(pratio, 0.9)), min_components, kwargs)
end

"""
    UMAPReducer(; n_components=nothing, pratio=0.9, n_neighbors=nothing, n_embeddings=1,
                n_transforms=1, min_components=2, kwargs=NamedTuple())

Consensus-UMAP reduction.

- `n_components`, `pratio`, `min_components`: as in [`PCAReducer`](@ref) — if
  `n_components` is `nothing`, it's estimated from a preliminary PCA at
  variance ratio `pratio`.
- `n_neighbors`: k-NN graph size. `nothing` (default) defers to `UMAP.jl`'s
  own default (currently 15) — a fixed structure dial, not one that scales
  with sample size (unlike [`DMapsReducer`](@ref)'s).
- `n_embeddings`/`n_transforms`: stochasticity controls forwarded to
  `fit(ConsensusUMAP, …)` (independent UMAP fits consensused, and
  `transform` calls medianed per `predict`; see that docstring).
- `kwargs`: forwarded to `fit(ConsensusUMAP, …)` (e.g. `metric`).
"""
struct UMAPReducer <: Reducer
    n_components::Union{Nothing, Int}
    pratio::Float64
    n_neighbors::Union{Nothing, Int}
    n_embeddings::Int
    n_transforms::Int
    min_components::Int
    kwargs::NamedTuple
end
function UMAPReducer(; n_components::Union{Nothing, Int} = nothing, pratio::Real = 0.9,
        n_neighbors::Union{Nothing, Int} = nothing,
        n_embeddings::Union{Nothing, Int} = nothing,
        n_transforms::Union{Nothing, Int} = nothing,
        min_components::Int = 2, kwargs::NamedTuple = NamedTuple())
    min_components ≥ 1 ||
        throw(ArgumentError("min_components must be ≥ 1, got $min_components"))
    explicit = Tuple(n
    for (n, v) in ((:n_neighbors, n_neighbors), (:n_embeddings, n_embeddings),
            (:n_transforms, n_transforms)) if v !== nothing)
    _check_no_kwargs_overlap(kwargs, explicit...)
    UMAPReducer(n_components, Float64(pratio), n_neighbors,
        something(n_embeddings, 1), something(n_transforms, 1), min_components, kwargs)
end

"""
    DMapsReducer(; n_components=nothing, pratio=0.9, n_neighbors=nothing,
                kernel=VariableBandwidth(), min_components=2, kwargs=NamedTuple())

Diffusion-map reduction.

- `n_components`, `pratio`, `min_components`: as in [`PCAReducer`](@ref).
- `kernel`: the diffusion kernel ([`DiffusionKernel`](@ref)).
- `n_neighbors`: k-NN graph size. `nothing` (default) defers to
  `DiffusionMaps.fit`'s own `ceil(√n)` default.
- `kwargs`: forwarded to `fit(DiffusionMap, …)`.

`n_components`/`pratio` is not the same thing as `VariableBwDiffusionMap`'s
`d` (forwarded via `kwargs`). `d` is a *local* intrinsic-dimension estimate
that sets the kernel's bandwidth-normalization exponents; `n_components` is
a *global* truncation choice, how many of the operator's eigenvectors to
keep. `n_components ≥ ⌈d⌉` is a sensible floor, but `n_components >> d` is
normal for forecasting.
"""
struct DMapsReducer <: Reducer
    n_components::Union{Nothing, Int}
    pratio::Float64
    n_neighbors::Union{Nothing, Int}
    kernel::DiffusionKernel
    min_components::Int
    kwargs::NamedTuple
end
function DMapsReducer(; n_components::Union{Nothing, Int} = nothing, pratio::Real = 0.9,
        n_neighbors::Union{Nothing, Int} = nothing,
        kernel::Union{Nothing, DiffusionKernel} = nothing,
        min_components::Int = 2, kwargs::NamedTuple = NamedTuple())
    min_components ≥ 1 ||
        throw(ArgumentError("min_components must be ≥ 1, got $min_components"))
    explicit = Tuple(n
    for (n, v) in ((:n_neighbors, n_neighbors), (:kernel, kernel))
    if v !== nothing)
    _check_no_kwargs_overlap(kwargs, explicit...)
    DMapsReducer(n_components, Float64(pratio), n_neighbors,
        something(kernel, VariableBandwidth()), min_components, kwargs)
end

"""
    PaCMAPReducer(; n_components=nothing, pratio=0.9, n_neighbors=nothing, n_embeddings=1,
                  min_components=2, kwargs=NamedTuple())

Consensus-PaCMAP reduction (`fit(ConsensusPaCMAP, …)`).

- `n_components`, `pratio`, `min_components`: as in [`PCAReducer`](@ref) — if
  `n_components` is `nothing`, it's estimated from a preliminary PCA at variance ratio
  `pratio`, same as [`UMAPReducer`](@ref)/[`DMapsReducer`](@ref) (`PaCMAPs.fit`'s own
  `n_components=2` default is not used here).
- `n_neighbors`: k-NN pair count. `nothing` (default) defers to `PaCMAPs.fit`'s own default
  (`10`, unconditionally — *not* the size-adaptive rule `PaCMAPs.fit(...; n_neighbors=
  nothing)` opts into; pass `n_neighbors=nothing` inside `kwargs` to get that instead, since
  this field's own `nothing` means "let PaCMAPs pick its ordinary default").
- `n_embeddings::Int=1`: number of independent PaCMAP fits combined via Procrustes consensus
  (see `fit(ConsensusPaCMAP, …)`). Each fit's diversity comes from its mid-near/further-point
  pair sampling; there is no `n_transforms`-style predict-time smoothing here (unlike
  [`UMAPReducer`](@ref)) since `PaCMAPs.predict` is deterministic — see `ConsensusPaCMAP`'s
  docstring.
- `kwargs`: forwarded to `fit(ConsensusPaCMAP, …)` (e.g. `MN_ratio`, `FP_ratio`, `lr`,
  `num_iters`, `apply_pca`, `metric`).

PaCMAP has no closed-form out-of-sample map — `predict` on new points re-optimizes a small
Adam loop against the frozen training embedding (see `PaCMAPs.predict`'s docstring). This is
markedly more expensive per call than [`PCAReducer`](@ref)'s, though its cost scales with the
number of *new* points only, not the training set size, and it carries none of
[`UMAPReducer`](@ref)'s spectral-init thread-safety hazard (`fit(PaCMAP, ...)`/`predict`
allocate fresh state per call, so `uses_umap` does not need to, and does not, cover this
reducer — see that function's docstring).
"""
struct PaCMAPReducer <: Reducer
    n_components::Union{Nothing, Int}
    pratio::Float64
    n_neighbors::Union{Nothing, Int}
    n_embeddings::Int
    min_components::Int
    kwargs::NamedTuple
end
function PaCMAPReducer(; n_components::Union{Nothing, Int} = nothing, pratio::Real = 0.9,
        n_neighbors::Union{Nothing, Int} = nothing,
        n_embeddings::Union{Nothing, Int} = nothing,
        min_components::Int = 2, kwargs::NamedTuple = NamedTuple())
    min_components ≥ 1 ||
        throw(ArgumentError("min_components must be ≥ 1, got $min_components"))
    explicit = Tuple(n
    for (n, v) in ((:n_neighbors, n_neighbors), (:n_embeddings, n_embeddings))
    if v !== nothing)
    _check_no_kwargs_overlap(kwargs, explicit...)
    PaCMAPReducer(n_components, Float64(pratio), n_neighbors, something(n_embeddings, 1),
        min_components, kwargs)
end

# PCA keyword bundle. `n_components`, when set, is authoritative (`maxoutdim`); `pratio`
# is used only when it's not. `maxoutdim` alone isn't enough to make `n_components`
# authoritative, since `fit(PCA, ...)` always applies some `pratio` cutoff underneath it
# (0.99 by default) — so `pratio` is pinned to 1.0 whenever `n_components` is set.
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

# Floor a selected component count to `spec.min_components`, `@warn`ing when it kicks
# in. Shared by `_reducer_nc` (UMAP/DMaps) and `_fit_one_reducer(::PCAReducer)`.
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

# Output dimension for UMAP/DMaps: explicit n_components, else a preliminary PCA estimate,
# floored to spec.min_components.
#
# Do not replace `fit(PCA, ...)` below with a hand-rolled eigvals-only cutoff — tried and
# reverted (no speedup at this domain's block sizes; re-derived an unexported
# MultivariateStats cutoff that could drift from a future release).
function _reducer_nc(spec::Reducer, B)
    nc = spec.n_components === nothing ?
         size(MultivariateStats.fit(MultivariateStats.PCA, B; pratio = spec.pratio), 2) :
         spec.n_components
    return _floor_nc(spec, nc, size(B, 1))
end

# `fit(PCA; maxoutdim=k, pratio=p)` caps at min(k, pratio-selected-count) — a ceiling, not
# a floor, so min_components needs a second fit when the first undershoots it.
function _fit_one_reducer(spec::PCAReducer, B)
    M = MultivariateStats.fit(PCA, B; _pca_kw(spec)...)
    p = size(M, 2)
    cap = _floor_nc(spec, p, size(B, 1))
    if cap != p
        kw = NamedTuple(k => v for (k, v) in pairs(spec.kwargs) if k !== :pratio)
        M = MultivariateStats.fit(PCA, B; kw..., maxoutdim = cap, pratio = 1.0)
        p = size(M, 2)
    end
    # p can still fall short of an explicit n_components only if the block's numerical
    # rank can't support it — no refit fixes that.
    if spec.n_components !== nothing && p < spec.n_components
        @warn "PCAReducer requested n_components=$(spec.n_components) but the data's " *
              "numerical rank only supports $p component(s); returning $p instead."
    end
    return M
end
function _nn_kw(spec::Reducer)
    spec.n_neighbors === nothing ? (;) : (; n_neighbors = spec.n_neighbors)
end

function _fit_one_reducer(spec::UMAPReducer, B)
    MultivariateStats.fit(ConsensusUMAP, B, _reducer_nc(spec, B);
        _nn_kw(spec)..., n_embeddings = spec.n_embeddings, n_transforms = spec.n_transforms,
        spec.kwargs...)
end
function _fit_one_reducer(spec::DMapsReducer, B)
    MultivariateStats.fit(DiffusionMap, B, _reducer_nc(spec, B); kernel = spec.kernel,
        _nn_kw(spec)..., spec.kwargs...)
end
function _fit_one_reducer(spec::PaCMAPReducer, B)
    MultivariateStats.fit(ConsensusPaCMAP, B, _reducer_nc(spec, B);
        _nn_kw(spec)..., n_embeddings = spec.n_embeddings, spec.kwargs...)
end

## NaN-aware reducer fitting ##

# Restrict `block` (dims × n) to its NaN-free columns before fitting a reducer on it, via
# `_validate_mask` (preproc/missing.jl). `label` names the block in the @warn/error so a
# reader can find which variable/group needs attention. Keeps a no-copy fast path since
# this runs on every reducer fit, including the common all-clean case.
function _finite_columns(block::AbstractMatrix, label::AbstractString)
    keep = _validate_mask(_finite_cols(block), size(block, 2), label)
    return all(keep) ? block : block[:, keep]
end

"""
    _fit_delay_reducer(X, delay, vars, dim_data, d, specs) -> (DelayReducer or NoStage, Z)

Fit `specs[i]` independently on the `d[vi]`-row delay block of `vars[i]`. Every
variable in `delay` has `d > 1` (see [`_drop_unit_windows`](@ref)). Returns
`NoStage`/`X` unchanged if `vars` is empty.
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
    reducers = [_fit_one_reducer(specs[i],
                    _finite_columns(blocks[i],
                        "variable $(vars[i]) (see `Embedding`'s docstring)"))
                for i in eachindex(vars)]
    dr = DelayReducer(T, delay, vars, reducers)
    Z_out = _apply_delay_reducer_alloc(dr, X, d, dim_data)
    return dr, Z_out
end

"""
    _fit_phase_reducer(Z_in, specs, groups_idx, spans, dim_data) -> (PhaseReducer or NoStage, Z)

Fit `specs[k]` independently on the pooled rows of `Z_in` named by
`groups_idx[k]`. An empty group is dropped silently; a 1-row group is
dropped with a `@warn` (reducing one row is meaningless) — either way its
variables fall through to `rest_ranges`. Returns `NoStage`/`Z_in` unchanged
if every group degenerates.
"""
function _fit_phase_reducer(
        Z_in::AbstractMatrix{T}, specs::Vector{<:Reducer},
        groups_idx::Vector{Vector{Int}}, spans::Vector{UnitRange{Int}}, dim_data::Int
) where {T <: AbstractFloat}
    n = size(Z_in, 2)
    kept_sel_ranges = Vector{UnitRange{Int}}[]
    kept_groups = Vector{Int}[]
    kept_specs = Reducer[]
    claimed = Int[]
    for (k, g) in enumerate(groups_idx)
        sr = _merge_var_ranges(spans, g)
        nsel = sum(length, sr; init = 0)
        if nsel == 0
            continue
        elseif nsel == 1
            @warn "reduce_phase group $k (vars $g) needs more than 1 pooled row to " *
                  "reduce (got 1); skipping — kept at raw (unreduced) value."
            continue
        end
        push!(kept_sel_ranges, sr)
        push!(kept_groups, g)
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
    reducers = [_fit_one_reducer(kept_specs[i],
                    _finite_columns(Zsels[i],
                        "reduce_phase group $i (see `Embedding`'s docstring)"))
                for i in eachindex(kept_sel_ranges)]
    pr = PhaseReducer(T, kept_groups, kept_sel_ranges, reducers, rest_ranges)

    Z = Matrix{T}(undef, pr.outdim, n)
    row = 1
    for (i, Zsel) in enumerate(Zsels)
        od = pr.outdims[i]
        copyto!(view(Z, row:(row + od - 1), :), _predict_masked(pr.reducers[i], Zsel))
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
    rrows = _after_reducer_rows(dr, dim_data, dr.vars_delay, d)
    Z_out = Matrix{T}(undef, rrows, size(Z_in, 2))
    apply_delay_reducer!(Z_out, dr, Z_in, d, dim_data)
    return Z_out
end

"""
    _drop_unit_windows(delay, d, τ, vars_delay, specs) -> (delay, d, τ, vars_delay, specs)

Remove every variable with `d == 1` from `delay`, `d`, `τ`, and `vars_delay` (with its
paired entry of `specs`, unless `specs` is `nothing`). A one-row window is the same row as a
variable outside `delay`, so `d=[3, 1, 3]` and `d=3, delay=[1, 3]` fit the same `Encoder`.
"""
function _drop_unit_windows(delay, d, τ, vars_delay, specs)
    keep = d .> 1
    kept_delay = delay[keep]
    keep_vars = in(kept_delay).(vars_delay)
    return (kept_delay, d[keep], τ[keep], vars_delay[keep_vars],
        isnothing(specs) ? nothing : specs[keep_vars])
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

Require `raw` (the caller's raw `delay` input, before normalization) to already be sorted
and duplicate-free when `d`/`τ` is a `Vector` paired with it by position:
`_normalise_delay` sorts and dedupes, which would otherwise mis-pair `d[k]` with no error.
"""
_check_sorted_unique_for_pairing(::Nothing, ::AbstractString) = nothing
_check_sorted_unique_for_pairing(::Integer, ::AbstractString) = nothing
function _check_sorted_unique_for_pairing(raw::AbstractVector, paramname::AbstractString)
    issorted(raw) && allunique(raw) || throw(ArgumentError(
        "$paramname must be sorted and unique to pair positionally with a Vector " *
        "companion (d / τ) — got $paramname=$raw"))
    return nothing
end

"""
    _normalise_delay_dτ(x, n, paramname) -> Vector{Int}

Normalize `d`/`τ` against `n = length(delay_vec)`: a scalar broadcasts to
`fill(x, n)`; a vector must have `n` positive entries, in the same order as
the raw `delay` input (see [`_check_sorted_unique_for_pairing`](@ref)).
"""
function _normalise_delay_dτ(x, n::Int, paramname::AbstractString)
    v = x isa Integer ? fill(Int(x), n) : collect(Int.(x))
    length(v) == n || throw(DimensionMismatch(
        "$paramname has $(length(v)) entries but delay specifies $n variable(s)"))
    all(>(0), v) ||
        throw(ArgumentError("every entry of $paramname must be positive, got $v"))
    return v
end

"""
    _normalise_vars(vars, base_vec, var_name, base_name) -> Vector{Int}

Normalize a `reduce_delay`/`reduce_phase` row selector. `nothing` means "everything
in `base_vec`"; otherwise sorts and dedupes, and requires a subset of
`base_vec`.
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

The parsed `reduce_phase` rows specify multiple independent groups when it's a vector
containing at least one `AbstractVector` element (e.g. `[[1,2],[3,4]]`, or
the mixed shorthand `[1:2, 3:4, 5, 6]`). A flat vector/range/`Int` is always
one group.
"""
# Content-based, not eltype-based: eltype([1:2, 3:4, 5, 6]) == Any once scalars and
# ranges mix, so an `eltype <: AbstractVector` check would misclassify that case.
_is_multi_group(::Any) = false
_is_multi_group(v::AbstractVector) = !isempty(v) && any(x -> x isa AbstractVector, v)

"""
    _normalise_phase_groups(vars_phase, dim_data) -> Vector{Vector{Int}}

Normalize the parsed `reduce_phase` rows into ≥1 disjoint, sorted, deduped groups. A vector
containing any `AbstractVector` element becomes multiple independent
groups; bare integers among them become singleton groups (`5` → `[5]`).
"""
function _normalise_phase_groups(vars_phase, dim_data::Int)
    if !_is_multi_group(vars_phase)
        return [_normalise_vars(vars_phase, collect(1:dim_data), "reduce_phase", "1:dim_data")]
    end
    groups = Vector{Int}[]
    for g in vars_phase
        gv = g isa Integer ? [Int(g)] : sort(unique(Int.(g)))
        push!(groups, gv)
    end
    all(g -> issubset(g, 1:dim_data), groups) ||
        throw(ArgumentError("every reduce_phase group must be a subset of 1:$dim_data"))
    seen = Int[]
    for (k, g) in enumerate(groups)
        overlap = intersect(g, seen)
        isempty(overlap) || throw(ArgumentError(
            "reduce_phase groups must be disjoint — variable(s) $overlap claimed by " *
            "group $k and an earlier group"))
        append!(seen, g)
    end
    return groups
end

"""
    _normalise_phase_reducers(reducer_phase, n_groups) -> Vector{<:Reducer}

Pair the parsed `reduce_phase` reducer(s) with `n_groups` groups. A scalar `Reducer` broadcasts
to every group; a `Vector{<:Reducer}` must match `n_groups` and pairs
positionally.
"""
_normalise_phase_reducers(spec::Reducer, n_groups::Int) = fill(spec, n_groups)
function _normalise_phase_reducers(specs::AbstractVector{<:Reducer}, n_groups::Int)
    length(specs) == n_groups || throw(DimensionMismatch(
        "reduce_phase has $(length(specs)) reducers but specifies " *
        "$n_groups group(s)"))
    return collect(specs)
end

"""
    _normalise_delay_reducers(reducer_delay, n) -> Vector{<:Reducer}

Pair the parsed `reduce_delay` reducer(s) with `n` rows (no grouping, unlike
[`_normalise_phase_reducers`](@ref)). A scalar broadcasts; a `Vector` (sorted by row by
`_parse_reduce_delay`) must match `n` and pairs positionally.
"""
_normalise_delay_reducers(spec::Reducer, n::Int) = fill(spec, n)
function _normalise_delay_reducers(specs::AbstractVector{<:Reducer}, n::Int)
    length(specs) == n || throw(DimensionMismatch(
        "reduce_delay has $(length(specs)) reducers but specifies " *
        "$n variable(s)"))
    return collect(specs)
end

## Reduction keyword parsing ##
# `reduce_delay`/`reduce_phase` are parsed into the `(reducer, rows)` pairs the fit
# helpers below take.

_parse_reduce_delay(::Nothing) = (nothing, nothing)
_parse_reduce_delay(r::Reducer) = (r, nothing)
_parse_reduce_delay(rows::_Rows) = isempty(rows) ? (nothing, nothing) : (PCAReducer(), rows)
_parse_reduce_delay(p::Pair{<:_Rows, <:Reducer}) = (p.second, p.first)
function _parse_reduce_delay(v::AbstractVector)
    isempty(v) && return (nothing, nothing)
    rows, reducers = Int[], Reducer[]
    for e in v
        if e isa Int
            push!(rows, e)
            push!(reducers, PCAReducer())
        elseif e isa Pair{<:_Rows, <:Reducer}
            for r in e.first
                push!(rows, r)
                push!(reducers, e.second)
            end
        elseif e isa AbstractVector
            throw(ArgumentError("reduce_delay reduces each delayed row on its own, so it " *
                                "takes a flat list of rows; to pool rows, use `reduce_phase`"))
        else
            throw(ArgumentError("a reduce_delay entry must be an `Int` row or a " *
                                "`rows => reducer` pair, got $(repr(e))"))
        end
    end
    allunique(rows) || throw(ArgumentError("reduce_delay names a row twice: $rows"))
    perm = sortperm(rows)
    return (reducers[perm], rows[perm])
end
function _parse_reduce_delay(x)
    throw(ArgumentError("reduce_delay takes `nothing`, a reducer, rows, a `rows => " *
                        "reducer` pair, or a vector of rows and pairs; got $(repr(x))"))
end

_parse_reduce_phase(::Nothing) = (nothing, nothing)
_parse_reduce_phase(r::Reducer) = (r, nothing)
_parse_reduce_phase(rows::_Rows) = isempty(rows) ? (nothing, nothing) : (PCAReducer(), rows)
_parse_reduce_phase(p::Pair{<:AbstractVector, <:Reducer}) = (p.second, p.first)
_parse_reduce_phase(p::Pair{Int, <:Reducer}) = (p.second, p.first)
function _parse_reduce_phase(v::AbstractVector)
    isempty(v) && return (nothing, nothing)
    groups, reducers = Vector{Int}[], Reducer[]
    for e in v
        if e isa _Rows
            push!(groups, e isa Int ? [e] : collect(e))
            push!(reducers, PCAReducer())
        elseif e isa Pair{<:_Rows, <:Reducer}
            push!(groups, e.first isa Int ? [e.first] : collect(e.first))
            push!(reducers, e.second)
        elseif e isa Pair
            throw(ArgumentError("a `group => reducer` pair inside a reduce_phase list " *
                                "takes one flat group, got $(repr(e.first))"))
        else
            throw(ArgumentError("a reduce_phase entry must be a group of rows or a " *
                                "`group => reducer` pair, got $(repr(e))"))
        end
    end
    return (reducers, groups)
end
function _parse_reduce_phase(x)
    throw(ArgumentError("reduce_phase takes `nothing`, a reducer, rows, groups, a " *
                        "`groups => reducer` pair, or a vector of groups and pairs; got $(repr(x))"))
end

## Core fit entry point ##

"""
    _fit_embedding(Y, d, τ=1; delay=1:size(Y,1), asinh=false, reduce_delay=PCAReducer(),
                   reduce_phase=nothing) -> Embedding{T}

Fit the encoding pipeline on training data `Y` (`dim_data × N`) and return an
[`Embedding`](@ref) holding the fitted [`Encoder`](@ref) and its phase-space
representation `z`.

The pipeline:
1. `std_data` — z-score each input variable.
2. `asinh_data` (optional) — elementwise `asinh`.
3. Delay-embed the selected `delay` rows into `d`-step windows.
4. `reduce_delay` — per-variable reduction across the delay window.
5. `std_delay` (conditional) — z-score between the two reducers, only when
   `reduce_delay` actually reduced something *and* `reduce_phase` follows.
6. `reduce_phase` — reduction of pooled row groups to the final phase space.
7. `std_phase` — z-score the final phase coordinates.

`delay=nothing`/`delay=[]` skips delay embedding entirely (`n′ = N`).

## Reduction keywords

`reduce_delay` and `reduce_phase` each take `nothing` (stage off), a reducer spec
([`PCAReducer`](@ref)/[`UMAPReducer`](@ref)/[`DMapsReducer`](@ref)/[`PaCMAPReducer`](@ref)),
rows, or `rows => reducer` pairs. Rows given without a reducer use `PCAReducer()`.

| Value | `reduce_delay` | `reduce_phase` |
|---|---|---|
| `r::Reducer` | every delayed row, each with `r` | every row, one group, with `r` |
| `rows` (flat `Int`s) | those rows, each with `PCAReducer()` | one group, `PCAReducer()` |
| `rows => r` | those rows, each with `r` | one group (flat `rows`) or several groups sharing `r` (nested `rows`) |
| a vector of entries | each `Int` or `rows => r` entry, per row | each entry is a group (`Int`, rows, or `group => r`) |

!!! warning
    `reduce_delay = [1, 2] => r` reduces row 1 and row 2 separately, each with `r`.
    `reduce_phase = [1, 2] => r` pools rows 1 and 2 into one group. A flat
    `reduce_phase` vector is always one group: `reduce_phase = [5, 6]` is one group of
    two, and `reduce_phase = [[5], [6]]` is two groups.

Rows in `reduce_delay` must be a subset of `delay`, and `reduce_delay` takes no nested
groups. `reduce_phase` groups must be disjoint. Variables in no group pass through
unchanged. A group with 0 pooled rows is dropped silently; a group with exactly 1 is
dropped with a `@warn`.

## Keywords

- `delay`: which rows to delay-embed. `nothing`/`[]` skips it entirely. A variable
  with `d = 1` is dropped from the stored `vars_delay`, `d`, and `τ`.
- `asinh::Bool=false`: apply `asinh` to the z-scored data before delay
  embedding, to stabilize variance ahead of the reduction stages.
  Independent of any `asinh` on [`Decoder`](@ref)/[`Propagator`](@ref) targets.
- `reduce_delay=PCAReducer()`: per-variable reduction of each delay block.
- `reduce_phase=nothing`: pooled reduction into phase space.
"""
function _fit_embedding(
        Y::AbstractMatrix{T},
        d::Union{Int, AbstractVector{Int}},
        τ::Union{Int, AbstractVector{Int}} = 1;
        delay::Union{Nothing, Int, AbstractVector{Int}} = 1:size(Y, 1),
        asinh::Bool = false,
        reduce_delay = PCAReducer(),
        reduce_phase = nothing
) where {T <: AbstractFloat}
    reducer_delay, vars_delay = _parse_reduce_delay(reduce_delay)
    reducer_phase, vars_phase = _parse_reduce_phase(reduce_phase)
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

    vars_delay_vec = _normalise_vars(vars_delay, delay_vec, "reduce_delay rows", "delay")
    specs_delay = isnothing(reducer_delay) ? nothing :
                  _normalise_delay_reducers(reducer_delay, length(vars_delay_vec))
    delay_vec, d_vec, τ_vec, vars_delay_vec, specs_delay = _drop_unit_windows(
        delay_vec, d_vec, τ_vec, vars_delay_vec, specs_delay)

    s0, Y_std = _fit_std(Y)
    a0 = asinh ? _ASINH : _NO
    apply!(Y_std, a0, Y_std)

    drows = delay_rows(dim_data, delay_vec, d_vec)
    X = Matrix{T}(undef, drows, n)
    delay_embed!(X, Y_std, d_vec, τ_vec, delay_vec)

    r0, Z_delay = if isnothing(reducer_delay)
        (_NO, copy(X))
    else
        _fit_delay_reducer(X, delay_vec, vars_delay_vec, dim_data, d_vec, specs_delay)
    end

    # Standardize between the two reducers only when it earns its keep: a real delay
    # reduction happened AND a phase reducer follows. Otherwise the mandatory std_phase
    # below already standardizes this data.
    s1, Z_delay = (r0 isa DelayReducer && !isnothing(reducer_phase)) ?
                  _fit_std(Z_delay) : (_NO, Z_delay)

    r1, Z_phase = if isnothing(reducer_phase)
        (_NO, copy(Z_delay))
    else
        r0_vars = r0 isa DelayReducer ? r0.vars_reduce_delay : Int[]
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
function predict(emb::Embedding, y::AbstractVector{<:Union{Missing, Real}})
    predict(emb.encoder, y)
end
