## Embedding ##

"""
    Embedding(d; τ=1, transform=nothing, bound=nothing, reduce_delay=PCAReducer(),
              reduce_phase=nothing) -> Embedding
    train(emb::Embedding, y) -> Embedding

An embedding description: the delay `d` and lag `τ`, and the stages of the encoding
pipeline. It holds no data. [`train`](@ref) fits it to data `y` and returns a trained
`Embedding` with the same settings, a fitted encoder and its phase-space representation
`z = predict(encoder, y)`. `train` never changes `emb`.

`d` (required) and `τ` each take an `Int` for every variable, one `Int` per variable, or
`rows => k` pairs, where the rows left out get 1: `d = [1:2 => 2, 4 => 5]` is
`d = [2, 2, 1, 5]` for 4 variables. A variable with `d = 1` is not delayed. A vector of
`Int`s as the only argument is always `d`, never data. See [`_fit_embedding`](@ref) for the
other keywords.

Preferred data inputs for `train`: `StateSpaceSet`, `ColVecs`, `RowVecs`, or
`AbstractVector{<:AbstractVector}`. A plain `AbstractMatrix` is accepted too (as
`dims × samples`, with a warning).

# Fields
- `d`, `τ`, `transform`, `bound`, `reduce_delay`, `reduce_phase`: the settings.
- `encoder`: the fitted [`Encoder`](@ref), or `nothing` before `train`.
- `z::StateSpaceSet{P, T}`: the phase-space embedding (`n′` time samples in `P` dims),
  or `nothing` before `train`. Index `emb.z[t]` for an `SVector{P, T}`, or `emb.z[:, j]`
  for the `j`-th phase coordinate's time series.

The first type parameter is the element type `T` of a trained embedding, and `Nothing`
for a description.

`plot(emb; idxs, t0, tgrad, talpha)` draws `z` against time or as a 2D/3D phase-space path
(needs Plots.jl; see `?RecipesBase.apply_recipe`).

!!! warning
    A `NaN`-containing delay point (from `missing`/`NaN` in the input) is excluded from
    `reduce_delay`/`reduce_phase` fitting, and comes out as a `NaN` phase coordinate in
    `z` — no out-of-sample extension is attempted on incomplete input.
"""
struct Embedding{T, E <: Union{Nothing, Encoder}, Z <: Union{Nothing, StateSpaceSet},
    D, Tau, Tr, B, RD, RP}
    d::D
    τ::Tau
    transform::Tr
    bound::B
    reduce_delay::RD
    reduce_phase::RP
    encoder::E
    z::Z

    # A description: settings only
    function Embedding(d::D, τ::Tau, transform::Tr, bound::B, reduce_delay::RD,
            reduce_phase::RP) where {D, Tau, Tr, B, RD, RP}
        _check_delay_spec(d, "d")
        _check_delay_spec(τ, "τ")
        d, τ = _own(d), _own(τ)    # a later change to the caller's vector leaves this as is
        return new{Nothing, Nothing, Nothing, D, Tau, Tr, B, RD, RP}(
            d, τ, transform, bound, reduce_delay, reduce_phase, nothing, nothing)
    end

    # A trained embedding: the settings of `spec`, a fitted encoder and its `z`
    function Embedding(spec::Embedding{Nothing}, encoder::Encoder{T},
            z::StateSpaceSet{P, T}) where {T <: AbstractFloat, P}
        outdim(encoder) == P || throw(DimensionMismatch(
            "z has dim $P but outdim(encoder) = $(outdim(encoder))"))
        return new{T, typeof(encoder), typeof(z), typeof(spec.d), typeof(spec.τ),
            typeof(spec.transform), typeof(spec.bound), typeof(spec.reduce_delay),
            typeof(spec.reduce_phase)}(spec.d, spec.τ, spec.transform, spec.bound,
            spec.reduce_delay, spec.reduce_phase, encoder, z)
    end
end

function Embedding(d; τ = 1, transform = nothing, bound = nothing,
        reduce_delay = PCAReducer(), reduce_phase = nothing)
    return Embedding(d, τ, transform, bound, reduce_delay, reduce_phase)
end

# Data in place of `d`: say how to train instead
function Embedding(
        y::Union{AbstractMatrix, StateSpaceSet, ColVecs, RowVecs,
            AbstractVector{<:AbstractVector}, AbstractVector{<:Union{
                Missing, AbstractFloat}}};
        kwargs...)
    throw(ArgumentError("Embedding(d; …) takes the delay, not data: build " *
                        "Embedding(d; τ, …), then train(emb, y)"))
end

_own(x::AbstractVector) = copy(x)
_own(x) = x

# `d` and `τ`: the checks of `_parse_delay` that need no data, with its messages. The
# variable count is chosen to fit `x`; `train` checks it against the data.
function _check_delay_spec(x, name::String)
    n = if x isa Integer
        1
    elseif x isa AbstractVector && !isempty(x) && all(e -> e isa Int, x)
        length(x)
    else
        _, rows = _parse_rowspec(x, Int, name, "value", nothing,
            "$name takes `rows => value` pairs, not nested rows")
        rows === nothing ? 1 : max(1, maximum(vcat(rows)))
    end
    _parse_delay(x, n, name)
    return nothing
end

"""
    train(emb::Embedding, y) -> Embedding

Fit the embedding description `emb` to data `y` and return a trained [`Embedding`](@ref).
`emb` is not changed. A trained `emb` is fitted again from its settings.
"""
function train(emb::Embedding, y::_Input)
    return _train_embedding(emb, _to_colmajor(y))
end
function train(emb::Embedding, y::AbstractVector{<:Union{Missing, Real}})
    return _train_embedding(emb, _targets_to_colmajor(y))
end

function _train_embedding(emb::Embedding, Y::AbstractMatrix)
    spec = Embedding(emb.d, emb.τ, emb.transform, emb.bound, emb.reduce_delay,
        emb.reduce_phase)
    encoder, z = _fit_embedding(Y, emb.d, emb.τ; emb.transform, emb.bound,
        emb.reduce_delay, emb.reduce_phase)
    return Embedding(spec, encoder, z)
end

_istrained(::Embedding{Nothing}) = false
_istrained(::Embedding) = true
_train_hint(::Embedding) = "train(emb, y)"

# Every use of the fitted parts of an `Embedding`, `Propagator` or `Decoder` goes through
# this check
function _check_trained(x, what::String)
    _istrained(x) || throw(ArgumentError(
        "$what needs a trained $(nameof(typeof(x))): use $(_train_hint(x)) first"))
    return x
end

# `y` for a part fitted on `emb`: the training data (`n + w - 1` samples for a window of `w`)
# or its last `n`, aligned with `z`. Any other length is a different data set.
function _check_y_length(emb::Embedding, y)
    n = length(emb.z)
    N = y isa AbstractMatrix ? size(y, 2) : length(y)    # a Matrix is dims × samples
    w = delay_window(emb.encoder.d, emb.encoder.τ)
    N == n || N == n + w - 1 ||
        throw(DimensionMismatch(
            "y has $N samples; the Embedding was trained on $(n + w - 1) (its z has $n). " *
            "Pass the training data, or its last $n samples"))
    return nothing
end

Base.eltype(::Embedding{T}) where {T} = T
Base.size(emb::Embedding) = size(_check_trained(emb, "size").encoder)
Base.size(emb::Embedding, i::Int) = size(emb)[i]
Base.length(emb::Embedding) = length(_check_trained(emb, "length").z)

## Fitting helpers ##
# Each returns `(stage, out)`: a fitted stage or `NoStage()`, and the data after applying
# it. `_fit_std` itself lives in preproc/standardize.jl, shared with the propagator's
# `extend_phase` fitting.

## AbstractReducer specs ##
# SciML/MLJ-style spec objects selecting the dimensionality-reduction stage. Pass as
# reduce_delay=…/reduce_phase=…; `nothing` skips the stage.
#
# If a named field below (or its downstream spelling, e.g. n_components -> maxoutdim) is
# also set inside `kwargs`, construction throws `ArgumentError`.

"""
    AbstractReducer

Supertype for dimensionality-reduction specs: [`PCAReducer`](@ref),
[`UMAPReducer`](@ref), [`DiffusionMapReducer`](@ref), [`PaCMAPReducer`](@ref) and
[`LocalMAPReducer`](@ref). `nothing` skips the reduction stage.
"""
abstract type AbstractReducer end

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
struct PCAReducer <: AbstractReducer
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
                predict=NadarayaWatson(), min_components=2, kwargs=NamedTuple())

UMAP reduction: `fit(UMAP(; n_components, n_neighbors, kwargs...), B)`, or a
`Consensus` of `n_embeddings` such fits (see [`UMAP`](@ref) and [`Consensus`](@ref)).

- `n_components`, `pratio`, `min_components`: as in [`PCAReducer`](@ref) — if
  `n_components` is `nothing`, it's estimated from a preliminary PCA at
  variance ratio `pratio`.
- `n_neighbors`: k-NN graph size. `nothing` (default) keeps `UMAP`'s default (`15`), a
  fixed structure dial, not one that scales with sample size (unlike
  [`DiffusionMapReducer`](@ref)'s).
- `n_embeddings::Int=1`: number of UMAP fits combined by Procrustes consensus. The members
  share one fuzzy graph.
- `predict`: how new points are embedded. A [`NadarayaWatson`](@ref) (default) fits a
  kernel mean of the training embedding over the reducer's input `B` (the standardized delay
  windows for `reduce_delay`, the phase coordinates for `reduce_phase`). It is fast and
  deterministic, and its output stays inside the range of the training embedding. Its
  bandwidth is computed once at fit; a given `bandwidth` is a distance in `B`. The training
  `z` is also this kernel mean, so it is a smoothed form of the method's own embedding.
  `nothing` uses UMAP's own transform, a short stochastic optimization.
- `kwargs`: `UMAP` keywords (e.g. `min_dist`, `spread`, `n_epochs`), plus `statistic`
  (an [`AbstractConsensusStatistic`](@ref)), `threaded` and `rng`.
"""
struct UMAPReducer <: AbstractReducer
    n_components::Union{Nothing, Int}
    pratio::Float64
    n_neighbors::Union{Nothing, Int}
    n_embeddings::Int
    predict::Union{Nothing, NadarayaWatson}
    min_components::Int
    kwargs::NamedTuple
end
function UMAPReducer(; n_components::Union{Nothing, Int} = nothing, pratio::Real = 0.9,
        n_neighbors::Union{Nothing, Int} = nothing,
        n_embeddings::Union{Nothing, Int} = nothing,
        predict::Union{Nothing, NadarayaWatson} = NadarayaWatson(),
        min_components::Int = 2, kwargs::NamedTuple = NamedTuple())
    min_components ≥ 1 ||
        throw(ArgumentError("min_components must be ≥ 1, got $min_components"))
    explicit = Tuple(n
    for (n, v) in ((:n_neighbors, n_neighbors), (:n_embeddings, n_embeddings))
    if v !== nothing)
    _check_no_kwargs_overlap(kwargs, explicit...)
    UMAPReducer(n_components, Float64(pratio), n_neighbors, something(n_embeddings, 1),
        predict, min_components, kwargs)
end

"""
    DiffusionMapReducer(; n_components=nothing, pratio=0.9, n_neighbors=nothing,
                bandwidth=VariableBandwidth(), predict=NadarayaWatson(), min_components=2,
                kwargs=NamedTuple())

Diffusion-map reduction.

- `n_components`, `pratio`, `min_components`: as in [`PCAReducer`](@ref).
- `bandwidth`: the kernel spec ([`AbstractBandwidth`](@ref)), which also holds `epsilon`.
- `n_neighbors`: k-NN graph size. `nothing` (default) defers to
  `DiffusionMaps.fit`'s own `ceil(√n)` default.
- `predict`: how new points are embedded. A [`NadarayaWatson`](@ref) (default) fits a
  kernel mean of the training embedding over the reducer's input `B` (the standardized delay
  windows for `reduce_delay`, the phase coordinates for `reduce_phase`). It is fast and
  deterministic, and its output stays inside the range of the training embedding. Its
  bandwidth is computed once at fit; a given `bandwidth` is a distance in `B`. The training
  `z` is also this kernel mean, so it is a smoothed form of the method's own embedding.
  `nothing` uses the Nyström extension, which is unreliable far from the training data.
- `kwargs`: other fields of [`DiffusionMap`](@ref) (`alpha`, `t`, `maxiter`, `tol`,
  `sigma`).

`n_components`/`pratio` is not the same thing as [`VariableBandwidth`](@ref)'s
`d`. `d` is a *local* intrinsic-dimension estimate
that sets the kernel's bandwidth-normalization exponents; `n_components` is
a *global* truncation choice, how many of the operator's eigenvectors to
keep. `n_components ≥ ⌈d⌉` is a sensible floor, but `n_components >> d` is
normal for forecasting.
"""
struct DiffusionMapReducer{B <: AbstractBandwidth} <: AbstractReducer
    n_components::Union{Nothing, Int}
    pratio::Float64
    n_neighbors::Union{Nothing, Int}
    bandwidth::B
    predict::Union{Nothing, NadarayaWatson}
    min_components::Int
    kwargs::NamedTuple
end
function DiffusionMapReducer(;
        n_components::Union{Nothing, Int} = nothing, pratio::Real = 0.9,
        n_neighbors::Union{Nothing, Int} = nothing,
        bandwidth::Union{Nothing, AbstractBandwidth} = nothing,
        predict::Union{Nothing, NadarayaWatson} = NadarayaWatson(),
        min_components::Int = 2, kwargs::NamedTuple = NamedTuple())
    min_components ≥ 1 ||
        throw(ArgumentError("min_components must be ≥ 1, got $min_components"))
    explicit = Tuple(n
    for (n, v) in ((:n_neighbors, n_neighbors), (:bandwidth, bandwidth))
    if v !== nothing)
    _check_no_kwargs_overlap(kwargs, explicit...)
    DiffusionMapReducer(n_components, Float64(pratio), n_neighbors,
        something(bandwidth, VariableBandwidth()), predict, min_components, kwargs)
end

"""
    PaCMAPReducer(; n_components=nothing, pratio=0.9, n_neighbors=nothing, n_embeddings=1,
                  predict=NadarayaWatson(), min_components=2, kwargs=NamedTuple())

PaCMAP reduction: `fit(Consensus(PaCMAP(; …), n_embeddings), B; rng)` (see
[`PaCMAP`](@ref) and [`Consensus`](@ref)).

- `n_components`, `pratio`, `min_components`: as in [`PCAReducer`](@ref). If
  `n_components` is `nothing`, it is estimated from a preliminary PCA at variance ratio
  `pratio`, as for [`UMAPReducer`](@ref) and [`DiffusionMapReducer`](@ref).
- `n_neighbors`: neighbor pairs per point. `nothing` (default) keeps `PaCMAP`'s default
  (`10`). To use the reference's size-adaptive rule, pass `n_neighbors=nothing` inside
  `kwargs`.
- `n_embeddings::Int=1`: number of PaCMAP fits combined by Procrustes consensus. The members
  share one neighbor graph; each draws its own mid-near and further pairs.
- `predict`: how new points are embedded. A [`NadarayaWatson`](@ref) (default) fits a
  kernel mean of the training embedding over the reducer's input `B` (the standardized delay
  windows for `reduce_delay`, the phase coordinates for `reduce_phase`). It is fast and
  deterministic, and its output stays inside the range of the training embedding. Its
  bandwidth is computed once at fit; a given `bandwidth` is a distance in `B`. The training
  `z` is also this kernel mean, so it is a smoothed form of the method's own embedding.
  `nothing` uses PaCMAP's own `predict` (below).
- `kwargs`: `PaCMAP` keywords (e.g. `MN_ratio`, `FP_ratio`, `lr`, `num_iters`,
  `apply_pca`), plus `statistic` (an [`AbstractConsensusStatistic`](@ref)), `threaded` and
  `rng`.

PaCMAP has no closed-form out-of-sample map: its own `predict` on new points re-optimizes
a small Adam loop against the frozen training embedding. This costs more per call than
[`PCAReducer`](@ref), but the cost scales with the number of new points only, not the
training set size. It is deterministic and allocates fresh state per call.
"""
struct PaCMAPReducer <: AbstractReducer
    n_components::Union{Nothing, Int}
    pratio::Float64
    n_neighbors::Union{Nothing, Int}
    n_embeddings::Int
    predict::Union{Nothing, NadarayaWatson}
    min_components::Int
    kwargs::NamedTuple
end
function PaCMAPReducer(; n_components::Union{Nothing, Int} = nothing, pratio::Real = 0.9,
        n_neighbors::Union{Nothing, Int} = nothing,
        n_embeddings::Union{Nothing, Int} = nothing,
        predict::Union{Nothing, NadarayaWatson} = NadarayaWatson(),
        min_components::Int = 2, kwargs::NamedTuple = NamedTuple())
    min_components ≥ 1 ||
        throw(ArgumentError("min_components must be ≥ 1, got $min_components"))
    explicit = Tuple(n
    for (n, v) in ((:n_neighbors, n_neighbors), (:n_embeddings, n_embeddings))
    if v !== nothing)
    _check_no_kwargs_overlap(kwargs, explicit...)
    PaCMAPReducer(n_components, Float64(pratio), n_neighbors, something(n_embeddings, 1),
        predict, min_components, kwargs)
end

"""
    LocalMAPReducer(; n_components=nothing, pratio=0.9, n_neighbors=nothing, n_embeddings=1,
                    predict=NadarayaWatson(), min_components=2, kwargs=NamedTuple())

LocalMAP reduction: `fit(Consensus(LocalMAP(; …), n_embeddings), B; rng)` (see
[`LocalMAP`](@ref) and [`Consensus`](@ref)). LocalMAP is PaCMAP with a local graph adjustment
in its last phase, so every keyword is as in [`PaCMAPReducer`](@ref).

- `kwargs`: `LocalMAP` keywords (those of `PaCMAP`, plus `low_dist_thres`), and `statistic`,
  `threaded` and `rng` as in [`PaCMAPReducer`](@ref).
"""
struct LocalMAPReducer <: AbstractReducer
    n_components::Union{Nothing, Int}
    pratio::Float64
    n_neighbors::Union{Nothing, Int}
    n_embeddings::Int
    predict::Union{Nothing, NadarayaWatson}
    min_components::Int
    kwargs::NamedTuple
end
function LocalMAPReducer(; n_components::Union{Nothing, Int} = nothing, pratio::Real = 0.9,
        n_neighbors::Union{Nothing, Int} = nothing,
        n_embeddings::Union{Nothing, Int} = nothing,
        predict::Union{Nothing, NadarayaWatson} = NadarayaWatson(),
        min_components::Int = 2, kwargs::NamedTuple = NamedTuple())
    p = PaCMAPReducer(; n_components, pratio, n_neighbors, n_embeddings, predict,
        min_components, kwargs)
    LocalMAPReducer(p.n_components, p.pratio, p.n_neighbors, p.n_embeddings, p.predict,
        p.min_components, p.kwargs)
end

# PCA keyword bundle: `maxoutdim = n_components` with `pratio = 1.0` (`fit(PCA, ...)` applies
# 0.99 otherwise), else `pratio`. `pratio = 1.0` still stops at the numerical rank;
# `_fit_one_reducer` warns when that is below `n_components`.
function _pca_kw(spec::AbstractReducer)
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
# in. Shared by `_reducer_nc` (UMAP/DiffusionMap) and `_fit_one_reducer(::PCAReducer)`.
function _floor_nc(spec::AbstractReducer, nc::Int, available::Int)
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

# Output dimension for UMAP/DiffusionMap: explicit n_components, else a preliminary PCA estimate,
# floored to spec.min_components.
#
# Do not replace `fit(PCA, ...)` below with a hand-rolled eigvals-only cutoff — tried and
# reverted (no speedup at this domain's block sizes; re-derived an unexported
# MultivariateStats cutoff that could drift from a future release).
function _reducer_nc(spec::AbstractReducer, B)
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
function _nn_kw(spec::AbstractReducer)
    spec.n_neighbors === nothing ? (;) : (; n_neighbors = spec.n_neighbors)
end

function _fit_one_reducer(spec::UMAPReducer, B)
    return _with_predict(_fit_method(UMAP, spec, B), spec.predict, B)
end
function _fit_one_reducer(spec::DiffusionMapReducer, B)
    dm = DiffusionMap(; n_components = _reducer_nc(spec, B), bandwidth = spec.bandwidth,
        _nn_kw(spec)..., spec.kwargs...)
    model = fit(dm, B)
    return _with_predict(model, spec.predict, B)
end
function _fit_one_reducer(spec::PaCMAPReducer, B)
    return _with_predict(_fit_method(PaCMAP, spec, B), spec.predict, B)
end
function _fit_one_reducer(spec::LocalMAPReducer, B)
    return _with_predict(_fit_method(LocalMAP, spec, B), spec.predict, B)
end

# Fit a ManifoldApproximations method `M`, or a `Consensus` of `spec.n_embeddings` of them.
# `spec.kwargs` holds fields of `M`, plus `statistic` and `threaded` for the consensus and
# `rng` for `fit`.
function _fit_method(M, spec, B)
    kw = spec.kwargs
    method = M(; n_components = _reducer_nc(spec, B), _nn_kw(spec)...,
        Base.structdiff(kw, NamedTuple{(:statistic, :threaded, :rng)})...)
    consensus_kw = NamedTuple(k => kw[k] for k in (:statistic, :threaded) if haskey(kw, k))
    fit_kw = NamedTuple(k => kw[k] for k in (:rng,) if haskey(kw, k))
    n = spec.n_embeddings
    return fit(n == 1 ? method : Consensus(method, n; consensus_kw...), B; fit_kw...)
end

# A reducer spec's `predict` keyword: `nothing` keeps the model's own out-of-sample map; a
# `NadarayaWatson` is fitted from the training block `B` to its embedding.
_with_predict(model, ::Nothing, B) = model
_with_predict(model, alg::NadarayaWatson, B) = fit(alg, B, predict(model))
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
    _fit_delay_reducer(X, idxs, d, specs) -> (DelayReducer or NoStage, Z)

Fit `specs[i]` independently on the `d[idxs[i]]`-row delay block of `idxs[i]`, and add the
fitted `seasonal` clock rows as they are. Return `NoStage`/`X` unchanged if both are empty.
"""
function _fit_delay_reducer(
        X::AbstractMatrix{T},
        idxs::Vector{Int},
        d::Vector{Int},
        specs::Vector{<:AbstractReducer},
        seasonal::AbstractDict{Int} = Dict{Int, SeasonalFeatures{T}}()
) where {T <: AbstractFloat}
    if isempty(idxs) && isempty(seasonal)
        return _NO, copy(X)
    end
    blocks = _extract_delay_blocks(X, idxs, d)
    reducers = Any[_fit_one_reducer(specs[i],
                       _finite_columns(blocks[i],
                           "variable $(idxs[i]) (see `Embedding`'s docstring)"))
                   for i in eachindex(idxs)]
    all_idxs = [idxs; collect(keys(seasonal))]
    append!(reducers, values(seasonal))
    perm = sortperm(all_idxs)
    reducers = [r for r in reducers[perm]]
    dr = DelayReducer(T, all_idxs[perm], reducers)
    Z_out = _apply_delay_reducer_alloc(dr, X, d)
    return dr, Z_out
end

"""
    _fit_phase_reducer(Z_in, specs, idxs_reduced_phase, spans, dim_data) -> (PhaseReducer or NoStage, Z)

Fit `specs[k]` independently on the pooled rows of `Z_in` named by
`idxs_reduced_phase[k]`. An empty group is dropped silently; a 1-row group is
dropped with a `@warn` (reducing one row is meaningless) — either way its
variables fall through to `pos_passthrough`. Returns `NoStage`/`Z_in` unchanged
if every group degenerates.
"""
function _fit_phase_reducer(
        Z_in::AbstractMatrix{T}, specs::Vector{<:AbstractReducer},
        idxs_reduced_phase::Vector{Vector{Int}}, spans::Vector{UnitRange{Int}}, dim_data::Int
) where {T <: AbstractFloat}
    n = size(Z_in, 2)
    kept_pos = Vector{UnitRange{Int}}[]
    kept_idxs = Vector{Int}[]
    kept_specs = AbstractReducer[]
    claimed = Int[]
    for (k, g) in enumerate(idxs_reduced_phase)
        pos = _merge_var_ranges(spans, g)
        n_pos = sum(length, pos; init = 0)
        if n_pos == 0
            continue
        elseif n_pos == 1
            @warn "reduce_phase group $k (variables $g) needs more than 1 pooled row to " *
                  "reduce (got 1); skipping — kept at raw (unreduced) value."
            continue
        end
        push!(kept_pos, pos)
        push!(kept_idxs, g)
        push!(kept_specs, specs[k])
        append!(claimed, g)
    end
    pos_passthrough = _merge_var_ranges(spans, sort(setdiff(1:dim_data, claimed)))
    isempty(kept_pos) && return _NO, copy(Z_in)

    Z_groups = Vector{Any}(undef, length(kept_pos))
    for (i, pos) in enumerate(kept_pos)
        n_pos = sum(length, pos; init = 0)
        Z_groups[i] = length(pos) == 1 ? view(Z_in, only(pos), :) :
                      _gather_ranges!(Matrix{T}(undef, n_pos, n), Z_in, pos)
    end
    reducers = [_fit_one_reducer(kept_specs[i],
                    _finite_columns(Z_groups[i],
                        "reduce_phase group $i (see `Embedding`'s docstring)"))
                for i in eachindex(kept_pos)]
    pr = PhaseReducer(T, kept_idxs, kept_pos, reducers, pos_passthrough)

    Z = Matrix{T}(undef, pr.outdim, n)
    row = 1
    for (i, Z_group) in enumerate(Z_groups)
        od = pr.outdims[i]
        copyto!(view(Z, row:(row + od - 1), :), _predict_masked(pr.reducers[i], Z_group))
        row += od
    end
    _gather_ranges!(view(Z, row:pr.outdim, :), Z_in, pos_passthrough)
    return pr, Z
end

function _extract_delay_blocks(
        X::AbstractMatrix{T}, idxs::Vector{Int}, d::Vector{Int}) where {T}
    starts = cumsum([1; d])
    return [Matrix{T}(view(X, starts[i]:(starts[i + 1] - 1), :)) for i in idxs]
end

function _apply_delay_reducer_alloc(
        dr::DelayReducer{T, R}, Z_in::AbstractMatrix{T}, d::Vector{Int}) where {T, R}
    Z_out = Matrix{T}(undef, _n_z_delay(dr, d), size(Z_in, 2))
    apply_delay_reducer!(Z_out, dr, Z_in, d)
    return Z_out
end

## Delay parsing ##

# Parse `d`/`τ` into one positive `Int` per variable. Rows the pairs leave out get 1.
function _parse_delay(x, dim_data::Int, name::String)
    v = if x isa Integer
        fill(Int(x), dim_data)
    elseif x isa AbstractVector && !isempty(x) && all(e -> e isa Int, x)
        length(x) == dim_data || throw(DimensionMismatch(
            "$name has $(length(x)) entries, expected one per variable ($dim_data)"))
        collect(Int, x)
    else
        vals, rows = _parse_rowspec(x, Int, name, "value", nothing,
            "$name takes `rows => value` pairs, not nested rows")
        rows === nothing && throw(ArgumentError(
            "$name takes an Int, one Int per variable, a `rows => value` pair, or a " *
            "vector of pairs; got $(repr(x))"))
        all(r -> 1 ≤ r ≤ dim_data, rows) ||
            throw(ArgumentError("$name rows must be in 1:$dim_data, got $rows"))
        out = ones(Int, dim_data)
        out[vcat(rows)] .= vals
        out
    end
    all(>(0), v) || throw(ArgumentError("every entry of $name must be positive, got $v"))
    return v
end

"""
    _is_multi_group(rows) -> Bool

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
    _normalise_phase_groups(rows, dim_data) -> Vector{Vector{Int}}

Normalize the parsed `reduce_phase` rows into ≥1 disjoint, sorted, deduped groups. A vector
containing any `AbstractVector` element becomes multiple independent
groups; bare integers among them become singleton groups (`5` → `[5]`).
"""
function _normalise_phase_groups(rows, dim_data::Int)
    if !_is_multi_group(rows)
        return [_parse_idxs(rows, 1:dim_data, "reduce_phase", "1:dim_data")]
    end
    groups = Vector{Int}[]
    for g in rows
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
    _normalise_phase_reducers(reducer, n_groups) -> Vector{<:AbstractReducer}

Pair the parsed `reduce_phase` reducer(s) with `n_groups` groups. A scalar `AbstractReducer` broadcasts
to every group; a `Vector{<:AbstractReducer}` must match `n_groups` and pairs
positionally.
"""
_normalise_phase_reducers(spec::AbstractReducer, n_groups::Int) = fill(spec, n_groups)
function _normalise_phase_reducers(specs::AbstractVector{<:AbstractReducer}, n_groups::Int)
    length(specs) == n_groups || throw(DimensionMismatch(
        "reduce_phase has $(length(specs)) reducers but specifies " *
        "$n_groups group(s)"))
    return collect(specs)
end

"""
    _normalise_delay_reducers(reducer, n) -> Vector{<:AbstractReducer}

Pair the parsed `reduce_delay` reducer(s) with `n` rows (no grouping, unlike
[`_normalise_phase_reducers`](@ref)). A scalar broadcasts; a `Vector` (sorted by row by
`_split_reduce_delay`) must match `n` and pairs positionally.
"""
_normalise_delay_reducers(spec::AbstractReducer, n::Int) = fill(spec, n)
function _normalise_delay_reducers(specs::AbstractVector{<:AbstractReducer}, n::Int)
    length(specs) == n || throw(DimensionMismatch(
        "reduce_delay has $(length(specs)) reducers but specifies " *
        "$n variable(s)"))
    return collect(specs)
end

## Reduction keyword parsing ##
# `_split_*` splits a keyword into `(reducer, rows)` as written; `_parse_*` also checks the
# rows and pairs one reducer with each variable (delay) or group (phase).

function _split_reduce_delay(x)
    _parse_rowspec(x, AbstractReducer, "reduce_delay", "reducer", PCAReducer(),
        "reduce_delay reduces each delayed row on its own, so it takes a flat list of " *
        "rows; to pool rows, use `reduce_phase`")
end

_split_reduce_phase(::Nothing) = (nothing, nothing)
_split_reduce_phase(r::AbstractReducer) = (r, nothing)
_split_reduce_phase(rows::_Rows) = isempty(rows) ? (nothing, nothing) : (PCAReducer(), rows)
_split_reduce_phase(p::Pair{<:AbstractVector, <:AbstractReducer}) = (p.second, p.first)
_split_reduce_phase(p::Pair{Int, <:AbstractReducer}) = (p.second, p.first)
function _split_reduce_phase(v::AbstractVector)
    isempty(v) && return (nothing, nothing)
    groups, reducers = Vector{Int}[], AbstractReducer[]
    for e in v
        if e isa _Rows
            push!(groups, e isa Int ? [e] : collect(e))
            push!(reducers, PCAReducer())
        elseif e isa Pair{<:_Rows, <:AbstractReducer}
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
function _split_reduce_phase(x)
    throw(ArgumentError("reduce_phase takes `nothing`, a reducer, rows, groups, a " *
                        "`groups => reducer` pair, or a vector of groups and pairs; got $(repr(x))"))
end

function _parse_reduce_delay(reduce_delay, d::Vector{Int})
    reducer, rows = _split_reduce_delay(reduce_delay)
    isnothing(reducer) && return (nothing, Int[])
    idxs = _parse_idxs(
        rows, findall(>(1), d), "reduce_delay rows", "the rows with d > 1")
    isempty(idxs) && return (nothing, Int[])
    return (_normalise_delay_reducers(reducer, length(idxs)), idxs)
end

function _parse_reduce_phase(reduce_phase, dim_data::Int)
    reducer, rows = _split_reduce_phase(reduce_phase)
    isnothing(reducer) && return (nothing, Vector{Int}[])
    groups = _normalise_phase_groups(rows, dim_data)
    return (_normalise_phase_reducers(reducer, length(groups)), groups)
end

## Core fit entry point ##

"""
    _fit_embedding(Y, d, τ=1; transform=nothing, bound=nothing,
                   reduce_delay=PCAReducer(), reduce_phase=nothing) -> (encoder, z)

Fit the encoding pipeline on training data `Y` (`dim_data × N`) and return the fitted
[`Encoder`](@ref) and its phase-space representation `z`. [`train`](@ref) calls it for an
[`Embedding`](@ref).

The pipeline:
1. `transform` (optional) — the per-variable data transform, `y ↦ f(y / s)`.
2. `std_data` — z-score each input variable.
3. Delay-embed row `i` into a `d[i]`-step window with lag `τ[i]`.
4. `reduce_delay` — per-variable reduction across the delay window.
5. `reduce_phase` — reduction of pooled row groups to the final phase space. It reads the
   output of step 4 unscaled. After a PCA in step 4, distances are those of the delay
   windows, so a row with more delays weighs more. UMAP and PaCMAP outputs have arbitrary
   units, which set the weight of each row in a pooled group.
6. `std_phase` — z-score the final phase coordinates.

## Delay arguments

`d` (required) and `τ` each take an `Int` for every row, one `Int` per row, `rows => k`,
or a vector of such pairs (e.g. `d = [1:2 => 2, 4 => 5]`). Rows the pairs leave out
get 1. A row with `d[i] = 1` is one row with no delay (its `τ` is set to 1). `d = 1` skips
delay embedding entirely (`n′ = N`).

## Reduction keywords

`reduce_delay` and `reduce_phase` each take `nothing` (stage off), a reducer spec
([`PCAReducer`](@ref)/[`UMAPReducer`](@ref)/[`DiffusionMapReducer`](@ref)/[`PaCMAPReducer`](@ref)/
[`LocalMAPReducer`](@ref)),
rows, or `rows => reducer` pairs. Rows given without a reducer use `PCAReducer()`.

| Value | `reduce_delay` | `reduce_phase` |
|---|---|---|
| `r::AbstractReducer` | every delayed row, each with `r` | every row, one group, with `r` |
| `rows` (flat `Int`s) | those rows, each with `PCAReducer()` | one group, `PCAReducer()` |
| `rows => r` | those rows, each with `r` | one group (flat `rows`) or several groups sharing `r` (nested `rows`) |
| a vector of entries | each `Int` or `rows => r` entry, per row | each entry is a group (`Int`, rows, or `group => r`) |

!!! warning
    `reduce_delay = [1, 2] => r` reduces row 1 and row 2 separately, each with `r`.
    `reduce_phase = [1, 2] => r` pools rows 1 and 2 into one group. A flat
    `reduce_phase` vector is always one group: `reduce_phase = [5, 6]` is one group of
    two, and `reduce_phase = [[5], [6]]` is two groups.

Rows in `reduce_delay` must have `d > 1`, and `reduce_delay` takes no nested groups.
`reduce_phase` groups must be disjoint. Variables in no group pass through unchanged. A group with 0 pooled rows is dropped silently; a group with exactly 1 is
dropped with a `@warn`.

## Keywords

- `transform=nothing`: per-variable data transform, with the grammar of `reduce_delay`:
  one function for every row, `rows => f`, or a vector of such pairs (e.g.
  `[[1, 3] => asinh, 2 => log]`). Row `i` becomes `f(y / sᵢ)`, `sᵢ` the standard deviation
  of its training data; `f` must be finite and monotone there (use `asinh`, not
  `log`, for data with zeros). [`Propagator`](@ref)`(emb, y)`, [`Decoder`](@ref)`(emb, y)`
  and every `DelayMap` inherit it (`emb.encoder.transform`) and return raw units. The
  inverse comes from `InverseFunctions.inverse` (or `setinverse(f, finv)`), else it is
  numerical (see the warning below). `rows => Seasonal(...)` ([`Seasonal`](@ref)) marks a
  clock row instead: it becomes cos/sin covariates, takes no delay and no `bound`, and is
  never forecast. A `reduce_phase` reducer for every row leaves clock rows out; a group
  that names one throws. A fitted `emb.encoder.transform` passed back here carries no
  Seasonal rows.
- `bound=nothing`: per-variable bounds on the data, with the grammar of `transform`: a
  number is a lower bound, `(lo, hi)` both, e.g. `bound = [1:3 => 0, 4 => (0, 1)]`. Every
  forecast sample is clamped to them inside the rollout (censoring: a point mass at the
  bound, not truncation), and training data, `y0` and `yt` outside them throw. Works with
  or without `transform`. A `transform` also clamps at the edge of its own monotone domain
  (e.g. `sqrt` at 0), so a forecast never leaves the range where it can be inverted.
- `reduce_delay=PCAReducer()`: per-variable reduction of each delay block.
- `reduce_phase=nothing`: pooled reduction into phase space.

!!! warning
    A forecast value outside the image of a `transform` function where that image has no
    finite edge (for example a negative `u` for `x -> exp(x)`) cannot be mapped back to raw
    units. It becomes `NaN`, with a `@warn` naming the count.
"""
function _fit_embedding(
        Y::AbstractMatrix{T},
        d::_Delay,
        τ::_Delay = 1;
        transform = nothing,
        bound = nothing,
        reduce_delay = PCAReducer(),
        reduce_phase = nothing
) where {T <: AbstractFloat}
    dim_data = size(Y, 1)
    N = size(Y, 2)
    specs_phase, idxs_reduced_phase = _parse_reduce_phase(reduce_phase, dim_data)

    transform, seasonal = _split_seasonal(transform, dim_data)
    idxs_seasonal = sort!(collect(keys(seasonal)))
    bound = _bound_without(bound, idxs_seasonal, dim_data)
    if !isempty(idxs_seasonal) && !isnothing(specs_phase)
        if _split_reduce_phase(reduce_phase)[2] === nothing   # one reducer for every row
            idxs_reduced_phase = [setdiff(g, idxs_seasonal) for g in idxs_reduced_phase]
        else
            pooled = intersect(reduce(vcat, idxs_reduced_phase), idxs_seasonal)
            isempty(pooled) || throw(ArgumentError(
                "reduce_phase: Seasonal clock row(s) $pooled cannot be pooled; their phase " *
                "coordinates must stay known"))
        end
    end

    d_vec = _parse_delay(d, dim_data, "d")
    τ_vec = _parse_delay(τ, dim_data, "τ")
    if d isa Integer
        d_vec[idxs_seasonal] .= 1
    elseif any(>(1), d_vec[idxs_seasonal])
        throw(ArgumentError("d: Seasonal clock row(s) $idxs_seasonal take no delay: the " *
                            "delayed cos/sin pair is a rotation of the current one"))
    end
    τ_vec[d_vec .== 1] .= 1

    n = N - (delay_window(d_vec, τ_vec) - 1)
    n > 0 || throw(ArgumentError("Y must have more than delay_window(d,τ)-1 = " *
                        "$(delay_window(d_vec, τ_vec) - 1) columns"))

    _, rows_delay = _split_reduce_delay(reduce_delay)
    rows_delay === nothing || isdisjoint(rows_delay, idxs_seasonal) ||
        throw(ArgumentError("reduce_delay: Seasonal clock row(s) " *
                            "$(intersect(rows_delay, idxs_seasonal)) take no delay reducer"))
    specs_delay, idxs_reduced_delay = _parse_reduce_delay(reduce_delay, d_vec)
    isnothing(specs_delay) && (specs_delay = AbstractReducer[])

    a0 = _fit_transf(Y, transform; bound)
    s0, Y_std = _fit_std(_forward(a0, Y))
    s0.mean[idxs_seasonal] .= 0    # the features read the raw clock
    s0.scale[idxs_seasonal] .= 1
    Y_std[idxs_seasonal, :] .= view(Y, idxs_seasonal, :)
    features = Dict(r => _fit_seasonal(T, seasonal[r], view(Y, r, :), r)
    for r in idxs_seasonal)

    X = Matrix{T}(undef, delay_rows(d_vec), n)
    delay_embed!(X, Y_std, d_vec, τ_vec)

    r0, Z_delay = _fit_delay_reducer(X, idxs_reduced_delay, d_vec, specs_delay, features)

    r1, Z_phase = if isnothing(specs_phase)
        (_NO, copy(Z_delay))
    else
        spans = _var_row_spans(
            _idxs_reduced_delay(r0), _outdims_reduced_delay(r0), d_vec)
        _fit_phase_reducer(Z_delay, specs_phase, idxs_reduced_phase, spans, dim_data)
    end

    s1, Z_final = _fit_std(Z_phase)

    dim_phase = size(Z_final, 1)
    enc = Encoder{T}(d_vec, τ_vec, dim_data, dim_phase, a0, s0, r0, r1, s1)

    return enc, StateSpaceSet(Matrix{T}(transpose(Z_final)))
end

predict(emb::Embedding, y::_Input) = predict(_check_trained(emb, "predict").encoder, y)
function predict(emb::Embedding, y::AbstractVector{<:Union{Missing, Real}})
    predict(_check_trained(emb, "predict").encoder, y)
end
