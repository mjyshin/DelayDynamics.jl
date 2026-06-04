#=============#
#= Embedding =#
#=============#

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
struct Embedding{T<:AbstractFloat, Di, P}
    encoder::Encoder{T}
    z::StateSpaceSet{P, T}

    function Embedding(
        encoder::Encoder{T},
        z::StateSpaceSet{P, T},
    ) where {T<:AbstractFloat, P}
        Di = indim(encoder)
        outdim(encoder) == P || throw(DimensionMismatch(
            "z has dim $P but outdim(encoder) = $(outdim(encoder))"
        ))
        return new{T, Di, P}(encoder, z)
    end
end

Base.eltype(::Embedding{T}) where {T} = T
Base.size(emb::Embedding) = size(emb.encoder)
Base.size(emb::Embedding, i::Int) = size(emb)[i]
Base.length(emb::Embedding) = length(emb.z)


#==========================#
#= Embedding constructor  =#
#==========================#

"""
    Embedding(Y, d, τ=1; delay=1:ndims, …) -> Embedding

Fit the encoding pipeline on training data `Y` and return an [`Embedding`](@ref).

Preferred inputs: `StateSpaceSet`, `ColVecs`, `RowVecs`, or
`AbstractVector{<:AbstractVector}` (each element is one sample). A plain
`AbstractMatrix` is also accepted but interpreted as `(dims × samples)` and
triggers a warning.
"""
Embedding(Y::_Input, d::Int, τ::Int = 1; kwargs...) =
    _fit_embedding(_to_colmajor(Y), d, τ; kwargs...)

Embedding(y::AbstractVector{<:Real}, d::Int, τ::Int = 1; kwargs...) =
    _fit_embedding(reshape(y, 1, :), d, τ; kwargs...)


#====================#
#= Fitting helpers  =#
#====================#
#
# Each helper takes the data to fit on plus user options and returns a tuple
# `(stage, out)`: `stage` is either a concrete fitted stage or `NoStage()`,
# `out` is the data after applying that stage. This keeps fit and apply in sync.

function _fit_std(Y::AbstractMatrix{T}, enable::Bool) where {T<:AbstractFloat}
    enable || return _NO, copy(Y)
    std = StatsBase.fit(ZScoreTransform, Y; dims = 2)
    Yout = StatsBase.transform(std, copy(Y))
    return std, Yout
end

function _fit_reduce_delay(
    X::AbstractMatrix{T},
    delay::Vector{Int},
    dim_data::Int,
    d::Int,
    method::Symbol,
    kwargs_pca::NamedTuple,
    kwargs_umap::NamedTuple,
    kwargs_dmap::NamedTuple,
) where {T<:AbstractFloat}
    (isempty(delay) || method === :none) && return _NO, copy(X)

    blocks = _extract_delay_blocks(X, delay, dim_data, d)

    reducers = if method === :pca
        [MultivariateStats.fit(PCA, B; kwargs_pca...) for B ∈ blocks]
    else
        nc = haskey(kwargs_pca, :maxoutdim) ? fill(kwargs_pca.maxoutdim, length(blocks)) :
             [size(MultivariateStats.fit(PCA, B; kwargs_pca...), 2) for B ∈ blocks]
        if method === :umap
            [MultivariateStats.fit(ConsensusUMAP, B, nc[k]; kwargs_umap...) for (k, B) ∈ enumerate(blocks)]
        elseif method === :dmap
            [MultivariateStats.fit(DiffusionMap, B, nc[k]; kwargs_dmap...) for (k, B) ∈ enumerate(blocks)]
        else
            throw(ArgumentError("reducer_delay must be one of :none, :pca, :umap, :dmap; got $method"))
        end
    end

    dr   = DelayReducer(T, delay, reducers)
    Zout = _apply_delay_reduce_alloc(dr, X, d, dim_data)
    return dr, Zout
end

function _fit_reduce_phase(
    Z_in::AbstractMatrix{T},
    method::Symbol,
    kwargs_pca::NamedTuple,
    kwargs_umap::NamedTuple,
    kwargs_dmap::NamedTuple,
) where {T<:AbstractFloat}
    method === :none && return _NO, copy(Z_in)

    reducer = if method === :pca
        MultivariateStats.fit(PCA, Z_in; kwargs_pca...)
    else
        nc = haskey(kwargs_pca, :maxoutdim) ? kwargs_pca.maxoutdim :
             size(MultivariateStats.fit(PCA, Z_in; kwargs_pca...), 2)
        if method === :umap
            MultivariateStats.fit(ConsensusUMAP, Z_in, nc; kwargs_umap...)
        elseif method === :dmap
            MultivariateStats.fit(DiffusionMap, Z_in, nc; kwargs_dmap...)
        else
            throw(ArgumentError("reducer_phase must be one of :none, :pca, :umap, :dmap; got $method"))
        end
    end

    pr = PhaseReducer(T, reducer)
    Z  = Matrix{T}(MultivariateStats.predict(reducer, Z_in))
    return pr, Z
end

function _extract_delay_blocks(
    X::AbstractMatrix{T}, delay::Vector{Int}, dim_data::Int, d::Int,
) where {T}
    blocks = Vector{Matrix{T}}(undef, length(delay))
    row = 1
    vi  = 1
    for i in 1:dim_data
        if vi ≤ length(delay) && delay[vi] == i
            blocks[vi] = Matrix{T}(view(X, row:row + d - 1, :))
            row += d
            vi  += 1
        else
            row += 1
        end
    end
    return blocks
end

function _apply_delay_reduce_alloc(
    dr::DelayReducer{T, R}, Z_in::AbstractMatrix{T}, d::Int, dim_data::Int,
) where {T, R}
    rrows = _after_reduce_rows(dr, dim_data, dr.delay, d)
    Z_out = Matrix{T}(undef, rrows, size(Z_in, 2))
    apply_delay_reduce!(Z_out, dr, Z_in, d, dim_data)
    return Z_out
end

function _normalise_delay(delay, dim_data::Int)
    isnothing(delay) && return Int[]
    delay isa Int    && return [delay]
    out = sort(unique(Int.(delay)))
    all(1 .≤ out .≤ dim_data) ||
        throw(ArgumentError("each delay index must satisfy 1 ≤ v ≤ $dim_data, got $out"))
    return out
end


#=========================#
#= Core fit entry point  =#
#=========================#

"""
    fit(Embedding, Y, d, τ=1; kwargs...) -> Embedding{T}

Fit the encoding pipeline on training data `Y` (`dim_data × n`, element type `T`) and
return an [`Embedding`](@ref) containing the fitted [`Encoder`](@ref) and its
phase-space representation.

# Stage configuration
- `delay`: indices of input rows to delay-embed (default: all rows).
- `std_data::Bool=true`: z-score the raw input rows.
- `reducer_delay::Symbol=:none`: per-variable reduction — `:none`, `:pca`, `:umap`, `:dmap`.
- `std_delay::Bool=true`: z-score after concatenating the reduced delay blocks.
- `reducer_phase::Symbol=:dmap`: global reduction across the concatenated representation.
- `std_phase::Bool=true`: z-score the final phase coordinates.

# Per-reducer options
- `kwargs_pca`, `kwargs_umap`, `kwargs_dmap`: `NamedTuple`s forwarded to the respective fit.
- `n_components::Union{Nothing,Int}=nothing`: number of output components. Sets `maxoutdim` in `kwargs_pca`; skips the preliminary PCA when using `:umap` or `:dmap`.
- `pratio::Real=0.9`: explained-variance ratio for PCA; merged into `kwargs_pca` (ignored if `n_components` is set).
- `n_neighbors::Int=32`: nearest-neighbor count for UMAP / diffusion maps.
"""
function _fit_embedding(
    Y::AbstractMatrix{T},
    d::Int,
    τ::Int = 1;
    delay::Union{Nothing, Int, AbstractVector{Int}} = 1:size(Y, 1),
    std_data::Bool = true,
    reducer_delay::Symbol = :none,
    std_delay::Bool = true,
    reducer_phase::Symbol = :dmap,
    std_phase::Bool = true,
    n_components::Union{Nothing, Int} = nothing,
    pratio::Real = 0.9,
    n_neighbors::Int = 32,
    kwargs_pca::NamedTuple  = NamedTuple(),
    kwargs_umap::NamedTuple = NamedTuple(),
    kwargs_dmap::NamedTuple = NamedTuple(),
) where {T<:AbstractFloat}
    dim_data = size(Y, 1)
    n        = size(Y, 2)
    n′       = n - (d - 1) * τ
    n′ > 0 || throw(ArgumentError("Y must have more than (d-1)τ = $((d-1)*τ) columns"))

    delay_vec = _normalise_delay(delay, dim_data)

    kwargs_pca  = haskey(kwargs_pca,  :pratio)      ? kwargs_pca  : (kwargs_pca...,  pratio = pratio)
    kwargs_umap = haskey(kwargs_umap, :n_neighbors) ? kwargs_umap : (kwargs_umap..., n_neighbors = n_neighbors)
    kwargs_dmap = haskey(kwargs_dmap, :n_neighbors) ? kwargs_dmap : (kwargs_dmap..., n_neighbors = n_neighbors)
    isnothing(n_components) || (kwargs_pca = merge(kwargs_pca, (maxoutdim = n_components,)))

    s0, Y_std = _fit_std(Y, std_data)

    drows = delay_rows(dim_data, delay_vec, d)
    X     = Matrix{T}(undef, drows, n′)
    delay_embed!(X, Y_std, d, τ, delay_vec)

    r0, Z_delay = _fit_reduce_delay(
        X, delay_vec, dim_data, d, reducer_delay,
        kwargs_pca, kwargs_umap, kwargs_dmap,
    )

    s1, Z_stddelay = _fit_std(Z_delay, std_delay)

    r1, Z_phase = _fit_reduce_phase(
        Z_stddelay, reducer_phase,
        kwargs_pca, kwargs_umap, kwargs_dmap,
    )

    s2, Z_final = _fit_std(Z_phase, std_phase)

    dim_phase = size(Z_final, 1)
    enc = Encoder{T}(d, τ, dim_data, delay_vec, dim_phase, s0, r0, s1, r1, s2)

    return Embedding(enc, StateSpaceSet(Matrix{T}(transpose(Z_final))))
end
