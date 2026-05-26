#====================#
#= Fitting helpers  =#
#====================#
#
# Each `fit_*` helper takes the data to fit on plus user options. It returns a tuple
# `(stage, out)` where `stage` is either a concrete fitted stage or `NoStage()`, and
# `out` is the data after applying that stage. This pattern keeps the fit and apply
# paths from drifting out of sync.


# Standardize (ZScoreTransform). `apply` standardizes per-row (dims=2).
function _fit_std(Y::AbstractMatrix{T}, enable::Bool) where {T<:AbstractFloat}
    enable || return _NO, copy(Y)
    std = StatsBase.fit(ZScoreTransform, Y; dims = 2)
    Yout = StatsBase.transform(std, copy(Y))
    return std, Yout
end


# Per-variable reducer. Operates on the delay-embedded matrix Z_delay
# (delay_rows × n′) and reduces each var's d-row block.
function _fit_reduce_vars(
    Z_delay::AbstractMatrix{T},
    vars::Vector{Int},
    n_vars::Int,
    d::Int,
    method::Symbol,
    kwargs_pca::NamedTuple,
    kwargs_umap::NamedTuple,
    kwargs_dmap::NamedTuple,
    n_consensus::Int,
    n_median::Int,
) where {T<:AbstractFloat}
    (isempty(vars) || method === :none) && return _NO, copy(Z_delay)

    # Extract each var's d-row block
    blocks = _extract_var_blocks(Z_delay, vars, n_vars, d)

    # Pick component count per block via PCA's pratio-driven choice
    n_components = [size(MultivariateStats.fit(PCA, B; kwargs_pca...), 2)
                    for B ∈ blocks]

    reducers = if method === :pca
        [MultivariateStats.fit(PCA, B; kwargs_pca...) for B ∈ blocks]
    elseif method === :umap
        [MultivariateStats.fit(ConsensusUMAP, B;
                               n_components = n_components[k],
                               n_consensus, n_median, kwargs_umap...)
         for (k, B) ∈ enumerate(blocks)]
    elseif method === :dmap
        [MultivariateStats.fit(DiffusionMap, B; n_components = n_components[k], kwargs_dmap...)
         for (k, B) ∈ enumerate(blocks)]
    else
        throw(ArgumentError("reduce_vars must be one of :none, :pca, :umap, :dmap; got $method"))
    end

    vr   = VarReducer(T, vars, reducers)
    Zout = _apply_var_reduce_alloc(vr, Z_delay, d, n_vars)
    return vr, Zout
end


# Global phase reducer. Operates on the full (post-std_vars) matrix.
function _fit_reduce_phase(
    Z_in::AbstractMatrix{T},
    method::Symbol,
    kwargs_pca::NamedTuple,
    kwargs_umap::NamedTuple,
    kwargs_dmap::NamedTuple,
    n_consensus::Int,
    n_median::Int,
) where {T<:AbstractFloat}
    method === :none && return _NO, copy(Z_in)

    n_components = size(MultivariateStats.fit(PCA, Z_in; kwargs_pca...), 2)

    reducer = if method === :pca
        MultivariateStats.fit(PCA, Z_in; kwargs_pca...)
    elseif method === :umap
        MultivariateStats.fit(ConsensusUMAP, Z_in;
                              n_components = n_components,
                              n_consensus, n_median, kwargs_umap...)
    elseif method === :dmap
        MultivariateStats.fit(DiffusionMap, Z_in; n_components = n_components, kwargs_dmap...)
    else
        throw(ArgumentError("reduce_phase must be one of :none, :pca, :umap, :dmap; got $method"))
    end

    pr = PhaseReducer(T, reducer)
    Z  = Matrix{T}(MultivariateStats.predict(reducer, Z_in))
    return pr, Z
end


#=========================#
#= Helper allocators     =#
#=========================#

# Pull out each var's d-row block from the delay-embedded matrix. Returns a Vector of
# Matrix{T} blocks of shape d × n′, in `vars` order.
function _extract_var_blocks(
    Z_delay::AbstractMatrix{T}, vars::Vector{Int}, n_vars::Int, d::Int,
) where {T}
    blocks = Vector{Matrix{T}}(undef, length(vars))
    row = 1
    vi = 1
    for i in 1:n_vars
        if vi ≤ length(vars) && vars[vi] == i
            blocks[vi] = Matrix{T}(view(Z_delay, row:row + d - 1, :))
            row += d
            vi += 1
        else
            row += 1
        end
    end
    return blocks
end

# Allocating wrapper around `apply_var_reduce!` for the fit path (where we don't have
# a cache yet).
function _apply_var_reduce_alloc(
    vr::VarReducer{T, R}, Z_in::AbstractMatrix{T}, d::Int, n_vars::Int,
) where {T, R}
    rrows = _after_reduce_rows(vr, n_vars, vr.vars, d)
    Z_out = Matrix{T}(undef, rrows, size(Z_in, 2))
    apply_var_reduce!(Z_out, vr, Z_in, d, n_vars)
    return Z_out
end


#=========================#
#= Public embed entry    =#
#=========================#

"""
    fit(Embedding, Y, d, τ=1; kwargs...) -> Embedding{T}
    embed(Y, d, τ=1; kwargs...)         -> Embedding{T}

Fit the encoding pipeline on training data `Y` (`n_vars × n`, element type `T`) and
return an [`Embedding`](@ref) containing the fitted [`Encoder`](@ref), the truncated
training data, and its phase-space representation.

The element type `T` of the returned `Embedding` matches `eltype(Y)` — pass a
`Float32` matrix to enable single-precision throughout the pipeline.

# Stage configuration
- `vars`: indices of input rows to delay-embed; non-listed rows pass through as a single
  row of their most recent `n′` values. Default: all rows.
- `std_data::Bool=true`: z-score the raw input rows.
- `reduce_vars::Symbol=:none`: per-variable reduction — `:none`, `:pca`, `:umap`, `:dmap`.
- `std_vars::Bool=true`: z-score after concatenating the reduced var blocks.
- `reduce_phase::Symbol=:none`: global reduction across the concatenated representation.
- `std_phase::Bool=true`: z-score the final phase coordinates.

# Per-reducer options
- `kwargs_pca`, `kwargs_umap`, `kwargs_dmap`: NamedTuples passed through to the
  respective fit calls.
- `pratio::Real=0.96`: default explained-variance ratio for PCA; merged into `kwargs_pca`.
- `n_neighbors::Int=64`: default nearest-neighbor count for UMAP / diffusion maps; merged
  into both `kwargs_umap` and `kwargs_dmap`.
- `n_consensus::Int=1`, `n_median::Int=1`: UMAP consensus controls (see
  [`fit_consensus_umap`](@ref)).
"""
function _fit_embedding(
    Y::AbstractMatrix{T},
    d::Int,
    τ::Int = 1;
    vars::Union{Nothing, Int, AbstractVector{Int}} = 1:size(Y, 1),
    std_data::Bool = true,
    reduce_vars::Symbol = :none,
    std_vars::Bool = true,
    reduce_phase::Symbol = :none,
    std_phase::Bool = true,
    pratio::Real = 0.96,
    n_neighbors::Int = 64,
    n_consensus::Int = 1,
    n_median::Int = 1,
    kwargs_pca::NamedTuple = NamedTuple(),
    kwargs_umap::NamedTuple = NamedTuple(),
    kwargs_dmap::NamedTuple = NamedTuple(),
) where {T<:AbstractFloat}
    n_vars = size(Y, 1)
    n      = size(Y, 2)
    n′     = n - (d - 1) * τ
    n′ > 0 || throw(ArgumentError("Y must have more than (d-1)τ = $((d-1)*τ) columns"))

    n_consensus > 0 || throw(ArgumentError("n_consensus must be positive"))
    n_median    > 0 || throw(ArgumentError("n_median must be positive"))

    # Normalise `vars` to a sorted Vector{Int}
    vars_vec = _normalise_vars(vars, n_vars)

    # Merge `pratio`/`n_neighbors` defaults into the per-reducer kwarg bags
    kwargs_pca  = haskey(kwargs_pca,  :pratio)      ? kwargs_pca  : (kwargs_pca...,  pratio = pratio)
    kwargs_umap = haskey(kwargs_umap, :n_neighbors) ? kwargs_umap : (kwargs_umap..., n_neighbors = n_neighbors)
    kwargs_dmap = haskey(kwargs_dmap, :n_neighbors) ? kwargs_dmap : (kwargs_dmap..., n_neighbors = n_neighbors)

    # (1) std_data
    s0, Y_std = _fit_std(Y, std_data)

    # (2) delay embed  (allocating fit-time wrapper around delay_embed!)
    drows   = delay_rows(n_vars, vars_vec, d)
    Z_delay = Matrix{T}(undef, drows, n′)
    delay_embed!(Z_delay, Y_std, d, τ, vars_vec)

    # (3) reduce vars
    r0, Z_reduced = _fit_reduce_vars(
        Z_delay, vars_vec, n_vars, d, reduce_vars,
        kwargs_pca, kwargs_umap, kwargs_dmap, n_consensus, n_median,
    )

    # (4) std_vars
    s1, Z_stdvars = _fit_std(Z_reduced, std_vars)

    # (5) reduce phase
    r1, Z_phase = _fit_reduce_phase(
        Z_stdvars, reduce_phase,
        kwargs_pca, kwargs_umap, kwargs_dmap, n_consensus, n_median,
    )

    # (6) std_phase
    s2, Z_final = _fit_std(Z_phase, std_phase)

    phase_dim = size(Z_final, 1)

    enc = Encoder{T}(
        d, τ, n_vars, vars_vec, phase_dim,
        s0, r0, s1, r1, s2,
    )

    # The Embedding holds the *truncated* Y (last n′ columns) aligned with Z
    Y_trunc = Matrix{T}(view(Y, :, n - n′ + 1:n))
    return Embedding(enc, Y_trunc, Z_final)
end

# `embed` sugar for the `Embedding(...)` constructor — the historical entry point.
embed(Y, d::Int, τ::Int = 1; kwargs...) = Embedding(Y, d, τ; kwargs...)


#=================#
#= Helpers       =#
#=================#

function _normalise_vars(vars, n_vars::Int)
    isnothing(vars)      && return Int[]
    vars isa Int         && return [vars]
    out = sort(unique(Int.(vars)))
    all(1 .≤ out .≤ n_vars) ||
        throw(ArgumentError("each var must satisfy 1 ≤ v ≤ $n_vars, got $out"))
    return out
end
