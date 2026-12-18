## Embedding initialization ##

"""
    _init_embedding(init, Xp, preprocess, n_components, rng) -> Matrix{T}

Build the initial `n_components × n` embedding per `init` (see [`AbstractInit`](@ref)). Only
[`RandomInit`](@ref) reads `rng`.
"""
function _init_embedding(
        ::PCAInit, Xp::Matrix{T}, preprocess, n_components::Int,
        ::AbstractRNG
) where {T <: AbstractFloat}
    return T(0.01) .* _pca_scores(preprocess, Xp, n_components)
end

function _init_embedding(
        ::RandomInit, Xp::Matrix{T}, _,
        n_components::Int, rng::AbstractRNG
) where {T <: AbstractFloat}
    n = size(Xp, 2)
    return T(1e-4) .* randn(rng, T, n_components, n)
end

function _init_embedding(
        init::GivenInit{T}, ::Matrix{T}, _,
        n_components::Int, ::AbstractRNG
) where {T <: AbstractFloat}
    size(init.Y0, 1) == n_components ||
        throw(DimensionMismatch("GivenInit's Y0 has $(size(init.Y0, 1)) rows, expected $n_components"))
    return copy(init.Y0)
end

function _init_embedding(
        init::ReferenceInit{T}, ::Matrix{T}, _,
        n_components::Int, ::AbstractRNG
) where {T <: AbstractFloat}
    size(init.Y0, 1) == n_components ||
        throw(DimensionMismatch("ReferenceInit's Y0 has $(size(init.Y0, 1)) rows, expected $n_components"))
    Y = copy(init.Y0)
    for d in axes(Y, 1)
        row = view(Y, d, :)
        μ = mean(row)
        σ = std(row; corrected = false)    # population std (ddof=0), NOT Julia's default
        σ = iszero(σ) ? one(σ) : σ         # sklearn `_handle_zeros_in_scale`
        row .= (row .- μ) ./ σ
    end
    return T(1e-4) .* Y
end

## The Adam loop ##

"""
    _pacmap_run!(m, Y, pairs, snapshots, rng) -> (loss_history, snap_iters, snaps)

Run the three-phase Adam loop of `m` in place on `Y` for `sum(m.num_iters)` iterations.
Return the `3 × iters` loss history and the requested snapshots. A [`LocalMAP`](@ref) differs
in its last phase only, through `_nn_coef` and `_resample!`.
"""
function _pacmap_run!(m::AbstractPaCMAP, Y::Matrix{T}, pairs::PaCMAPPairs,
        snapshots::Union{Nothing, AbstractVector{Int}}, rng) where {T <: AbstractFloat}
    total_iters = sum(m.num_iters)
    state = _adam_state(Y, T(m.lr))
    grad = zeros(T, size(Y))
    loss_step = zeros(Float64, 3)
    loss_history = zeros(Float64, 3, total_iters)

    snap_iters_r = isnothing(snapshots) ? Int[] : sort(collect(snapshots))
    snaps = Vector{Matrix{T}}()
    snap_pos = 1
    if snap_pos ≤ length(snap_iters_r) && snap_iters_r[snap_pos] == 0
        push!(snaps, copy(Y))
        snap_pos += 1
    end

    for itr in 0:(total_iters - 1)
        # Float32 weights, as the reference; widened for T = Float64.
        w_NB, w_MN, w_FP = T.(_phase_weights(itr, m.num_iters))
        _pacmap_grad!(grad, loss_step, Y, pairs, w_NB, w_MN, w_FP;
            nn_coef = _nn_coef(m, T, itr))
        loss_history[:, itr + 1] .= loss_step
        state = _adam_step!(Y, grad, state, itr + 1)
        _resample!(m, pairs, Y, itr, rng)
        if snap_pos ≤ length(snap_iters_r) && snap_iters_r[snap_pos] == itr + 1
            push!(snaps, copy(Y))
            snap_pos += 1
        end
    end

    return loss_history, (snap_pos > 1 ? snap_iters_r[1:(snap_pos - 1)] : Int[]), snaps
end

# LocalMAP's last phase starts after the first two phases. The reference passes
# `low_dist_thres` and `low_dist_thres / 2` as Float32; they are widened for T = Float64, as
# the phase weights.
_in_last_phase(m::LocalMAP, itr) = itr > m.num_iters[1] + m.num_iters[2]

# The neighbor-gradient scale of `_pacmap_grad!`
_nn_coef(::PaCMAP, ::Type, itr) = nothing
function _nn_coef(m::LocalMAP, ::Type{T}, itr) where {T}
    _in_last_phase(m, itr) ? T(Float32(m.low_dist_thres / 2)) : nothing
end

# LocalMAP samples the further pairs again near each point every 10th iteration, in place
_resample!(::PaCMAP, pairs, Y, itr, rng) = nothing
function _resample!(m::LocalMAP, pairs, Y::Matrix{T}, itr, rng) where {T}
    (_in_last_phase(m, itr) && itr % 10 == 0) || return nothing
    _resample_fp_nearby!(pairs.fp, pairs.neighbors, Y, T(Float32(m.low_dist_thres)), rng)
    return nothing
end

# LocalMAP changes `pairs.fp`, so it works on a copy of a fixed graph's further pairs
_own_pairs(::PaCMAP, pairs) = pairs
_own_pairs(::LocalMAP, p) = PaCMAPPairs(p.neighbors, p.mn, copy(p.fp), p.n)

## embed: the random stages ##

"""
    embed(m::AbstractPaCMAP, g::PaCMAPGraph, rng; snapshots=nothing) -> (Y, diagnostics)

Sample the mid-near and further pairs from `rng` (unless `g` holds fixed pairs), initialize
`Y` and run the three-phase Adam loop (with [`LocalMAP`](@ref)'s adjustment for a
`LocalMAP`). The diagnostics are `pairs` (the [`PaCMAPPairs`](@ref) that were optimized),
`loss` (`3 × sum(num_iters)`, NB/MN/FP per iteration, `Float64`), `snapshot_iters` and
`snapshots`.

For a `LocalMAP`, `pairs` are those of the last iteration, so passing them back as `pairs`
does not reproduce the fit; `g.pairs` is not changed.
"""
function embed(m::AbstractPaCMAP, g::PaCMAPGraph, rng::AbstractRNG;
        snapshots::Union{Nothing, AbstractVector{Int}} = nothing)
    pairs = if isnothing(g.pairs)
        mn = _sample_mn_pairs(g.Xp, g.n_MN, rng)
        fp = _sample_fp_pairs(g.neighbors, g.n_FP, rng)
        PaCMAPPairs(g.neighbors, mn, fp, g.n)
    else
        g.pairs
    end
    pairs === g.pairs && (pairs = _own_pairs(m, pairs))
    Y = _init_embedding(m.init, g.Xp, g.preprocess, m.n_components, rng)
    loss, snapshot_iters, snaps = _pacmap_run!(m, Y, pairs, snapshots, rng)
    return Y, (; pairs, loss, snapshot_iters, snapshots = snaps)
end
