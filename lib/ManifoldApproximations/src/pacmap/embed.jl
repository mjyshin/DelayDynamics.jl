## Embedding initialization ##

"""
    _init_embedding(init, Xp, basis, n_components, rng) -> Matrix{T}

Build the initial `n_components × n` embedding per `init` (see [`AbstractInit`](@ref)). Only
[`RandomInit`](@ref) reads `rng`.
"""
function _init_embedding(
        ::PCAInit, Xp::Matrix{T}, basis::Union{Nothing, Matrix{T}},
        n_components::Int, ::AbstractRNG
) where {T <: AbstractFloat}
    # D>100 branch: Xp is already the SVD scores.
    scores = isnothing(basis) ? Xp[1:n_components, :] : basis * Xp
    return T(0.01) .* scores
end

function _init_embedding(
        ::RandomInit, Xp::Matrix{T}, ::Union{Nothing, Matrix{T}},
        n_components::Int, rng::AbstractRNG
) where {T <: AbstractFloat}
    n = size(Xp, 2)
    return T(1e-4) .* randn(rng, T, n_components, n)
end

function _init_embedding(
        init::GivenInit{T}, ::Matrix{T}, ::Union{Nothing, Matrix{T}},
        n_components::Int, ::AbstractRNG
) where {T <: AbstractFloat}
    size(init.Y0, 1) == n_components ||
        throw(DimensionMismatch("GivenInit's Y0 has $(size(init.Y0, 1)) rows, expected $n_components"))
    return copy(init.Y0)
end

function _init_embedding(
        init::ReferenceInit{T}, ::Matrix{T}, ::Union{Nothing, Matrix{T}},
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
    _pacmap_run!(Y, pairs, n_components, n, lr, n_iters_t, backend, snapshots;
                 threshold=nothing, rng=nothing) -> (loss_history, snap_iters, snaps)

Run the three-phase Adam loop in place on `Y` for `sum(n_iters_t)` iterations. Return the
`3 × iters` loss history and the requested snapshots.

With a LocalMAP `threshold`, each iteration after `n_iters_t[1] + n_iters_t[2]` uses the
scaled neighbor gradient, and every 10th one then samples the further pairs again from `rng`,
in place on `pairs.fp`, as the reference's `localmap`.
"""
function _pacmap_run!(
        Y::Matrix{T}, pairs::PaCMAPPairs, n_components::Int, n::Int, lr::Real,
        n_iters_t::NTuple{3, Int}, backend::AbstractGradientBackend,
        snapshots::Union{Nothing, AbstractVector{Int}};
        threshold::Union{Nothing, Real} = nothing, rng = nothing
) where {T <: AbstractFloat}
    total_iters = sum(n_iters_t)
    state = _adam_state(Y, T(lr))
    grad = zeros(T, n_components, n)
    loss_step = zeros(Float64, 3)
    loss_history = zeros(Float64, 3, total_iters)

    snap_iters_r = isnothing(snapshots) ? Int[] : sort(collect(snapshots))
    snaps = Vector{Matrix{T}}()
    snap_pos = 1
    if snap_pos ≤ length(snap_iters_r) && snap_iters_r[snap_pos] == 0
        push!(snaps, copy(Y))
        snap_pos += 1
    end

    # LocalMAP: the reference passes `low_dist_thres` and `low_dist_thres / 2` as Float32;
    # widened for T = Float64, as the phase weights.
    adjust_from = n_iters_t[1] + n_iters_t[2]
    thres = isnothing(threshold) ? nothing : T(Float32(threshold))
    nn_coef = isnothing(threshold) ? nothing : T(Float32(threshold / 2))

    for itr in 0:(total_iters - 1)
        # Float32 weights, as the reference; widened for T = Float64.
        w_NB, w_MN, w_FP = T.(_phase_weights(itr, n_iters_t))
        adjust = !isnothing(thres) && itr > adjust_from
        _pacmap_grad!(grad, loss_step, Y, pairs, w_NB, w_MN, w_FP, backend;
            nn_coef = adjust ? nn_coef : nothing)
        loss_history[:, itr + 1] .= loss_step
        state = _adam_step!(Y, grad, state, itr + 1)
        if adjust && itr % 10 == 0
            _resample_fp_nearby!(pairs.fp, pairs.neighbors, Y, thres, rng)
        end
        if snap_pos ≤ length(snap_iters_r) && snap_iters_r[snap_pos] == itr + 1
            push!(snaps, copy(Y))
            snap_pos += 1
        end
    end

    return loss_history, (snap_pos > 1 ? snap_iters_r[1:(snap_pos - 1)] : Int[]), snaps
end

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
    threshold = _local_threshold(m)
    if !isnothing(threshold) && pairs === g.pairs
        pairs = PaCMAPPairs(pairs.neighbors, pairs.mn, copy(pairs.fp), pairs.n)
    end
    Y = _init_embedding(m.init, g.Xp, g.basis, m.n_components, rng)
    loss, snapshot_iters, snaps = _pacmap_run!(
        Y, pairs, m.n_components, g.n, m.lr, m.num_iters, m.backend, snapshots;
        threshold, rng
    )
    return Y, (; pairs, loss, snapshot_iters, snapshots = snaps)
end
