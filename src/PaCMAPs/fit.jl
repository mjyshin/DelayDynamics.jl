## Embedding initialization ##

"""
    _init_embedding(init, Xp, basis, n_components) -> Matrix{T}

Build the initial `n_components × n` embedding per `init` — see [`PaCMAPInit`](@ref)'s
concrete subtypes for what each one does.
"""
function _init_embedding(
        ::PCAInit, Xp::Matrix{T}, basis::Union{Nothing, Matrix{T}},
        n_components::Int
) where {T <: AbstractFloat}
    # Branch A already reduced Xp to (≤100) dims via SVD — its leading rows serve as the
    # PCA-init directly. Branch B keeps Xp at full ambient dimensionality, so `basis`
    # (computed separately by `_preprocess`) projects it down.
    scores = isnothing(basis) ? Xp[1:n_components, :] : basis * Xp
    return T(0.01) .* scores
end

function _init_embedding(
        ::RandomInit, Xp::Matrix{T}, ::Union{Nothing, Matrix{T}},
        n_components::Int
) where {T <: AbstractFloat}
    n = size(Xp, 2)
    return T(1e-4) .* randn(T, n_components, n)
end

function _init_embedding(
        init::GivenInit{T}, ::Matrix{T}, ::Union{Nothing, Matrix{T}},
        n_components::Int
) where {T <: AbstractFloat}
    size(init.Y0, 1) == n_components ||
        throw(DimensionMismatch("GivenInit's Y0 has $(size(init.Y0, 1)) rows, expected $n_components"))
    return copy(init.Y0)
end

function _init_embedding(
        init::ReferenceInit{T}, ::Matrix{T}, ::Union{Nothing, Matrix{T}},
        n_components::Int
) where {T <: AbstractFloat}
    size(init.Y0, 1) == n_components ||
        throw(DimensionMismatch("ReferenceInit's Y0 has $(size(init.Y0, 1)) rows, expected $n_components"))
    Y = copy(init.Y0)
    for d in axes(Y, 1)
        row = view(Y, d, :)
        μ = mean(row)
        σ = std(row; corrected = false)    # population std (ddof=0), NOT Julia's default
        row .= (row .- μ) ./ σ
    end
    return T(1e-4) .* Y
end

## fit ##

"""
    fit(::Type{PaCMAP}, X, n_components=2; kwargs...) -> PaCMAP{T}

Fit a PaCMAP embedding to `X` (`D × n`). MultivariateStats-style entry point.

# Keyword arguments
- `n_neighbors::Union{Nothing,Int}=10`: number of neighbor pairs per point. `nothing` opts
  into the reference's `n>10000` adaptive rule (`10 + 15·(log10(n)-4)`) — this rule is **not**
  the default, matching the reference package's own default (`n_neighbors=10` unconditionally
  unless the caller explicitly asks for `nothing`).
- `MN_ratio::Real=0.5`, `FP_ratio::Real=2.0`: mid-near/further pair counts, as a ratio of
  `n_neighbors` (`round(Int, n_neighbors*ratio)`).
- `lr::Real=1.0`: Adam learning rate.
- `num_iters::Union{Int,NTuple{3,Int}}=(100,100,250)`: iterations per phase. An `Int k` gives
  `(100, 100, k)` (total `200+k`), matching the reference's own int-to-tuple rule exactly —
  **not** `(100, 100, k-200)`.
- `apply_pca::Bool=true`: whether the `D>100` preprocessing branch may fire.
- `init::PaCMAPInit=PCAInit()`: see [`PaCMAPInit`](@ref).
- `pairs::Union{Nothing,PaCMAPPairs}=nothing`: bypass graph construction with a precomputed
  (or reference-dumped) graph. The k-NN tree/`σ` are still computed regardless (needed for
  `predict`), only pair *selection* is skipped.
- `random_state::Union{Nothing,Integer}=nothing`: reproduce the reference package's own
  deterministic (NumPy-legacy-RNG) sampling path. **Not** the recommended path for ordinary
  use — see `rng`.
- `rng::Union{Nothing,AbstractRNG}=nothing`: the recommended source of randomness for pair
  sampling; `nothing` uses `Random.default_rng()`. Mutually exclusive with `random_state`
  (passing both throws `ArgumentError`).
- `distance::Symbol=:euclidean`: only `:euclidean` is implemented; anything else throws.
- `backend::GradientBackend=SerialBackend()`: see [`GradientBackend`](@ref).
- `snapshots::Union{Nothing,AbstractVector{Int}}=nothing`: 0-based iteration numbers at which
  to checkpoint the embedding (stored in the returned model's `snapshot_iters`/`snapshots`).
"""
function fit(
        ::Type{PaCMAP},
        X::AbstractMatrix{<:AbstractFloat},
        n_components::Int = 2;
        n_neighbors::Union{Nothing, Int} = 10,
        MN_ratio::Real = 0.5,
        FP_ratio::Real = 2.0,
        lr::Real = 1.0,
        num_iters::Union{Int, NTuple{3, Int}} = (100, 100, 250),
        apply_pca::Bool = true,
        init::PaCMAPInit = PCAInit(),
        pairs::Union{Nothing, PaCMAPPairs} = nothing,
        random_state::Union{Nothing, Integer} = nothing,
        rng::Union{Nothing, AbstractRNG} = nothing,
        distance::Symbol = :euclidean,
        backend::GradientBackend = SerialBackend(),
        snapshots::Union{Nothing, AbstractVector{Int}} = nothing
)
    distance === :euclidean ||
        throw(ArgumentError("only distance=:euclidean is implemented, got :$distance"))
    isnothing(random_state) || isnothing(rng) ||
        throw(ArgumentError(
            "random_state and rng are mutually exclusive — random_state selects the " *
            "NumPy-legacy reproduce-Python path, rng selects an ordinary AbstractRNG; " *
            "passing both leaves it ambiguous which one should win."
        ))

    T = eltype(X)
    Xm = X isa Matrix{T} ? X : Matrix{T}(X)
    D, n = size(Xm)

    n_components ≥ 1 || throw(ArgumentError("n_components must be ≥ 1, got $n_components"))
    # min(100,D): gotcha #15 (Branch A's Y=0.01*X[:,1:n_dims] silently truncates past 100 in
    # the reference). min(...,n): a well-defined SVD/PCA reduction needs at least n_components
    # points to begin with, regardless of ambient dimension.
    n_components ≤ min(100, D, n) || throw(ArgumentError(
        "n_components ($n_components) must be ≤ min(100, D, n) = $(min(100, D, n))"
    ))

    n_iters_t = num_iters isa NTuple{3, Int} ? num_iters : (100, 100, num_iters)
    all(≥(0), n_iters_t) || throw(ArgumentError("num_iters entries must be ≥ 0"))

    n_neighbors_r = if isnothing(n_neighbors)
        n ≤ 10_000 ? 10 : round(Int, 10 + 15 * (log10(n) - 4))
    else
        n_neighbors ≥ 1 || throw(ArgumentError("n_neighbors must be ≥ 1, got $n_neighbors"))
        n_neighbors
    end
    n_neighbors_r < n ||
        throw(ArgumentError("n_neighbors ($n_neighbors_r) must be < n = $n"))
    n_MN = round(Int, n_neighbors_r * MN_ratio)
    n_FP = round(Int, n_neighbors_r * FP_ratio)
    # The stronger of the reference's two n_FP clamps (decide_num_pairs's, not
    # generate_pair's weaker one) — this is what guarantees the FP rejection sampler
    # terminates.
    n_FP = min(n_FP, n - 1 - n_neighbors_r)
    n ≥ n_MN + 6 || throw(ArgumentError(
        "n=$n is too small for n_MN=$n_MN (need n ≥ n_MN + 6 for the mid-near sampler)"
    ))

    Xp, center, xmin, xmax, basis = _preprocess(Xm, apply_pca, n_components)

    idx, dist, tree = _knn_extra(Xp, n_neighbors_r)
    σ = _sigma(dist)

    pairs_ = if !isnothing(pairs)
        pairs
    else
        neighbors = _sample_neighbor_pairs(idx, dist, σ, n_neighbors_r)
        effective_rng = something(rng, Random.default_rng())
        mn = isnothing(random_state) ? _sample_mn_pairs(Xp, n_MN, effective_rng) :
             _sample_mn_pairs_deterministic(Xp, n_MN, Int(random_state))
        fp = isnothing(random_state) ? _sample_fp_pairs(neighbors, n_FP, effective_rng) :
             _sample_fp_pairs_deterministic(neighbors, n_FP, Int(random_state))
        PaCMAPPairs(neighbors, mn, fp, n)
    end

    Y = _init_embedding(init, Xp, basis, n_components)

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

    for itr in 0:(total_iters - 1)
        # `_phase_weights` always returns Float32 (matching the reference's own Float32
        # weights, load-bearing for T=Float32 parity — see its docstring); widen to T here
        # for a T=Float64 fit, which has no parity claim to preserve.
        w_NB, w_MN, w_FP = T.(_phase_weights(itr, n_iters_t))
        _pacmap_grad!(grad, loss_step, Y, pairs_, w_NB, w_MN, w_FP, backend)
        loss_history[:, itr + 1] .= loss_step
        state = _adam_step!(Y, grad, state)
        if snap_pos ≤ length(snap_iters_r) && snap_iters_r[snap_pos] == itr + 1
            push!(snaps, copy(Y))
            snap_pos += 1
        end
    end

    return PaCMAP(
        Y, Xp, center, T(xmin), T(xmax), basis, tree, σ, pairs_,
        D, n_neighbors_r, n_MN, n_FP, T(MN_ratio), T(FP_ratio), T(lr), n_iters_t,
        apply_pca, isnothing(random_state) ? nothing : UInt32(random_state),
        loss_history, snap_pos > 1 ? snap_iters_r[1:(snap_pos - 1)] : Int[], snaps
    )
end
