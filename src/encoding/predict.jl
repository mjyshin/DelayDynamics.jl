## EncoderCache ##

"""
    EncoderCache{T}

Pre-allocated scratch buffers for `predict!`/`predict_step!`. Allocate once
per `Encoder` and reuse across many calls to keep the hot path
allocation-free.

Buffers grow to the largest width seen so far; each call takes a view sized
to what it needs.
"""
mutable struct EncoderCache{T <: AbstractFloat}
    # Batch buffers (grow as needed)
    Y_std::Matrix{T}        # dim_data × n
    X::Matrix{T}            # delay_rows × n′
    Z_delay::Matrix{T}      # n_after_reducer × n′
    Z_gather::Matrix{T}  # phase_gather_width × n′ (0 rows unless reducer_phase's
    #                         pos_reduced_phase is fragmented across >1 run. The common
    #                         contiguous case, including "reduce everything", needs none.)

    # Step buffers (fixed width = delay_window(d,τ))
    Y_std_window::Matrix{T} # dim_data × w
    x::Vector{T}            # delay_rows
    z_delay::Vector{T}      # n_after_reducer
    z_gather::Vector{T}  # phase_gather_width
end

"""
    make_cache(enc::Encoder{T}, N::Int=0) -> EncoderCache{T}

Build an encoder cache, optionally pre-sized by `N`. Pass `N=0` (default) if
you only need [`predict_step!`](@ref).
"""
function make_cache(enc::Encoder{T}, N::Int = 0) where {T}
    d, τ = enc.d, enc.τ
    dim_data = enc.dim_data
    n = N > 0 ? N - (delay_window(d, τ) - 1) : 0
    n ≥ 0 || throw(
        ArgumentError(
        "N must exceed delay_window(d,τ)-1 = $(delay_window(d, τ) - 1) to have valid " *
        "output columns, got N=$N"
    )
    )
    n_x = delay_rows(d)
    n_z_delay = _n_z_delay(enc)
    n_gather = _phase_gather_width(enc.reducer_phase)
    w = delay_window(d, τ)
    return EncoderCache{T}(
        Matrix{T}(undef, dim_data, N),
        Matrix{T}(undef, n_x, n),
        Matrix{T}(undef, n_z_delay, n),
        Matrix{T}(undef, n_gather, n),
        Matrix{T}(undef, dim_data, w),
        Vector{T}(undef, n_x),
        Vector{T}(undef, n_z_delay),
        Vector{T}(undef, n_gather)
    )
end

# Named shorthand for the common "step-only" cache size
make_step_cache(enc::Encoder) = make_cache(enc, 0)

# Compute the number of rows after `reducer_delay` (used by cache sizing)
_n_z_delay(enc::Encoder) = _n_z_delay(enc.reducer_delay, enc.d)

function _n_z_delay(dr::DelayReducer, d::Vector{Int})
    delay_rows(d) - sum(d[dr.idxs_reduced_delay]; init = 0) + sum(dr.outdims; init = 0)
end

_n_z_delay(::NoStage, d::Vector{Int}) = delay_rows(d)

# Rows `reducer_phase` needs gathered into scratch before `predict`. 0 for a group
# whose selection is a single contiguous run (fed as a direct view instead).
_phase_gather_width(::NoStage) = 0
function _phase_gather_width(pr::PhaseReducer)
    w = 0
    for pos in pr.pos_reduced_phase
        length(pos) > 1 && (w += sum(length, pos; init = 0))
    end
    return w
end

## predict! — full batch ##

"""
    predict!(Z, enc::Encoder, Y; cache=make_cache(enc, size(Y,2)))

Encode `Y` (`dim_data × N`) into the pre-allocated phase matrix `Z`
(`dim_phase × n`) using the supplied cache.

    Y → transform → std_data → delay-embed → reducer_delay → reducer_phase → std_phase → Z

For repeated calls in a sampling loop, allocate the cache once with
[`make_cache`](@ref) and pass it in.
"""
function predict!(
        Z::AbstractMatrix{T},
        enc::Encoder{T},
        Y::AbstractMatrix;
        cache::EncoderCache{T} = make_cache(enc, size(Y, 2))
) where {T}
    return _predict!(Z, enc, Y, cache, enc.transform)
end

# `predict!` with the data transform `transform` in place of `enc.transform`; the rollout
# passes `_NO`, as its buffers already hold transformed data
function _predict!(Z::AbstractMatrix{T}, enc::Encoder{T}, Y::AbstractMatrix,
        cache::EncoderCache{T}, transform::Union{NoStage, RowTransform}) where {T}
    size(Y, 1) == enc.dim_data || throw(
        DimensionMismatch(
        "Y has $(size(Y, 1)) rows but enc.dim_data = $(enc.dim_data)"
    )
    )
    N = size(Y, 2)
    n = N - (delay_window(enc.d, enc.τ) - 1)
    n > 0 ||
        throw(ArgumentError("Y must have more than delay_window(d,τ)-1 = " *
                            "$(delay_window(enc.d, enc.τ) - 1) columns"))
    size(Z, 1) == enc.dim_phase || throw(
        DimensionMismatch(
        "Z has $(size(Z, 1)) rows, expected dim_phase = $(enc.dim_phase)"
    )
    )
    size(Z, 2) == n || throw(
        DimensionMismatch(
        "Z has $(size(Z, 2)) columns, expected n = $n"
    )
    )

    _ensure_batch_cache!(cache, enc, N, n)

    # Sized views into the (possibly oversized) cache buffers
    Y_std = view(cache.Y_std, :, 1:N)
    X = view(cache.X, :, 1:n)
    Z_delay = view(cache.Z_delay, :, 1:n)
    Z_gather = view(cache.Z_gather, :, 1:n)

    # (0) transform: raw y → u (NoStage → plain copy)
    apply!(Y_std, transform, Y)

    # (1) std_data (in-place)
    apply!(Y_std, enc.std_data, Y_std)

    # (2) delay embed
    delay_embed!(X, Y_std, enc.d, enc.τ)

    # (3) reducer_delay
    apply_delay_reducer!(Z_delay, enc.reducer_delay, X, enc.d)

    # (3b) std_delay (in-place; NoStage → no-op)
    apply!(Z_delay, enc.std_delay, Z_delay)

    # (4) reducer_phase → caller's Z
    apply_phase_reducer!(Z, enc.reducer_phase, Z_delay, Z_gather)

    # (5) std_phase (in-place on Z)
    apply!(Z, enc.std_phase, Z)

    return Z
end

## predict — allocating ##

"""
    predict(enc::Encoder, y) -> StateSpaceSet{P, T}

Encode `y` and return the phase embedding as a `StateSpaceSet` with
`n′ = n - (delay_window(d,τ)-1)` points of dimension `P`.

Preferred inputs: `StateSpaceSet`, `ColVecs`, `RowVecs`, or
`AbstractVector{<:AbstractVector}`. A plain `AbstractMatrix` is accepted too
(as `dims × samples`, with a warning). For repeated calls, use
[`predict!`](@ref) with [`EncoderCache`](@ref) to avoid allocation.
"""
function predict(
        enc::Encoder{T},
        y::_Input
) where {T}
    Y = _to_colmajor(y)
    N = size(Y, 2)
    n = N - (delay_window(enc.d, enc.τ) - 1)
    Z = Matrix{T}(undef, enc.dim_phase, n)
    predict!(Z, enc, Y)
    return StateSpaceSet(Matrix{T}(transpose(Z)))
end

function predict(enc::Encoder{T}, y::AbstractVector{<:Union{Missing, Real}}) where {T}
    N = length(y)
    n = N - (delay_window(enc.d, enc.τ) - 1)
    Z = Matrix{T}(undef, enc.dim_phase, n)
    predict!(Z, enc, _targets_to_colmajor(y))
    return StateSpaceSet(Matrix{T}(transpose(Z)))
end

## predict_step! — one column ##

"""
    predict_step!(z, enc::Encoder, Y_window; cache)

Encode the single most recent timestep in `Y_window` (`dim_data ×
delay_window(enc.d, enc.τ)`) into `z`. Use this instead of
`predict(enc, Y_buf)[end]`, which encodes the whole buffer just to discard
everything but the last point.
"""
function predict_step!(
        z::AbstractVector{T},
        enc::Encoder{T},
        Y_window::AbstractMatrix;
        cache::EncoderCache{T}
) where {T}
    return _predict_step!(z, enc, Y_window, cache, enc.transform)
end

# `predict_step!` with the data transform `transform` in place of `enc.transform` (`_NO` in
# the rollout)
function _predict_step!(z::AbstractVector{T}, enc::Encoder{T}, Y_window::AbstractMatrix,
        cache::EncoderCache{T}, transform::Union{NoStage, RowTransform}) where {T}
    size(Y_window, 1) == enc.dim_data || throw(
        DimensionMismatch(
        "Y_window has $(size(Y_window, 1)) rows but enc.dim_data = $(enc.dim_data)"
    )
    )
    w = delay_window(enc.d, enc.τ)
    size(Y_window, 2) == w || throw(
        DimensionMismatch(
        "Y_window has $(size(Y_window, 2)) columns, expected $w"
    )
    )
    length(z) == enc.dim_phase || throw(
        DimensionMismatch(
        "z has length $(length(z)), expected $(enc.dim_phase)"
    )
    )

    # (0) transform on the window: raw y → u (NoStage → plain copy)
    apply!(cache.Y_std_window, transform, Y_window)

    # (1) std_data (in-place)
    apply!(cache.Y_std_window, enc.std_data, cache.Y_std_window)

    # (2) delay embed → single column
    delay_embed_step!(cache.x, cache.Y_std_window, enc.d, enc.τ)

    # (3) reducer_delay
    apply_delay_reducer_step!(cache.z_delay, enc.reducer_delay, cache.x, enc.d)

    # (3b) std_delay (in-place; NoStage → no-op)
    apply_step!(cache.z_delay, enc.std_delay, cache.z_delay)

    # (4) reducer_phase → caller's z
    apply_phase_reducer_step!(z, enc.reducer_phase, cache.z_delay, cache.z_gather)

    # (5) std_phase in-place
    apply_step!(z, enc.std_phase, z)

    return z
end

"""
    predict_step(enc::Encoder, Y; cache=make_step_cache(enc)) -> Vector{T}

Allocating single-step version. If `Y` has more columns than
`delay_window(enc.d, enc.τ)`, only the most recent window is sliced off and
encoded. Prefer [`predict_step!`](@ref) inside tight loops.
"""
function predict_step(
        enc::Encoder{T},
        Y::AbstractMatrix;
        cache::EncoderCache{T} = make_step_cache(enc)
) where {T}
    w = delay_window(enc.d, enc.τ)
    Yw = size(Y, 2) == w ? Y : view(Y, :, (lastindex(Y, 2) - w + 1):lastindex(Y, 2))
    z = Vector{T}(undef, enc.dim_phase)
    return predict_step!(z, enc, Yw; cache = cache)
end

## Cache helpers ##

# Grow batch buffers if needed; never shrink.
function _ensure_batch_cache!(
        cache::EncoderCache{T}, enc::Encoder{T}, N::Int, n::Int
) where {T}
    n_x = delay_rows(enc.d)
    n_z_delay = _n_z_delay(enc)
    n_gather = _phase_gather_width(enc.reducer_phase)

    if size(cache.Y_std, 2) < N || size(cache.Y_std, 1) != enc.dim_data
        cache.Y_std = Matrix{T}(undef, enc.dim_data, N)
    end
    if size(cache.X, 2) < n || size(cache.X, 1) != n_x
        cache.X = Matrix{T}(undef, n_x, n)
    end
    if size(cache.Z_delay, 2) < n || size(cache.Z_delay, 1) != n_z_delay
        cache.Z_delay = Matrix{T}(undef, n_z_delay, n)
    end
    if size(cache.Z_gather, 2) < n || size(cache.Z_gather, 1) != n_gather
        cache.Z_gather = Matrix{T}(undef, n_gather, n)
    end
    return cache
end
