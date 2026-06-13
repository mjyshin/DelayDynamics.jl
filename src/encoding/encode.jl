#================#
#= EncoderCache =#
#================#

"""
    EncoderCache{T}

Pre-allocated scratch buffers for `predict!` / `predict_step!`. Allocate once per Encoder
and reuse across many calls — the entire point of this type is to keep the hot path
allocation-free.

The cache stores its buffers at the *largest* width seen so far; each call takes views
sized to the actual width it needs. Growing is rare in practice (forecast loops use a
fixed window width), so this monotonic-growth strategy keeps repeated calls allocation-
free without forcing the user to size the cache up front.

"""
mutable struct EncoderCache{T <: AbstractFloat}
    # Batch buffers (grow as needed)
    Y_std::Matrix{T}        # dim_data × n
    X::Matrix{T}            # delay_rows × n′
    Z_delay::Matrix{T}      # n_after_reducer × n′

    # Step buffers (fixed width = (d-1)τ + 1)
    y_std::Matrix{T}        # dim_data × w
    x::Vector{T}            # delay_rows
    z_delay::Vector{T}      # n_after_reducer
end

"""
    make_cache(enc::Encoder{T}, N::Int=0) -> EncoderCache{T}

Build an encoder cache. The optional `N` pre-sizes the batch buffers; the cache will
still grow on demand if a subsequent call passes a larger `N`. Pass `N=0` (the default)
when you only need [`predict_step!`](@ref).
"""
function make_cache(enc::Encoder{T}, N::Int = 0) where {T}
    d, τ = enc.d, enc.τ
    dim_data = enc.dim_data
    n = N > 0 ? N - (d - 1) * τ : 0
    n ≥ 0 || throw(
        ArgumentError(
            "N must exceed (d-1)τ = $((d - 1) * τ) to have valid output columns, got N=$N"
        )
    )
    drows = delay_rows(dim_data, enc.delay, d)
    rrows = _after_reducer_rows(enc)
    w = delay_window(d, τ)
    return EncoderCache{T}(
        Matrix{T}(undef, dim_data, N),
        Matrix{T}(undef, drows, n),
        Matrix{T}(undef, rrows, n),
        Matrix{T}(undef, dim_data, w),
        Vector{T}(undef, drows),
        Vector{T}(undef, rrows),
    )
end

# Backward-compatible alias for the common "step-only" cache
make_step_cache(enc::Encoder) = make_cache(enc, 0)

# Compute the number of rows after `reducer_delay` (used by cache sizing)
_after_reducer_rows(enc::Encoder) =
    _after_reducer_rows(enc.reducer_delay, enc.dim_data, enc.delay, enc.d)

_after_reducer_rows(dr::DelayReducer, dim_data::Int, delay::Vector{Int}, ::Int) =
    sum(dr.outdims; init = 0) + (dim_data - length(delay))

_after_reducer_rows(::NoStage, dim_data::Int, delay::Vector{Int}, d::Int) =
    delay_rows(dim_data, delay, d)


#=========================#
#= predict! — full batch =#
#=========================#

"""
    predict!(Z, enc::Encoder, Y; cache=make_cache(enc, size(Y,2)))

Encode `Y` (`dim_data × N`) into the pre-allocated phase matrix `Z` (`dim_phase × n`)
using the supplied cache. Returns `Z`.

The pipeline is:

    Y → std_data → delay-embed → reducer_delay → std_delay → reducer_phase → std_phase → Z

A `NoStage` field in the encoder skips its stage with zero overhead. For repeated calls
in a sampling loop, allocate the cache once with [`make_cache`](@ref) and pass it in.
"""
function predict!(
        Z::AbstractMatrix{T},
        enc::Encoder{T},
        Y::AbstractMatrix;
        cache::EncoderCache{T} = make_cache(enc, size(Y, 2)),
    ) where {T}
    size(Y, 1) == enc.dim_data || throw(
        DimensionMismatch(
            "Y has $(size(Y, 1)) rows but enc.dim_data = $(enc.dim_data)"
        )
    )
    N = size(Y, 2)
    n = N - (enc.d - 1) * enc.τ
    n > 0 || throw(ArgumentError("Y must have more than (d-1)τ = $((enc.d - 1) * enc.τ) columns"))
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

    # (1) std_data
    apply!(Y_std, enc.std_data, Y)

    # (2) delay embed
    delay_embed!(X, Y_std, enc.d, enc.τ, enc.delay)

    # (3) reducer_delay
    apply_delay_reducer!(Z_delay, enc.reducer_delay, X, enc.d, enc.dim_data)

    # (4) std_delay (in-place)
    apply!(Z_delay, enc.std_delay, Z_delay)

    # (5) reducer_phase → caller's Z
    apply_phase_reducer!(Z, enc.reducer_phase, Z_delay)

    # (6) std_phase (in-place on Z)
    apply!(Z, enc.std_phase, Z)

    return Z
end


#==============================#
#= predict — allocating       =#
#==============================#

"""
    predict(enc::Encoder, y) -> StateSpaceSet{P, T}

Encode `y` and return the phase embedding as a `StateSpaceSet` with
`n′ = n - (d-1)τ` points of dimension `P`.

Preferred inputs: `StateSpaceSet`, `ColVecs`, `RowVecs`, or
`AbstractVector{<:AbstractVector}` (each element is one sample). A plain
`AbstractMatrix` is accepted but interpreted as `(dims × samples)` and triggers
a warning. For repeated calls in tight loops, use [`predict!`](@ref) with a
pre-allocated output matrix and [`EncoderCache`](@ref) to avoid allocation.
"""
function predict(
        enc::Encoder{T},
        y::_Input,
    ) where {T}
    Y = _to_colmajor(y)
    N = size(Y, 2)
    n = N - (enc.d - 1) * enc.τ
    Z = Matrix{T}(undef, enc.dim_phase, n)
    predict!(Z, enc, Y)
    return StateSpaceSet(Matrix{T}(transpose(Z)))
end

function predict(enc::Encoder{T}, y::AbstractVector{<:Real}) where {T}
    N = length(y)
    n = N - (enc.d - 1) * enc.τ
    Z = Matrix{T}(undef, enc.dim_phase, n)
    predict!(Z, enc, reshape(y, 1, :))
    return StateSpaceSet(Matrix{T}(transpose(Z)))
end

predict(emb::Embedding, y::_Input) = predict(emb.encoder, y)
predict(emb::Embedding, y::AbstractVector{<:Real}) = predict(emb.encoder, y)


#===============================#
#= predict_step! — one column  =#
#===============================#

"""
    predict_step!(z, enc::Encoder, Y_window; cache)

Encode the *single* most recent timestep represented by `Y_window` (`dim_data × ((d-1)τ+1)`).
`z` is a length-`dim_phase` vector that receives the phase point. Returns `z`.

This replaces the `predict(enc, Y_buf)[end]` pattern in tight forecast loops, which
previously encoded an entire buffer just to discard everything except the last point.
"""
function predict_step!(
        z::AbstractVector{T},
        enc::Encoder{T},
        Y_window::AbstractMatrix;
        cache::EncoderCache{T},
    ) where {T}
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

    # (1) std_data on the window (per-row standardization needs all w columns)
    apply!(cache.y_std, enc.std_data, Y_window)

    # (2) delay embed → single column
    delay_embed_step!(cache.x, cache.y_std, enc.d, enc.τ, enc.delay)

    # (3) reducer_delay
    apply_delay_reducer_step!(
        cache.z_delay, enc.reducer_delay, cache.x,
        enc.d, enc.dim_data
    )

    # (4) std_delay in-place
    apply_step!(cache.z_delay, enc.std_delay, cache.z_delay)

    # (5) reducer_phase → caller's z
    apply_phase_reducer_step!(z, enc.reducer_phase, cache.z_delay)

    # (6) std_phase in-place
    apply_step!(z, enc.std_phase, z)

    return z
end

"""
    predict_step(enc::Encoder, Y; cache=make_step_cache(enc)) -> Vector{T}

Allocating single-step variant. If `Y` has more columns than `delay_window(enc.d,
enc.τ)`, the most recent window is sliced off and encoded — handy for forecast
user code that has a longer history matrix on hand. Allocates a fresh cache by
default; pass a reusable `EncoderCache` to avoid per-call allocation.

Prefer [`predict_step!`](@ref) inside tight loops to also skip the output-vector
allocation.
"""
function predict_step(
        enc::Encoder{T},
        Y::AbstractMatrix;
        cache::EncoderCache{T} = make_step_cache(enc),
    ) where {T}
    w = delay_window(enc.d, enc.τ)
    Yw = size(Y, 2) == w ? Y : view(Y, :, (lastindex(Y, 2) - w + 1):lastindex(Y, 2))
    z = Vector{T}(undef, enc.dim_phase)
    return predict_step!(z, enc, Yw; cache = cache)
end


#===========================#
#= Extended-phase variants =#
#===========================#
#
# `ExtendedDataDynamics` propagators consume a phase that concatenates the standardized
# raw data with the reduced phase. These wrappers stack the two efficiently — they reuse
# the standardized data buffer that `predict!`/`predict_step!` already produces, so no
# additional standardization pass is needed.

"""
    predict_extended!(YZ, enc::Encoder, Y; cache) -> YZ

Like [`predict!`](@ref) but writes `YZ` (`(dim_data + dim_phase) × n`) where the top
`dim_data` rows are the standardized, column-truncated input data and the bottom
`dim_phase` rows are the phase embedding. Used by `ExtendedDataDynamics`.
"""
function predict_extended!(
        YZ::AbstractMatrix{T},
        enc::Encoder{T},
        Y::AbstractMatrix;
        cache::EncoderCache{T} = make_cache(enc, size(Y, 2)),
    ) where {T}
    expected_rows = enc.dim_data + enc.dim_phase
    size(YZ, 1) == expected_rows || throw(
        DimensionMismatch(
            "YZ has $(size(YZ, 1)) rows, expected dim_data + dim_phase = $expected_rows"
        )
    )
    N = size(Y, 2)
    n = N - (enc.d - 1) * enc.τ
    size(YZ, 2) == n || throw(
        DimensionMismatch(
            "YZ has $(size(YZ, 2)) columns, expected n = $n"
        )
    )

    Y_top = view(YZ, 1:enc.dim_data, :)
    Z_bot = view(YZ, (enc.dim_data + 1):expected_rows, :)

    # Encode into the bottom block; cache.Y_std now holds the standardized Y.
    predict!(Z_bot, enc, Y; cache = cache)

    # Copy the last n columns of the standardized input into the top block.
    offset = N - n
    @inbounds for j in 1:n, i in 1:enc.dim_data
        Y_top[i, j] = cache.Y_std[i, offset + j]
    end
    return YZ
end

"""
    predict_step_extended!(yz, enc::Encoder, Y_window; cache) -> yz

Single-timestep variant of [`predict_extended!`](@ref). `yz` is a length-
`(dim_data + dim_phase)` vector with the standardized latest data column on top and the
phase point on the bottom.
"""
function predict_step_extended!(
        yz::AbstractVector{T},
        enc::Encoder{T},
        Y_window::AbstractMatrix;
        cache::EncoderCache{T},
    ) where {T}
    expected_len = enc.dim_data + enc.dim_phase
    length(yz) == expected_len || throw(
        DimensionMismatch(
            "yz has length $(length(yz)), expected $expected_len"
        )
    )

    y_top = view(yz, 1:enc.dim_data)
    z_bot = view(yz, (enc.dim_data + 1):expected_len)

    predict_step!(z_bot, enc, Y_window; cache = cache)

    w = delay_window(enc.d, enc.τ)
    @inbounds for i in 1:enc.dim_data
        y_top[i] = cache.y_std[i, w]
    end
    return yz
end


#=================#
#= Cache helpers =#
#=================#

# Grow batch buffers if needed. We never shrink — a single cache works across
# variable-width calls with monotonic growth.
function _ensure_batch_cache!(
        cache::EncoderCache{T}, enc::Encoder{T}, N::Int, n::Int,
    ) where {T}
    drows = delay_rows(enc.dim_data, enc.delay, enc.d)
    rrows = _after_reducer_rows(enc)

    if size(cache.Y_std, 2) < N || size(cache.Y_std, 1) != enc.dim_data
        cache.Y_std = Matrix{T}(undef, enc.dim_data, N)
    end
    if size(cache.X, 2) < n || size(cache.X, 1) != drows
        cache.X = Matrix{T}(undef, drows, n)
    end
    if size(cache.Z_delay, 2) < n || size(cache.Z_delay, 1) != rrows
        cache.Z_delay = Matrix{T}(undef, rrows, n)
    end
    return cache
end
