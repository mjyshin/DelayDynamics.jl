## EncoderCache ##

"""
    EncoderCache{T}

Pre-allocated scratch buffers for `predict!` / `predict_step!`. Allocate once per
Encoder and reuse across many calls. The entire point of this type is to keep the hot
path allocation-free.

The cache stores its buffers at the *largest* width seen so far. Each call takes views
sized to the actual width it needs. Growing is rare in practice, since forecast loops
use a fixed window width. This monotonic-growth strategy keeps repeated calls
allocation-free, without forcing the user to size the cache up front.

"""
mutable struct EncoderCache{T <: AbstractFloat}
    # Batch buffers (grow as needed)
    Y_std::Matrix{T}        # dim_data × n
    X::Matrix{T}            # delay_rows × n′
    Z_delay::Matrix{T}      # n_after_reducer × n′
    Z_phase_sel::Matrix{T}  # phase_gather_width × n′ (0 rows unless reducer_phase's
    #                         sel_ranges is fragmented across >1 run. The common
    #                         contiguous case, including "reduce everything", needs none.)

    # Step buffers (fixed width = delay_window(d,τ))
    y_std::Matrix{T}        # dim_data × w
    x::Vector{T}            # delay_rows
    z_delay::Vector{T}      # n_after_reducer
    z_phase_sel::Vector{T}  # phase_gather_width
end

"""
    make_cache(enc::Encoder{T}, N::Int=0) -> EncoderCache{T}

Build an encoder cache. The optional `N` pre-sizes the batch buffers. The cache still
grows on demand if a subsequent call passes a larger `N`. Pass `N=0` (the default) when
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
    drows = delay_rows(dim_data, enc.delay, d)
    rrows = _after_reducer_rows(enc)
    prows = _phase_gather_width(enc.reducer_phase)
    w = delay_window(d, τ)
    return EncoderCache{T}(
        Matrix{T}(undef, dim_data, N),
        Matrix{T}(undef, drows, n),
        Matrix{T}(undef, rrows, n),
        Matrix{T}(undef, prows, n),
        Matrix{T}(undef, dim_data, w),
        Vector{T}(undef, drows),
        Vector{T}(undef, rrows),
        Vector{T}(undef, prows)
    )
end

# Named shorthand for the common "step-only" cache size
make_step_cache(enc::Encoder) = make_cache(enc, 0)

# Compute the number of rows after `reducer_delay` (used by cache sizing)
function _after_reducer_rows(enc::Encoder)
    _after_reducer_rows(enc.reducer_delay, enc.dim_data, enc.delay, enc.d)
end

# `delay` is ignored here. `dr.delay`/`dr.vars` are self-contained. Unlike an
# externally-threaded copy, they can never drift out of sync with the reducer they
# describe. `d` is aligned with `dr.delay` (its full length), so unreduced variables'
# widths are summed via the same double-pointer walk `_var_row_spans` uses (`dr.vars`
# is a sorted subsequence of `dr.delay`).
function _after_reducer_rows(dr::DelayReducer, dim_data::Int, ::Vector{Int}, d::Vector{Int})
    unreduced = 0
    ri = 1
    @inbounds for vi in eachindex(dr.delay)
        if ri ≤ length(dr.vars) && dr.vars[ri] == dr.delay[vi]
            ri += 1
        else
            unreduced += d[vi]
        end
    end
    sum(dr.outdims; init = 0) + unreduced + (dim_data - length(dr.delay))
end

function _after_reducer_rows(::NoStage, dim_data::Int, delay::Vector{Int}, d::Vector{Int})
    delay_rows(dim_data, delay, d)
end

# Number of rows `reducer_phase` needs gathered into scratch before `predict`, summed
# across every group. This is 0 for a group whose `sel_ranges[k]` is a single contiguous
# run: a single contiguous run, including "reduce everything", is fed as a direct view
# with no gather at all. Only a fragmented group's own rows need gathering.
_phase_gather_width(::NoStage) = 0
function _phase_gather_width(pr::PhaseReducer)
    w = 0
    for sr in pr.sel_ranges
        length(sr) > 1 && (w += sum(length, sr; init = 0))
    end
    return w
end

## predict! — full batch ##

"""
    predict!(Z, enc::Encoder, Y; cache=make_cache(enc, size(Y,2)))

Encode `Y` (`dim_data × N`) into the pre-allocated phase matrix `Z` (`dim_phase × n`)
using the supplied cache. Returns `Z`.

The pipeline is:

    Y → std_data → asinh_data → delay-embed → reducer_delay → reducer_phase → std_phase → Z

A `NoStage` field in the encoder skips its stage with zero overhead. For repeated calls
in a sampling loop, allocate the cache once with [`make_cache`](@ref) and pass it in.
"""
function predict!(
        Z::AbstractMatrix{T},
        enc::Encoder{T},
        Y::AbstractMatrix;
        cache::EncoderCache{T} = make_cache(enc, size(Y, 2))
) where {T}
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
    Z_phase_sel = view(cache.Z_phase_sel, :, 1:n)

    # (1) std_data
    apply!(Y_std, enc.std_data, Y)

    # (1b) asinh_data (in-place; NoStage → no-op)
    apply!(Y_std, enc.asinh_data, Y_std)

    # (2) delay embed
    delay_embed!(X, Y_std, enc.d, enc.τ, enc.delay)

    # (3) reducer_delay
    apply_delay_reducer!(Z_delay, enc.reducer_delay, X, enc.d, enc.dim_data)

    # (3b) std_delay (in-place; NoStage → no-op)
    apply!(Z_delay, enc.std_delay, Z_delay)

    # (4) reducer_phase → caller's Z
    apply_phase_reducer!(Z, enc.reducer_phase, Z_delay, Z_phase_sel)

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
`AbstractVector{<:AbstractVector}` (each element is one sample). A plain
`AbstractMatrix` is accepted. It is interpreted as `(dims × samples)` and triggers
a warning. For repeated calls in tight loops, use [`predict!`](@ref) with a
pre-allocated output matrix and [`EncoderCache`](@ref) to avoid allocation.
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

function predict(enc::Encoder{T}, y::AbstractVector{<:Real}) where {T}
    N = length(y)
    n = N - (delay_window(enc.d, enc.τ) - 1)
    Z = Matrix{T}(undef, enc.dim_phase, n)
    predict!(Z, enc, reshape(y, 1, :))
    return StateSpaceSet(Matrix{T}(transpose(Z)))
end

## predict_step! — one column ##

"""
    predict_step!(z, enc::Encoder, Y_window; cache)

Encode the *single* most recent timestep represented by `Y_window`
(`dim_data × delay_window(enc.d, enc.τ)`). `z` is a length-`dim_phase` vector that
receives the phase point. Returns `z`.

This replaces the `predict(enc, Y_buf)[end]` pattern in tight forecast loops. That
pattern encoded an entire buffer just to discard everything except the last point.
"""
function predict_step!(
        z::AbstractVector{T},
        enc::Encoder{T},
        Y_window::AbstractMatrix;
        cache::EncoderCache{T}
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

    # (1b) asinh_data (in-place; NoStage → no-op)
    apply!(cache.y_std, enc.asinh_data, cache.y_std)

    # (2) delay embed → single column
    delay_embed_step!(cache.x, cache.y_std, enc.d, enc.τ, enc.delay)

    # (3) reducer_delay
    apply_delay_reducer_step!(
        cache.z_delay, enc.reducer_delay, cache.x,
        enc.d, enc.dim_data
    )

    # (3b) std_delay (in-place; NoStage → no-op)
    apply_step!(cache.z_delay, enc.std_delay, cache.z_delay)

    # (4) reducer_phase → caller's z
    apply_phase_reducer_step!(z, enc.reducer_phase, cache.z_delay, cache.z_phase_sel)

    # (5) std_phase in-place
    apply_step!(z, enc.std_phase, z)

    return z
end

"""
    predict_step(enc::Encoder, Y; cache=make_step_cache(enc)) -> Vector{T}

Allocating single-step variant. If `Y` has more columns than `delay_window(enc.d,
enc.τ)`, the most recent window is sliced off and encoded. This is handy for forecast
user code that has a longer history matrix on hand. Allocates a fresh cache by
default. Pass a reusable `EncoderCache` to avoid per-call allocation.

Prefer [`predict_step!`](@ref) inside tight loops to also skip the output-vector
allocation.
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

# Grow batch buffers if needed. We never shrink. A single cache works across
# variable-width calls with monotonic growth.
function _ensure_batch_cache!(
        cache::EncoderCache{T}, enc::Encoder{T}, N::Int, n::Int
) where {T}
    drows = delay_rows(enc.dim_data, enc.delay, enc.d)
    rrows = _after_reducer_rows(enc)
    prows = _phase_gather_width(enc.reducer_phase)

    if size(cache.Y_std, 2) < N || size(cache.Y_std, 1) != enc.dim_data
        cache.Y_std = Matrix{T}(undef, enc.dim_data, N)
    end
    if size(cache.X, 2) < n || size(cache.X, 1) != drows
        cache.X = Matrix{T}(undef, drows, n)
    end
    if size(cache.Z_delay, 2) < n || size(cache.Z_delay, 1) != rrows
        cache.Z_delay = Matrix{T}(undef, rrows, n)
    end
    if size(cache.Z_phase_sel, 2) < n || size(cache.Z_phase_sel, 1) != prows
        cache.Z_phase_sel = Matrix{T}(undef, prows, n)
    end
    return cache
end
