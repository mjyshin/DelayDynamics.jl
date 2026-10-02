## Stage application primitives (in-place) ##
# `apply!(out, stage, in)` writes a stage's output into pre-allocated `out` (column-major,
# samples along columns). `apply_step!` is the single-column analogue, used by
# `predict_step!`'s hot path to avoid materializing single-column matrix views.

## NaN-safe reducer predict ##

# Like `MultivariateStats.predict(reducer, X)`, but a NaN column gets an all-NaN output
# column instead — out-of-sample extension (e.g. a `KDTree` query) is undefined for NaN
# input. Uses `_reducer_outdim`, not `outdim`: the latter has no method for `UMAPResult`.
function _predict_masked(reducer, X::AbstractMatrix{T}) where {T}
    keep = _finite_cols(X)
    all(keep) && return MultivariateStats.predict(reducer, X)
    n = size(X, 2)
    any(keep) || return fill(T(NaN), _reducer_outdim(reducer), n)
    clean = MultivariateStats.predict(reducer, view(X, :, keep))
    out = fill(T(NaN), size(clean, 1), n)
    copyto!(view(out, :, keep), clean)
    return out
end

# Single-column analogue for `apply_*_step!`'s hot path.
function _predict_masked(reducer, x::AbstractVector{T}) where {T}
    any(isnan, x) && return fill(T(NaN), _reducer_outdim(reducer))
    return MultivariateStats.predict(reducer, x)
end

## Standardize (ZScoreTransform) ##

"""
    apply!(out::AbstractMatrix, stage, src::AbstractMatrix) -> out

Apply an encoding `stage` (a `ZScoreTransform`, `NoStage`, or a reducer) to
`src` (full batch), writing into `out`. See [`apply_step!`](@ref) for the
single-column version.
"""
function apply!(out::AbstractMatrix{T}, std::ZScoreTransform, src::AbstractMatrix) where {T}
    if out !== src
        copyto!(out, src)
    end
    StatsBase.transform!(std, out)
    return out
end

"""
    apply_step!(out::AbstractVector, stage, src::AbstractVector) -> out

Single-column version of [`apply!`](@ref).
"""
function apply_step!(out::AbstractVector{T}, std::ZScoreTransform, src::AbstractVector) where {T}
    if out !== src
        copyto!(out, src)
    end
    StatsBase.transform!(std, out)
    return out
end

# NoStage in a standardization slot is a no-op. Reducer slots have their own NoStage
# methods below (apply_delay_reducer!/apply_phase_reducer!).
function apply!(out::AbstractMatrix, ::NoStage, src::AbstractMatrix)
    (out === src || copyto!(out, src); out)
end
function apply_step!(out::AbstractVector, ::NoStage, src::AbstractVector)
    (out === src || copyto!(out, src); out)
end

## Asinh stage ##

function apply!(out::AbstractMatrix{T}, ::AsinhStage, src::AbstractMatrix) where {T}
    out === src || copyto!(out, src)
    out .= asinh.(out)
    return out
end

function apply_step!(out::AbstractVector{T}, ::AsinhStage, src::AbstractVector) where {T}
    out === src || copyto!(out, src)
    out .= asinh.(out)
    return out
end

## Delay embedding (in-place) ##

"""
    delay_embed!(Z, Y, d, τ, delay)

Fill `Z` (`delay_rows(I, delay, d) × n′`) with the delay-embedded
representation of `Y` (`I × n`).

Let `wmax = delay_window(d,τ)`. For each input row `i`:
- if `i ∈ delay` (own depth `d_i`, lag `τ_i`): emits `d_i` rows, row
  `j=1..d_i` reading column `t + wmax - 1 - (d_i-j)*τ_i`. Row `j=d_i` is
  "now" (lag 0), anchored the same way regardless of the variable's own
  window depth; row `j=1` is oldest.
- otherwise: emits one row, the most recent `n′` values of `Y[i, :]`.

`n′ = n - (wmax-1)`.
"""
function delay_embed!(
        Z::AbstractMatrix{T},
        Y::AbstractMatrix,
        d::AbstractVector{Int}, τ::AbstractVector{Int}, delay::AbstractVector{Int}
) where {T}
    I = size(Y, 1)
    n = size(Y, 2)
    wmax = delay_window(d, τ)
    n′ = n - (wmax - 1)
    n′ > 0 || throw(
        ArgumentError(
        "Need n > delay_window(d,τ)-1 = $(wmax - 1) input columns, got $n"
    )
    )
    size(Z, 1) == delay_rows(I, delay, d) || throw(
        DimensionMismatch(
        "Z has $(size(Z, 1)) rows, expected $(delay_rows(I, delay, d))"
    )
    )
    size(Z, 2) == n′ || throw(
        DimensionMismatch(
        "Z has $(size(Z, 2)) columns, expected $n′"
    )
    )

    offset = wmax - 1    # column offset for pass-through rows ("now")
    out_row = 1
    vi = 1
    @inbounds for i in 1:I
        if vi ≤ length(delay) && delay[vi] == i
            di, τi = d[vi], τ[vi]
            for j in 1:di
                col_start = offset - (di - j) * τi
                @simd for t in 1:n′
                    Z[out_row, t] = Y[i, col_start + t]
                end
                out_row += 1
            end
            vi += 1
        else
            @simd for t in 1:n′
                Z[out_row, t] = Y[i, offset + t]
            end
            out_row += 1
        end
    end
    return Z
end

"""
    delay_embed_step!(z, Y_window, d, τ, delay)

Single-column delay embedding for the hot path. `Y_window` is `I ×
delay_window(d,τ)`; `z` is a length-`delay_rows(I, delay, d)` vector holding
the delay-embedded column for the most recent timestep.
"""
function delay_embed_step!(
        z::AbstractVector{T},
        Y_window::AbstractMatrix,
        d::AbstractVector{Int}, τ::AbstractVector{Int}, delay::AbstractVector{Int}
) where {T}
    I = size(Y_window, 1)
    wmax = delay_window(d, τ)
    size(Y_window, 2) == wmax || throw(
        DimensionMismatch(
        "Y_window has $(size(Y_window, 2)) columns, expected $wmax"
    )
    )
    length(z) == delay_rows(I, delay, d) || throw(
        DimensionMismatch(
        "z has length $(length(z)), expected $(delay_rows(I, delay, d))"
    )
    )

    out_row = 1
    vi = 1
    @inbounds for i in 1:I
        if vi ≤ length(delay) && delay[vi] == i
            di, τi = d[vi], τ[vi]
            for j in 1:di
                z[out_row] = Y_window[i, wmax - (di - j) * τi]
                out_row += 1
            end
            vi += 1
        else
            z[out_row] = Y_window[i, wmax]    # latest value
            out_row += 1
        end
    end
    return z
end

## DelayReducer apply ##

"""
    apply_delay_reducer!(Z_out, dr, Z_in, d, dim_data_total)

Apply per-variable reduction to the delay-embedded matrix `Z_in`. A `d[vi]`-row
block reduces through its reducer if that variable is in `dr.vars_reduce_delay`, otherwise
passes through unchanged. Rows outside `dr.vars_delay` pass through as one row.

Layout (`Z_in`):  `[var₁'s d[1] rows] [pass-through rows] [var₂'s d[2] rows] …`
Layout (`Z_out`): `[var₁'s outdim₁-or-d[1] rows] [pass-through rows] …`
"""
function apply_delay_reducer!(
        Z_out::AbstractMatrix{T},
        dr::DelayReducer{T, R},
        Z_in::AbstractMatrix,
        d::Vector{Int},
        dim_data_total::Int
) where {T, R}
    in_row = 1
    out_row = 1
    vi = 1
    ri = 1
    @inbounds for i in 1:dim_data_total
        if vi ≤ length(dr.vars_delay) && dr.vars_delay[vi] == i
            di = d[vi]
            d_block = view(Z_in, in_row:(in_row + di - 1), :)
            if ri ≤ length(dr.vars_reduce_delay) && dr.vars_reduce_delay[ri] == i
                outdim_k = dr.outdims[ri]
                reduced = _predict_masked(dr.reducers[ri], d_block)
                copyto!(view(Z_out, out_row:(out_row + outdim_k - 1), :), reduced)
                out_row += outdim_k
                ri += 1
            else
                # delayed but not reduced: d[vi]-row pass-through
                copyto!(view(Z_out, out_row:(out_row + di - 1), :), d_block)
                out_row += di
            end
            in_row += di
            vi += 1
        else
            # 1-row pass-through
            copyto!(view(Z_out, out_row, :), view(Z_in, in_row, :))
            in_row += 1
            out_row += 1
        end
    end
    return Z_out
end

# NoStage: no reduction, Z_in is already the desired output.
function apply_delay_reducer!(
        Z_out::AbstractMatrix, ::NoStage, Z_in::AbstractMatrix, ::Vector{Int}, ::Int
)
    return Z_out === Z_in ? Z_out : copyto!(Z_out, Z_in)
end

# Single-column variants for predict_step!
function apply_delay_reducer_step!(
        z_out::AbstractVector{T},
        dr::DelayReducer{T, R},
        z_in::AbstractVector,
        d::Vector{Int},
        dim_data_total::Int
) where {T, R}
    in_row = 1
    out_row = 1
    vi = 1
    ri = 1
    @inbounds for i in 1:dim_data_total
        if vi ≤ length(dr.vars_delay) && dr.vars_delay[vi] == i
            di = d[vi]
            block = view(z_in, in_row:(in_row + di - 1))     # length d[vi]
            if ri ≤ length(dr.vars_reduce_delay) && dr.vars_reduce_delay[ri] == i
                outdim_k = dr.outdims[ri]
                reduced = _predict_masked(dr.reducers[ri], block)
                copyto!(view(z_out, out_row:(out_row + outdim_k - 1)), reduced)
                out_row += outdim_k
                ri += 1
            else
                copyto!(view(z_out, out_row:(out_row + di - 1)), block)
                out_row += di
            end
            in_row += di
            vi += 1
        else
            z_out[out_row] = z_in[in_row]
            in_row += 1
            out_row += 1
        end
    end
    return z_out
end

function apply_delay_reducer_step!(
        z_out::AbstractVector, ::NoStage, z_in::AbstractVector, ::Vector{Int}, ::Int)
    z_out === z_in ? z_out : copyto!(z_out, z_in)
end

## Contiguous-range gather/scatter primitive ##

"""
    _gather_ranges!(dest, src, ranges)

Copy the rows/entries of `src` named by `ranges` into `dest`, one `copyto!`
per contiguous run. Shared by `reducer_phase` fit-time pooling and the
apply-time gather/scatter in
`apply_phase_reducer!`/`apply_phase_reducer_step!`.
"""
function _gather_ranges!(
        dest::AbstractMatrix, src::AbstractMatrix, ranges::Vector{UnitRange{Int}}
)
    row = 1
    @inbounds for r in ranges
        w = length(r)
        copyto!(view(dest, row:(row + w - 1), :), view(src, r, :))
        row += w
    end
    return dest
end

function _gather_ranges!(
        dest::AbstractVector, src::AbstractVector, ranges::Vector{UnitRange{Int}}
)
    row = 1
    @inbounds for r in ranges
        w = length(r)
        copyto!(view(dest, row:(row + w - 1)), view(src, r))
        row += w
    end
    return dest
end

## PhaseReducer apply ##

"""
    apply_phase_reducer!(Z_out, pr, Z_in, scratch)

Reduce the pooled rows in each of `pr.sel_ranges`'s groups independently, and
write `vcat(reduced_group_1, ..., reduced_group_n, passthrough rows)` into
`Z_out`.

A group whose `sel_ranges[k]` is a single contiguous run is fed to `predict`
directly as a view, at zero gather cost. A fragmented selection (>1 run)
gathers into part of `scratch` first; groups share one `scratch` buffer
sequentially, sized by `_phase_gather_width`.
"""
function apply_phase_reducer!(
        Z_out::AbstractMatrix{T}, pr::PhaseReducer{T, R}, Z_in::AbstractMatrix,
        scratch::AbstractMatrix{T}
) where {T, R}
    out_row = 1
    gather_row = 1
    @inbounds for k in eachindex(pr.reducers)
        sr = pr.sel_ranges[k]
        gw = length(sr) > 1 ? sum(length, sr; init = 0) : 0
        Zsel = gw == 0 ? view(Z_in, only(sr), :) :
               _gather_ranges!(view(scratch, gather_row:(gather_row + gw - 1), :), Z_in, sr)
        gather_row += gw
        # predict's return type isn't inferrable; use pr.outdims (Int), not
        # size(reduced, 1), so the view bounds below stay concretely typed.
        od = pr.outdims[k]
        copyto!(view(Z_out, out_row:(out_row + od - 1), :),
            _predict_masked(pr.reducers[k], Zsel))
        out_row += od
    end
    _gather_ranges!(view(Z_out, out_row:size(Z_out, 1), :), Z_in, pr.rest_ranges)
    return Z_out
end

function apply_phase_reducer!(
        Z_out::AbstractMatrix, ::NoStage, Z_in::AbstractMatrix, ::AbstractMatrix
)
    Z_out === Z_in ? Z_out : copyto!(Z_out, Z_in)
end

function apply_phase_reducer_step!(
        z_out::AbstractVector{T}, pr::PhaseReducer{T, R}, z_in::AbstractVector,
        scratch::AbstractVector{T}
) where {T, R}
    out_row = 1
    gather_row = 1
    @inbounds for k in eachindex(pr.reducers)
        sr = pr.sel_ranges[k]
        gw = length(sr) > 1 ? sum(length, sr; init = 0) : 0
        zsel = gw == 0 ? view(z_in, only(sr)) :
               _gather_ranges!(view(scratch, gather_row:(gather_row + gw - 1)), z_in, sr)
        gather_row += gw
        od = pr.outdims[k]
        copyto!(view(z_out, out_row:(out_row + od - 1)),
            _predict_masked(pr.reducers[k], zsel))
        out_row += od
    end
    _gather_ranges!(view(z_out, out_row:length(z_out)), z_in, pr.rest_ranges)
    return z_out
end

function apply_phase_reducer_step!(
        z_out::AbstractVector, ::NoStage, z_in::AbstractVector, ::AbstractVector)
    z_out === z_in ? z_out : copyto!(z_out, z_in)
end
