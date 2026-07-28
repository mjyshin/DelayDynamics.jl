## Stage application primitives (in-place) ##
#
# Conventions:
#  - `apply!(out, stage, in)` writes the stage's output into pre-allocated `out`.
#  - All matrices are column-major with samples along columns (Julia convention for
#    multivariate data; one observation = one column).
#
# Two flavours are provided per stage:
#  - matrix flavour: `apply!(Matrix, stage, Matrix)`  — used by `predict!` (full batch)
#  - vector flavour: `apply_step!(Vector, stage, Vector)` — used by `predict_step!` (1 column)
# The vector flavour avoids materializing single-column matrix views in the hot path.

## Standardize (ZScoreTransform) ##

"""
    apply!(out::AbstractMatrix, stage, src::AbstractMatrix) -> out

Write the result of applying an encoding `stage` (e.g. a `ZScoreTransform`, `NoStage`, or
a reducer) to `src` (full batch, samples along columns) into pre-allocated `out`, and
return it. See [`apply_step!`](@ref) for the single-column (rollout) analogue.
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

Single-column analogue of [`apply!`](@ref), used by `predict_step!`'s rollout hot path
to avoid materializing single-column matrix views.
"""
function apply_step!(out::AbstractVector{T}, std::ZScoreTransform, src::AbstractVector) where {T}
    if out !== src
        copyto!(out, src)
    end
    StatsBase.transform!(std, out)
    return out
end

# NoStage in a standardization slot (e.g. `std_delay` when not applicable) is a no-op.
# The generic reducer slots have their own `apply_delay_reducer!`/`apply_phase_reducer!`
# NoStage methods. These cover the plain `apply!`/`apply_step!` std slot.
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

Fill `Z` (`delay_rows(I, delay, d) × n′`) with the delay-embedded representation of
`Y` (`I × n`). `d`/`τ` are each a uniform scalar, or an `AbstractVector{Int}` aligned
with `delay` giving a per-variable window depth/lag. Let `wmax = delay_window(d,τ)`
(the deepest window across every delayed variable). For each input row `i`:

- if `i ∈ delay` (at position `vi`, own depth `d_i`/lag `τ_i`): emits `d_i` rows, row
  `j=1..d_i` at input column `t + wmax - 1 - (d_i-j)*τ_i` — row `j=d_i` is "now" (lag 0,
  anchored the same way for every variable regardless of its own window depth); row
  `j=1` is oldest. This reduces to the uniform-`(d,τ)` formula `(j-1)τ+t` exactly when
  every variable shares one window (`wmax=(d-1)τ+1`).
- otherwise: emits one row — the most recent `n′` values of `Y[i, :]`.

`n′ = n - (wmax-1)` is the number of valid output columns.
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

Single-column delay embedding for the hot path. `Y_window` must be `I × delay_window(d,τ)`
(`= I × wmax`, the deepest window across every delayed variable). `z` is a length-
`delay_rows(I, delay, d)` vector containing the delay-embedded column *for the most
recent timestep*.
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

Apply per-variable reduction to the delay-embedded matrix `Z_in`. Each `d[vi]`-row
block belonging to a variable in `dr.delay` (`vi` its position in `dr.delay`) either
gets reduced via the corresponding reducer (when that variable is also in `dr.vars`),
or passes through unchanged as raw `d[vi]` rows. Rows for variables outside `dr.delay`
pass through unchanged as a single row.

Layout (rows of `Z_in`):
  [var₁'s d[1] rows] [pass-through rows] [var₂'s d[2] rows] …

Layout (rows of `Z_out`):
  [var₁'s outdim₁-or-d[1] rows] [pass-through rows] [var₂'s outdim₂-or-d[2] rows] …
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
        if vi ≤ length(dr.delay) && dr.delay[vi] == i
            di = d[vi]
            d_block = view(Z_in, in_row:(in_row + di - 1), :)
            if ri ≤ length(dr.vars) && dr.vars[ri] == i
                outdim_k = dr.outdims[ri]
                reduced = MultivariateStats.predict(dr.reducers[ri], d_block)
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

# NoStage: no reduction. Z_in already has the right shape and is the desired output.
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
        if vi ≤ length(dr.delay) && dr.delay[vi] == i
            di = d[vi]
            block = view(z_in, in_row:(in_row + di - 1))     # length d[vi]
            if ri ≤ length(dr.vars) && dr.vars[ri] == i
                outdim_k = dr.outdims[ri]
                reduced = MultivariateStats.predict(dr.reducers[ri], block)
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

Copy the rows (matrix) or entries (vector) of `src` named by `ranges` (a list of maximal
contiguous runs) into `dest` sequentially, one `copyto!` per run. This never touches
`dest` element-by-element. Shared by the fit-time pooling of `reducer_phase`'s selected
rows and the apply-time gather/scatter in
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

Reduce the pooled rows named by each of `pr.sel_ranges`'s groups (independently, with
each group's own fitted reducer). Write `vcat(reduced_group_1, ..., reduced_group_n,
passthrough rows named by pr.rest_ranges)` into `Z_out`.

When a group's `sel_ranges[k]` is a single contiguous run (the common case: a whole
group pooled, or any prefix/suffix/contiguous subset), that run is fed to `predict`
directly as a view, with zero gather cost. Only a fragmented selection (>1 run) uses
(part of) `scratch` to gather into one contiguous block first. Groups share one
`scratch` buffer sequentially, sized by `_phase_gather_width` (the sum of every
fragmented group's own gather need). The passthrough side never needs `scratch`,
fragmented or not. It is always written straight from `Z_in` into `Z_out`.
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
        # `predict`'s return type isn't inferrable. Read the output width from the typed
        # `pr.outdims` field (not `size(reduced, 1)`), so the view/range bounds below
        # stay concretely `Int`-typed. Only the `copyto!` source itself touches the `Any`
        # value.
        od = pr.outdims[k]
        copyto!(view(Z_out, out_row:(out_row + od - 1), :),
            MultivariateStats.predict(pr.reducers[k], Zsel))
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
        # Reducer's `predict` accepts a vector for single-point inference (returns vector).
        # Same `pr.outdims`-not-`length(reduced)` reasoning as the batch method above.
        zsel = gw == 0 ? view(z_in, only(sr)) :
               _gather_ranges!(view(scratch, gather_row:(gather_row + gw - 1)), z_in, sr)
        gather_row += gw
        od = pr.outdims[k]
        copyto!(view(z_out, out_row:(out_row + od - 1)),
            MultivariateStats.predict(pr.reducers[k], zsel))
        out_row += od
    end
    _gather_ranges!(view(z_out, out_row:length(z_out)), z_in, pr.rest_ranges)
    return z_out
end

function apply_phase_reducer_step!(
        z_out::AbstractVector, ::NoStage, z_in::AbstractVector, ::AbstractVector)
    z_out === z_in ? z_out : copyto!(z_out, z_in)
end
