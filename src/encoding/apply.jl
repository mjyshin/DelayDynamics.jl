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

function apply!(out::AbstractMatrix{T}, std::ZScoreTransform, src::AbstractMatrix) where {T}
    if out !== src
        copyto!(out, src)
    end
    StatsBase.transform!(std, out)
    return out
end

function apply_step!(out::AbstractVector{T}, std::ZScoreTransform, src::AbstractVector) where {T}
    if out !== src
        copyto!(out, src)
    end
    StatsBase.transform!(std, out)
    return out
end

# NoStage in a standardization slot (e.g. `std_delay` when not applicable) — no-op.
# The generic reducer slots have their own `apply_delay_reducer!`/`apply_phase_reducer!`
# NoStage methods; these cover the plain `apply!`/`apply_step!` std slot.
apply!(out::AbstractMatrix, ::NoStage, src::AbstractMatrix) =
    (out === src || copyto!(out, src); out)
apply_step!(out::AbstractVector, ::NoStage, src::AbstractVector) =
    (out === src || copyto!(out, src); out)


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
`Y` (`I × n`). For each input row:

- if `i ∈ delay`: emits `d` rows at lags `0, τ, …, (d-1)τ` (earliest lag in the smallest row).
- otherwise: emits one row — the most recent `n′` values of `Y[i, :]`.

`n′ = n - (d-1)τ` is the number of valid output columns.
"""
function delay_embed!(
        Z::AbstractMatrix{T},
        Y::AbstractMatrix,
        d::Int, τ::Int, delay::AbstractVector{Int},
    ) where {T}
    I = size(Y, 1)
    n = size(Y, 2)
    n′ = n - (d - 1) * τ
    n′ > 0 || throw(
        ArgumentError(
            "Need n > (d-1)τ = $((d - 1) * τ) input columns, got $n"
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

    offset = n - n′    # column offset for pass-through rows
    out_row = 1
    vi = 1
    @inbounds for i in 1:I
        if vi ≤ length(delay) && delay[vi] == i
            for j in 1:d
                col_start = (j - 1) * τ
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

Single-column delay embedding for the hot path. `Y_window` must be `I × ((d-1)τ + 1)`;
`z` is a length-`delay_rows(I, delay, d)` vector containing the delay-embedded column
*for the most recent timestep*.
"""
function delay_embed_step!(
        z::AbstractVector{T},
        Y_window::AbstractMatrix,
        d::Int, τ::Int, delay::AbstractVector{Int},
    ) where {T}
    I = size(Y_window, 1)
    w = (d - 1) * τ + 1
    size(Y_window, 2) == w || throw(
        DimensionMismatch(
            "Y_window has $(size(Y_window, 2)) columns, expected $w"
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
            for j in 1:d
                z[out_row] = Y_window[i, (j - 1) * τ + 1]
                out_row += 1
            end
            vi += 1
        else
            z[out_row] = Y_window[i, w]    # latest value
            out_row += 1
        end
    end
    return z
end


## DelayReducer apply ##

"""
    apply_delay_reducer!(Z_out, dr, Z_in, d, dim_data_total)

Apply per-variable reduction to the delay-embedded matrix `Z_in`. Each `d`-row block
that belongs to a row in `dr.delay` is reduced via the corresponding reducer; rows
for variables outside `dr.delay` pass through unchanged.

Layout (rows of `Z_in`):
  [var₁'s d rows] [pass-through rows] [var₂'s d rows] …

Layout (rows of `Z_out`):
  [var₁'s outdim₁ rows] [pass-through rows] [var₂'s outdim₂ rows] …
"""
function apply_delay_reducer!(
        Z_out::AbstractMatrix{T},
        dr::DelayReducer{T, R},
        Z_in::AbstractMatrix,
        d::Int,
        dim_data_total::Int,
    ) where {T, R}
    in_row = 1
    out_row = 1
    vi = 1
    @inbounds for i in 1:dim_data_total
        if vi ≤ length(dr.delay) && dr.delay[vi] == i
            d_block = view(Z_in, in_row:(in_row + d - 1), :)
            outdim_k = dr.outdims[vi]
            reduced = MultivariateStats.predict(dr.reducers[vi], d_block)
            copyto!(view(Z_out, out_row:(out_row + outdim_k - 1), :), reduced)
            in_row += d
            out_row += outdim_k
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

# NoStage: no reduction — Z_in already has the right shape and is the desired output
function apply_delay_reducer!(
        Z_out::AbstractMatrix, ::NoStage, Z_in::AbstractMatrix, ::Int, ::Int,
    )
    return Z_out === Z_in ? Z_out : copyto!(Z_out, Z_in)
end

# Single-column variants for predict_step!
function apply_delay_reducer_step!(
        z_out::AbstractVector{T},
        dr::DelayReducer{T, R},
        z_in::AbstractVector,
        d::Int,
        dim_data_total::Int,
    ) where {T, R}
    in_row = 1
    out_row = 1
    vi = 1
    @inbounds for i in 1:dim_data_total
        if vi ≤ length(dr.delay) && dr.delay[vi] == i
            block = view(z_in, in_row:(in_row + d - 1))     # length d
            outdim_k = dr.outdims[vi]
            reduced = MultivariateStats.predict(dr.reducers[vi], block)
            copyto!(view(z_out, out_row:(out_row + outdim_k - 1)), reduced)
            in_row += d
            out_row += outdim_k
            vi += 1
        else
            z_out[out_row] = z_in[in_row]
            in_row += 1
            out_row += 1
        end
    end
    return z_out
end

apply_delay_reducer_step!(z_out::AbstractVector, ::NoStage, z_in::AbstractVector, ::Int, ::Int) =
    z_out === z_in ? z_out : copyto!(z_out, z_in)


## PhaseReducer apply ##

function apply_phase_reducer!(
        Z_out::AbstractMatrix{T}, pr::PhaseReducer{T, R}, Z_in::AbstractMatrix,
    ) where {T, R}
    copyto!(Z_out, MultivariateStats.predict(pr.reducer, Z_in))
    return Z_out
end

apply_phase_reducer!(Z_out::AbstractMatrix, ::NoStage, Z_in::AbstractMatrix) =
    Z_out === Z_in ? Z_out : copyto!(Z_out, Z_in)

function apply_phase_reducer_step!(
        z_out::AbstractVector{T}, pr::PhaseReducer{T, R}, z_in::AbstractVector,
    ) where {T, R}
    # Reducer's `predict` accepts a vector for single-point inference (returns vector).
    copyto!(z_out, MultivariateStats.predict(pr.reducer, z_in))
    return z_out
end

apply_phase_reducer_step!(z_out::AbstractVector, ::NoStage, z_in::AbstractVector) =
    z_out === z_in ? z_out : copyto!(z_out, z_in)
