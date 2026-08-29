## Loss + gradient kernel ##

# Every arithmetic promotion below mirrors the reference package's actual Numba-compiled
# `pacmap_grad` exactly, not just "compute in Float64" — get this wrong and the gradient
# will not be bit-exact even though the *formulas* are right. Verified empirically against
# the installed reference (byte-for-byte comparison of `pacmap_grad`'s own output; see
# test_pacmap_optimizer_parity.jl), because Numba's promotion rules turned out to have one
# more subtlety than reading the type-inference rules alone would suggest:
#
#   - `y_ij[d] = Y[i,d] - Y[j,d]` is `T`-typed (Float32 - Float32 -> Float32 in the
#     reference), matching a plain `Y[d,i] - Y[d,j]` here.
#   - `y_ij[d] ** 2` — despite the general rule that `float32 ** int` promotes to Float64
#     elsewhere in this kernel (e.g. `(10.+d_ij)**2` where `d_ij` is already Float64) — stays
#     in `T` for this *specific* literal exponent 2: Numba (like Julia's `literal_pow`
#     optimization for `x^2`) special-cases a compile-time-constant integer power of 2 as a
#     same-type squaring, not a promoting `pow`. So `d_ij += y_ij[d]**2` squares in Float32
#     *first*, then widens on the add into the Float64 `d_ij` accumulator — the opposite
#     order from what an unverified reading of "float32**int promotes" would suggest. Write
#     this as `d_ij += Float64(y_ij[d]^2)` (square in `T`, then widen), never
#     `d_ij += Float64(y_ij[d])^2` (widen, then square in Float64) — the two differ by up to
#     1 ULP in `d_ij`, which reliably shows up as the last bit of `grad` after 450 iterations
#     of compounding.
#   - `d_ij` itself, and every per-pair coefficient derived from it (`w1`/`w`), are Float64.
#   - `grad`'s accumulation rounds back to `T` on **every single** `+=`/`-=` — not once at
#     the end of a Float64 running sum.

"""
    _pacmap_grad!(grad, loss, Y, pairs, w_NB, w_MN, w_FP, backend=SerialBackend()) -> nothing

Accumulate PaCMAP's loss and gradient at the embedding `Y` (`n_components × n`) into `grad`
(same shape, overwritten) and `loss` (a length-3 `Float64` vector, overwritten: `[NB, MN,
FP]` components — **always Float64 regardless of `eltype(Y)`**, a deliberate improvement over
the reference's own `Float32` loss accumulator, which silently loses precision at large `n`;
the loss is diagnostic-only and never feeds the gradient, so this costs nothing).

For a pair `(i,j)` with `Δ = Y[:,i] - Y[:,j]` and `d = 1 + ‖Δ‖²`:

    LossNB = w_NB · d/(10+d),    LossMN = w_MN · d/(10000+d),    LossFP = w_FP / (1+d)

NB and MN are attractive (`grad[:,i] += c·Δ; grad[:,j] -= c·Δ`); FP is repulsive — its
coefficient's sign is genuinely negative (`d/dd[1/(1+d)] < 0`), so the code flips which side
gets `+=` instead of negating the coefficient (`grad[:,i] -= c·Δ; grad[:,j] += c·Δ`). This
flip is the correct calculus for a repulsive term, not a transcription error to "fix."

`SerialBackend()` (the only implemented [`GradientBackend`](@ref)) visits `pairs.neighbors` then
`pairs.mn` then `pairs.fp`, column `i` ascending then row `r` ascending within each — the
reference package's own pair order, which is what makes this reproducible bit-for-bit against
it given identical `Y`/`pairs`/weights.
"""
function _pacmap_grad!(
        grad::Matrix{T}, loss::Vector{Float64}, Y::Matrix{T}, pairs::PaCMAPPairs,
        w_NB::T, w_MN::T, w_FP::T, ::SerialBackend = SerialBackend()
) where {T <: AbstractFloat}
    dim, n = size(Y)
    size(grad) == (dim, n) || throw(DimensionMismatch("grad must be $(dim)×$(n)"))
    length(loss) == 3 || throw(DimensionMismatch("loss must have length 3"))
    n == pairs.n || throw(DimensionMismatch("Y has $n points but pairs.n = $(pairs.n)"))

    fill!(grad, zero(T))
    fill!(loss, 0.0)
    y_ij = Vector{T}(undef, dim)
    w_NB64, w_MN64, w_FP64 = Float64(w_NB), Float64(w_MN), Float64(w_FP)

    # Neighbor pairs — attractive, denominator 10.
    @inbounds for i in 1:n, r in axes(pairs.neighbors, 1)

        j = Int(pairs.neighbors[r, i])
        d_ij = 1.0
        for d in 1:dim
            y_ij[d] = Y[d, i] - Y[d, j]
            d_ij += Float64(y_ij[d]^2)
        end
        loss[1] += w_NB64 * (d_ij / (10.0 + d_ij))
        c = w_NB64 * (20.0 / (10.0 + d_ij)^2)
        for d in 1:dim
            grad[d, i] = T(Float64(grad[d, i]) + c * Float64(y_ij[d]))
            grad[d, j] = T(Float64(grad[d, j]) - c * Float64(y_ij[d]))
        end
    end

    # Mid-near pairs — attractive, denominator 10000.
    @inbounds for i in 1:n, r in axes(pairs.mn, 1)

        j = Int(pairs.mn[r, i])
        d_ij = 1.0
        for d in 1:dim
            y_ij[d] = Y[d, i] - Y[d, j]
            d_ij += Float64(y_ij[d]^2)
        end
        loss[2] += w_MN64 * (d_ij / (10000.0 + d_ij))
        c = w_MN64 * (20000.0 / (10000.0 + d_ij)^2)
        for d in 1:dim
            grad[d, i] = T(Float64(grad[d, i]) + c * Float64(y_ij[d]))
            grad[d, j] = T(Float64(grad[d, j]) - c * Float64(y_ij[d]))
        end
    end

    # Further pairs — repulsive (sign pattern flipped vs. the two loops above; see docstring).
    @inbounds for i in 1:n, r in axes(pairs.fp, 1)

        j = Int(pairs.fp[r, i])
        d_ij = 1.0
        for d in 1:dim
            y_ij[d] = Y[d, i] - Y[d, j]
            d_ij += Float64(y_ij[d]^2)
        end
        loss[3] += w_FP64 * (1.0 / (1.0 + d_ij))
        c = w_FP64 * (2.0 / (1.0 + d_ij)^2)
        for d in 1:dim
            grad[d, i] = T(Float64(grad[d, i]) - c * Float64(y_ij[d]))
            grad[d, j] = T(Float64(grad[d, j]) + c * Float64(y_ij[d]))
        end
    end

    return nothing
end

"""
    _pacmap_grad_transform!(grad_new, loss, Y_new, Y_train, neighbors_new, w_NB) -> nothing

Neighbor-only gradient for [`predict`](@ref)`(m, X_new)`'s out-of-sample optimization:
`Y_train` (`n_components × n_train`) is **frozen** (read-only, never written), `Y_new`
(`n_components × n_new`) is what's being optimized, and `neighbors_new` (`k × n_new`) holds
each new point's `k` nearest **training**-point indices (into `Y_train`) — no mid-near or
further pairs, matching the reference package's own `transform` (see [`predict`](@ref)'s
docstring).

This is the same math as [`_pacmap_grad!`](@ref)'s neighbor-pair branch specialized to a
frozen reference set, **not** an approximation of it: calling the general kernel on
`hcat(Y_train, Y_new)` with `n_train` self-loop pairs appended (one per training column, so
every column has a pairs-array entry) computes the identical `grad_new` values here, because
(a) a self-loop's `Δ = Y[:,i] - Y[:,i] = 0` contributes exactly zero to every training
column's own gradient slot, and (b) the general kernel's writes *into* the training columns'
gradient (the `j`-side of each neighbor pair) are moot either way, since the caller
immediately zeros them before the Adam step. What the self-loop formulation actually costs is
an O(n_train·k) sweep every iteration that only ever produces zeros — this function skips
that sweep entirely, so predicting `n_new` points costs `O(n_new·k)` per iteration,
independent of training-set size `n_train` (previously the dominant cost: for `n_train ≫
n_new`, predicting even a single point still paid the full training-graph traversal).

`loss` is a length-1 `Float64` vector, overwritten with the total (un-averaged) neighbor
loss — diagnostic-only, matching [`_pacmap_grad!`](@ref)'s loss convention.
"""
function _pacmap_grad_transform!(
        grad_new::Matrix{T}, loss::Vector{Float64}, Y_new::Matrix{T}, Y_train::Matrix{T},
        neighbors_new::Matrix{Int32}, w_NB::T
) where {T <: AbstractFloat}
    dim, n_new = size(Y_new)
    size(grad_new) == (dim, n_new) ||
        throw(DimensionMismatch("grad_new must be $(dim)×$(n_new)"))
    size(Y_train, 1) == dim || throw(DimensionMismatch("Y_train must have $dim rows"))
    size(neighbors_new, 2) == n_new ||
        throw(DimensionMismatch("neighbors_new must have $n_new columns"))
    length(loss) == 1 || throw(DimensionMismatch("loss must have length 1"))

    fill!(grad_new, zero(T))
    y_ij = Vector{T}(undef, dim)
    w_NB64 = Float64(w_NB)
    total_loss = 0.0

    @inbounds for i in 1:n_new, r in axes(neighbors_new, 1)

        j = Int(neighbors_new[r, i])    # index into Y_train — frozen, never written
        d_ij = 1.0
        for d in 1:dim
            y_ij[d] = Y_new[d, i] - Y_train[d, j]
            d_ij += Float64(y_ij[d]^2)
        end
        total_loss += w_NB64 * (d_ij / (10.0 + d_ij))
        c = w_NB64 * (20.0 / (10.0 + d_ij)^2)
        for d in 1:dim
            grad_new[d, i] = T(Float64(grad_new[d, i]) + c * Float64(y_ij[d]))
        end
    end

    loss[1] = total_loss
    return nothing
end
