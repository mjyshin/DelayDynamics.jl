## Loss + gradient kernel ##

# Float promotions mirror the reference's Numba `pacmap_grad`: `y_ij` and `y_ij^2` in `T`,
# then widen into the Float64 `d_ij`; `grad` rounds back to `T` on every update. Bit-exact
# parity depends on this order; see test_optimizer_parity.jl "_pacmap_grad! at Y0".

"""
    _pacmap_grad!(grad, loss, Y, pairs, w_NB, w_MN, w_FP;
                  nn_coef=nothing) -> nothing

Overwrite `grad` with PaCMAP's gradient at `Y` (`n_components × n`), and `loss` with its
`[NB, MN, FP]` components (`Float64` for any `T`; diagnostic only).

For a pair `(i,j)` with `Δ = Y[:,i] - Y[:,j]` and `d = 1 + ‖Δ‖²`:

    LossNB = w_NB · d/(10+d),    LossMN = w_MN · d/(10000+d),    LossFP = w_FP / (1+d)

It visits neighbor, then mid-near, then further pairs, in the reference's
pair order.

With `nn_coef = c` (LocalMAP's last phase), the neighbor-pair gradient is scaled by `c/√d`,
as the reference's `pacmap_grad_nearby_recip_sqrt`; the loss is unchanged.
"""
function _pacmap_grad!(
        grad::Matrix{T}, loss::Vector{Float64}, Y::Matrix{T}, pairs::PaCMAPPairs,
        w_NB::T, w_MN::T, w_FP::T;
        nn_coef::Union{Nothing, T} = nothing
) where {T <: AbstractFloat}
    dim, n = size(Y)
    size(grad) == (dim, n) || throw(DimensionMismatch("grad must be $(dim)×$(n)"))
    length(loss) == 3 || throw(DimensionMismatch("loss must have length 3"))
    n == pairs.n || throw(DimensionMismatch("Y has $n points but pairs.n = $(pairs.n)"))

    fill!(grad, zero(T))
    fill!(loss, 0.0)
    y_ij = Vector{T}(undef, dim)
    w_NB64, w_MN64, w_FP64 = Float64(w_NB), Float64(w_MN), Float64(w_FP)
    nn = isnothing(nn_coef) ? nothing : Float64(nn_coef)

    # Neighbor pairs: attractive, denominator 10
    _pair_terms!(grad, loss, 1, Y, pairs.neighbors, y_ij) do d_ij
        c = w_NB64 * (20.0 / (10.0 + d_ij)^2)
        isnothing(nn) || (c *= nn / sqrt(d_ij))
        (w_NB64 * (d_ij / (10.0 + d_ij)), c)
    end
    # Mid-near pairs: attractive, denominator 10000
    _pair_terms!(grad, loss, 2, Y, pairs.mn, y_ij) do d_ij
        (w_MN64 * (d_ij / (10000.0 + d_ij)), w_MN64 * (20000.0 / (10000.0 + d_ij)^2))
    end
    # Further pairs: repulsive, so the coefficient is negative
    _pair_terms!(grad, loss, 3, Y, pairs.fp, y_ij) do d_ij
        (w_FP64 * (1.0 / (1.0 + d_ij)), -(w_FP64 * (2.0 / (1.0 + d_ij)^2)))
    end
    return nothing
end

# `1 + ‖Y_a[:, i] - Y_b[:, j]‖²` in Float64, with the difference left in `y_ij` (in `T`)
@inline function _pair_sqdist!(y_ij::Vector{T}, Y_a::Matrix{T}, i::Int, Y_b::Matrix{T},
        j::Int) where {T}
    d_ij = 1.0
    @inbounds for d in eachindex(y_ij)
        y_ij[d] = Y_a[d, i] - Y_b[d, j]
        d_ij += Float64(y_ij[d]^2)
    end
    return d_ij
end

# Add the terms of every pair `(i, J[r, i])` of one kind: `term(d_ij)` gives the loss term
# and the gradient coefficient `c`, negative for a repulsive pair. `a + (-c)·y` equals
# `a - c·y` exactly, so one loop serves both signs.
@inline function _pair_terms!(term::F, grad::Matrix{T}, loss::Vector{Float64}, k::Int,
        Y::Matrix{T}, J::AbstractMatrix, y_ij::Vector{T}) where {F, T}
    @inbounds for i in axes(Y, 2), r in axes(J, 1)

        j = Int(J[r, i])
        d_ij = _pair_sqdist!(y_ij, Y, i, Y, j)
        l, c = term(d_ij)
        loss[k] += l
        for d in eachindex(y_ij)
            grad[d, i] = T(Float64(grad[d, i]) + c * Float64(y_ij[d]))
            grad[d, j] = T(Float64(grad[d, j]) - c * Float64(y_ij[d]))
        end
    end
    return nothing
end

"""
    _pacmap_grad_transform!(grad_new, loss, Y_new, Y_train, neighbors_new, w_NB) -> nothing

Neighbor-only gradient for [`predict`](@ref): optimize `Y_new` against the frozen
`Y_train`, with `neighbors_new` (`k × n_new`) indexing into `Y_train`. Equal to
[`_pacmap_grad!`](@ref)'s neighbor term on `hcat(Y_train, Y_new)`, but `O(n_new·k)` per
call. `loss` (length 1) is overwritten with the total neighbor loss.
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

        j = Int(neighbors_new[r, i])    # index into Y_train
        d_ij = _pair_sqdist!(y_ij, Y_new, i, Y_train, j)
        total_loss += w_NB64 * (d_ij / (10.0 + d_ij))
        c = w_NB64 * (20.0 / (10.0 + d_ij)^2)
        for d in 1:dim
            grad_new[d, i] = T(Float64(grad_new[d, i]) + c * Float64(y_ij[d]))
        end
    end

    loss[1] = total_loss
    return nothing
end
