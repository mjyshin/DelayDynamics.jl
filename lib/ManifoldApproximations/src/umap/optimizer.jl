## Per-edge SGD ##

# One negative sample: a 1-based vertex in `1:n`. `j` is the head vertex; the default ignores
# it. Test seam: the umap-learn parity tests add a method with per-vertex `tau_rand` states.
_negative_sample(rng::AbstractRNG, ::Integer, n::Integer) = rand(rng, 1:n)

# Called once before the first epoch with the start layout; the default does nothing. Test
# seam: the parity tests seed umap-learn's per-vertex states from `head_emb[1, :]` here.
_start_negative_sampling!(::AbstractRNG, ::AbstractMatrix) = nothing

@inline _clip4(x::Float64) = clamp(x, -4.0, 4.0)

"""
    _optimize_layout!(head_emb, tail_emb, head, tail, n_vertices, epochs_per_sample, a, b,
                      rng, gamma, initial_alpha, negative_sample_rate, n_epochs,
                      move_other) -> head_emb

The reference's `optimize_layout_euclidean`, serial: for each epoch `e = 0, …, n_epochs-1`,
visit the edges in order; an edge due in epoch `e` pulls its head toward its tail (and the
tail toward the head when `move_other`), then pushes the head away from negative samples
drawn from `tail_emb`. Gradient components are clipped to `±4`; the step size decays as
`initial_alpha (1 - e / n_epochs)`. The embeddings are `d × n` (one point per column);
`head_emb === tail_emb` during `fit`. Coefficients are computed in `Float64`, as in the
reference.
"""
function _optimize_layout!(
        head_emb::Matrix{T}, tail_emb::Matrix{T}, head::Vector{Int32}, tail::Vector{Int32},
        n_vertices::Int, epochs_per_sample::Vector{Float64}, a::Float64, b::Float64,
        rng::AbstractRNG, gamma::Float64, initial_alpha::Float64,
        negative_sample_rate::Real, n_epochs::Int, move_other::Bool
) where {T <: AbstractFloat}
    dim = size(head_emb, 1)
    epochs_per_negative = epochs_per_sample ./ negative_sample_rate
    next_negative = copy(epochs_per_negative)
    next_sample = copy(epochs_per_sample)
    alpha = initial_alpha
    _start_negative_sampling!(rng, head_emb)
    @inbounds for e in 0:(n_epochs - 1)
        for i in eachindex(epochs_per_sample)
            next_sample[i] ≤ e || continue
            j, k = Int(head[i]), Int(tail[i])
            d2 = _sqdist(head_emb, j, tail_emb, k)
            coeff = if d2 > 0
                -2.0 * a * b * Float64(d2)^(b - 1.0) / (a * Float64(d2)^b + 1.0)
            else
                0.0
            end
            for d in 1:dim
                g = _clip4(coeff * Float64(head_emb[d, j] - tail_emb[d, k]))
                head_emb[d, j] = T(head_emb[d, j] + g * alpha)
                move_other && (tail_emb[d, k] = T(tail_emb[d, k] - g * alpha))
            end
            next_sample[i] += epochs_per_sample[i]

            negative_sample_rate > 0 || continue
            n_neg = trunc(Int, (e - next_negative[i]) / epochs_per_negative[i])
            for _ in 1:n_neg
                k = _negative_sample(rng, j, n_vertices)
                d2 = _sqdist(head_emb, j, tail_emb, k)
                coeff = if d2 > 0
                    2.0 * gamma * b / ((0.001 + Float64(d2)) * (a * Float64(d2)^b + 1.0))
                elseif j == k
                    continue
                else
                    0.0
                end
                coeff > 0 || continue
                for d in 1:dim
                    g = _clip4(coeff * Float64(head_emb[d, j] - tail_emb[d, k]))
                    head_emb[d, j] = T(head_emb[d, j] + g * alpha)
                end
            end
            next_negative[i] += n_neg * epochs_per_negative[i]
        end
        alpha = initial_alpha * (1.0 - e / n_epochs)
    end
    return head_emb
end

@inline function _sqdist(A::Matrix{T}, i::Int, B::Matrix{T}, j::Int) where {T}
    s = zero(T)
    @inbounds for d in axes(A, 1)
        δ = A[d, i] - B[d, j]
        s += δ * δ
    end
    return s
end
