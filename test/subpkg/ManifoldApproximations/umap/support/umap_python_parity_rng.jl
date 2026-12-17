# Test-only port of umap-learn 0.5.12's negative-sample generator (umap/utils.py
# `tau_rand_int`, and the per-vertex seeding in layouts.py `optimize_layout_euclidean`). It
# plugs into the two test seams in src/ManifoldApproximations/umap/optimizer.jl, so the SGD
# can be compared with the reference's trajectory.

using DelayDynamics.ManifoldApproximations
using Random: AbstractRNG

mutable struct TauRandPerVertex <: AbstractRNG
    rng_state::Vector{Int64}       # the reference's 3-element `rng_state`
    states::Matrix{Int64}          # 3 × n, one state per head vertex
end
function TauRandPerVertex(rng_state::AbstractVector{<:Integer})
    TauRandPerVertex(Int64.(rng_state), zeros(Int64, 3, 0))
end

const _M32 = Int64(0xFFFFFFFF)

function _tau_rand_int!(s::AbstractVector{Int64})
    s[1] = (((s[1] & 4294967294) << 12) & _M32) ⊻ ((((s[1] << 13) & _M32) ⊻ s[1]) >> 19)
    s[2] = (((s[2] & 4294967288) << 4) & _M32) ⊻ ((((s[2] << 2) & _M32) ⊻ s[2]) >> 25)
    s[3] = (((s[3] & 4294967280) << 17) & _M32) ⊻ ((((s[3] << 3) & _M32) ⊻ s[3]) >> 11)
    return (s[1] ⊻ s[2] ⊻ s[3]) % Int32    # numba signature "i4(i8[:])": wraps to Int32
end

# rng_state_per_sample = rng_state + head_embedding[:, 0].astype(float64).view(int64)
function ManifoldApproximations._start_negative_sampling!(
        r::TauRandPerVertex, head_emb::AbstractMatrix)
    n = size(head_emb, 2)
    r.states = Matrix{Int64}(undef, 3, n)
    for j in 1:n
        bits = reinterpret(Int64, Float64(head_emb[1, j]))
        r.states[:, j] .= r.rng_state .+ bits
    end
    return nothing
end

# `tau_rand_int(rng_state_per_sample[j]) % n_vertices` (Python modulo), 1-based.
function ManifoldApproximations._negative_sample(r::TauRandPerVertex, j::Integer, n::Integer)
    return mod(Int64(_tau_rand_int!(view(r.states, :, j))), n) + 1
end
