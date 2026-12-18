## LocalMAP: further pairs sampled again near each point ##

# Embedding distance as the reference's `euclid_dist`: squares in `T`, sum and root in
# `Float64`, result rounded to `T`.
@inline function _embedding_dist(Y::Matrix{T}, i::Int, j::Int) where {T}
    s = 0.0
    @inbounds for d in axes(Y, 1)
        s += Float64((Y[d, i] - Y[d, j])^2)
    end
    return T(sqrt(s))
end

"""
    _sample_fp_nearby!(rng, out, n_samples, n, self_idx, reject, Y, threshold) -> out

The reference's `sample_FP_nearby`: fill `out[1:n_samples]` with distinct indices in `1:n`
that are not `self_idx` or in `reject`, and lie within `threshold` of `self_idx` in `Y`. A slot
whose search passes 100 draws gets `0` (keep the old pair). As in the reference, the draw
count is checked only after a draw that is a repeat, in `reject`, or accepted; a draw of
`self_idx` or a far point does not end the search.
"""
function _sample_fp_nearby!(rng, out::AbstractVector{Int}, n_samples::Int, n::Int,
        self_idx::Int, reject, Y::Matrix{T}, threshold::T) where {T}
    @inbounds for s in 1:n_samples
        count = 0
        while true
            j = _randint1(rng, n)
            count += 1
            j == self_idx && continue
            accepted = false
            if !any(k -> out[k] == j, 1:(s - 1)) && !(j in reject)
                _embedding_dist(Y, self_idx, j) > threshold && continue
                accepted = true
            end
            if count > 100
                out[s] = 0
                break
            end
            if accepted
                out[s] = j
                break
            end
        end
    end
    return out
end

"""
    _resample_fp_nearby!(fp, neighbors, Y, threshold, rng) -> fp

The reference's `sample_FP_pair_nearby`: sample each point's further pairs again with
[`_sample_fp_nearby!`](@ref), in place on the `n_FP × n` matrix `fp`.
"""
function _resample_fp_nearby!(fp::Matrix{Int32}, neighbors::Matrix{Int32}, Y::Matrix{T},
        threshold::T, rng) where {T}
    n_FP, n = size(fp)
    cand = Vector{Int}(undef, n_FP)
    @inbounds for i in 1:n
        _sample_fp_nearby!(rng, cand, n_FP, n, i, view(neighbors, :, i), Y, threshold)
        for k in 1:n_FP
            iszero(cand[k]) || (fp[k, i] = Int32(cand[k]))
        end
    end
    return fp
end
