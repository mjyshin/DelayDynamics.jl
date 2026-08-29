# Test-only: bit-exact NumPy-legacy MT19937 port + the reference PaCMAP package's own
# per-slot-reseed mid-near/further-point samplers.
#
# This file used to live in `src/PaCMAPs/` (as `rng.jl` and part of `pairs.jl`), reachable
# from ordinary use via `fit(PaCMAP, ...; random_state=...)`. It was moved here, and that
# kwarg removed from the public API entirely, once the following became true simultaneously:
#   (1) the samplers below were confirmed bit-exact against the installed reference package
#       (`pacmap==0.9.1`)'s own dumped pair graphs — see the "bit-exact against the Python
#       fixtures" testset in `test_pacmap_pairs_parity.jl`, which nothing exercised before
#       this move — so the port's only real justification is now an asserted, not merely
#       plausible, fact; and
#   (2) `random_state=`'s documented promise ("reproduce a specific Python run exactly") was
#       never actually achievable: the reference's k-NN backend (approximate, FAISS-HNSW),
#       SVD (randomized `TruncatedSVD`), and Adam epsilon placement all differ from this
#       package's own choices independently of pair sampling, so matching *only* the pair
#       graph was always a narrower, easily-misread claim than the kwarg's name suggested.
# Nothing in `src/PaCMAPs/` depends on this file. `_sample_mn_pairs`/`_sample_fp_pairs` (the
# shipped samplers) are generic over any `rng::AbstractRNG`, validated instead by matching
# output *distributions* against the exact combinatorial laws they should follow (see
# `test_pacmap_pairs_parity.jl`'s and the mathematical-fidelity review's own distributional
# checks) — a strictly more general validation than reproducing one specific draw sequence,
# even though it doesn't happen to settle "did we get the reference's own uniqueness rule
# right on the nose" as crisply as a bit-exact fixture match does. This file exists to keep
# that sharper check available without paying for it in the shipped package.
#
# Both `test_pacmap_rng_parity.jl` and `test_pacmap_pairs_parity.jl` `include` this file, and
# `runtests.jl` runs both in the same top-level scope — the guard below makes the second
# `include` a no-op instead of a "redefinition of constant" error.
if !@isdefined(NumpyLegacyMT19937)

    ## NumPy-legacy MT19937 ##

    # Constants for the standard MT19937 generator. These are the reference algorithm's own
    # constants (Matsumoto & Nishimura 1998), unrelated to PaCMAP itself.
    const _MT_N = 624
    const _MT_M = 397
    const _MT_MATRIX_A = 0x9908b0df
    const _MT_UPPER_MASK = 0x80000000
    const _MT_LOWER_MASK = 0x7fffffff

    """
        NumpyLegacyMT19937(seed) -> NumpyLegacyMT19937

    Bit-exact port of NumPy's legacy `RandomState`'s Mersenne Twister (MT19937).

    Test-only — validates [`DelayDynamics.PaCMAPs`](@ref)'s pair-sampling logic against the
    reference Python package. **Not a general-purpose RNG**: MT19937 is not a modern generator,
    and the reseed-per-pair scheme this type exists to replicate is a Python-internal
    reproducibility workaround, not something ordinary sampling benefits from — `PaCMAPs`' own
    `rng=<any AbstractRNG>` is the real, shipped mechanism.

    Julia's own `Random.MersenneTwister` is a different generator (dSFMT-19937) and does not
    produce this stream — this type is a from-scratch, self-contained implementation.

    # Algorithm
    Seeding is the standard MT19937 `init_genrand` recurrence (Julia's `RandomState.seed(int)`
    does **not** use the array/key-digest `init_by_array` path — that path fires only for
    non-scalar or out-of-range seeds). Word generation is the standard twist-and-temper. Bounded
    draws (`randint`) use masked rejection: build the smallest `2^k-1` mask covering the range,
    draw-and-mask, and reject-and-redraw until the masked value fits. Numba's `@njit`-mode
    `np.random.seed`/`np.random.randint` implement exactly this algorithm (confirmed by reading
    `numba/_random.c` and `numba/cpython/randomimpl.py`, both carrying explicit "match np.random"
    comments), and this port's output was checked against live `numpy.random.RandomState` output
    across dozens of `(seed, bound)` combinations at long draw counts — see
    `test_pacmap_rng_parity.jl`.

    !!! warning
        `high == 1` is not handled specially. NumPy's `RandomState.randint(1)` draws (and
        discards) one word; Numba's `@njit`-mode `randint(1)` returns `0` without drawing at
        all. The reference PaCMAP package never calls with `high == 1` (its smallest bound is
        `high = n ≥ 6`), so this divergence is asserted against in tests rather than replicated.
    """
    mutable struct NumpyLegacyMT19937
        mt::Vector{UInt32}    # 624 words of state
        idx::Int              # index of the next word to temper and return; N forces a re-twist
    end

    function NumpyLegacyMT19937(seed::Integer)
        r = NumpyLegacyMT19937(Vector{UInt32}(undef, _MT_N), _MT_N)
        _mt_seed!(r, seed)
        return r
    end

    """
        _mt_seed!(r, seed) -> r

    Reseed `r` in place with NumPy's legacy `RandomState.seed(seed)` algorithm (`init_genrand`).

    `seed` is reduced modulo `2^32` before use, matching Numba's `unsigned int` seed parameter
    (NumPy's own `RandomState.seed` raises for a seed outside `[0, 2^32-1]` instead — Numba's
    wraparound is what the reference's own `random_state=`-seeded code path actually goes
    through, since PaCMAP reseeds inside `@njit` code, so wraparound is replicated rather than
    the error).
    """
    function _mt_seed!(r::NumpyLegacyMT19937, seed::Integer)
        s = UInt32(mod(seed, UInt64(2)^32))
        mt = r.mt
        @inbounds for pos in 0:(_MT_N - 1)
            mt[pos + 1] = s
            # `UInt32(...)` on every literal is load-bearing: a bare `Int` literal promotes this
            # expression to `Int64` and silently produces the wrong state for any seed above 2^31.
            s = UInt32(0x6c078965) * (s ⊻ (s >> 30)) + UInt32(pos) + UInt32(1)
        end
        r.idx = _MT_N
        return r
    end

    # One MT19937 twist pass, in place. Standard algorithm; no PaCMAP-specific behavior.
    function _mt_twist!(mt::Vector{UInt32})
        @inbounds for i in 1:_MT_N
            y = (mt[i] & _MT_UPPER_MASK) | (mt[mod1(i + 1, _MT_N)] & _MT_LOWER_MASK)
            next = mt[mod1(i + _MT_M, _MT_N)] ⊻ (y >> 1)
            isodd(y) && (next ⊻= _MT_MATRIX_A)
            mt[i] = next
        end
        return mt
    end

    # Standard MT19937 tempering.
    function _mt_temper(y::UInt32)
        y ⊻= y >> 11
        y ⊻= (y << 7) & 0x9d2c5680
        y ⊻= (y << 15) & 0xefc60000
        y ⊻= y >> 18
        return y
    end

    """
        next_uint32!(r::NumpyLegacyMT19937) -> UInt32

    Draw the next raw 32-bit word from `r`, re-twisting the state every 624 draws.
    """
    function next_uint32!(r::NumpyLegacyMT19937)
        if r.idx >= _MT_N
            _mt_twist!(r.mt)
            r.idx = 0
        end
        r.idx += 1
        @inbounds return _mt_temper(r.mt[r.idx])
    end

    """
        next_double!(r::NumpyLegacyMT19937) -> Float64

    Draw the next value in `[0, 1)`, matching `numpy.random.RandomState.random_sample`.

    Consumes two 32-bit words: `((a >> 5) * 2^26 + (b >> 6)) / 2^53`, NumPy's own construction
    for a 53-bit-mantissa double from two MT19937 words.
    """
    function next_double!(r::NumpyLegacyMT19937)
        a = next_uint32!(r) >> 5
        b = next_uint32!(r) >> 6
        return (Float64(a) * 67108864.0 + Float64(b)) / 9.007199254740992e15
    end

    """
        next_bounded!(r::NumpyLegacyMT19937, high::Integer) -> Int

    Draw a uniform integer in `[0, high)`, matching `numpy.random.RandomState.randint(high)`.

    Masked rejection: build the smallest `2^k - 1 ≥ high - 1` bitmask, draw a word, mask its low
    bits (not shift off its high bits — masking the low bits is what NumPy and Numba both do,
    and is the detail a naive port most often gets backwards), and reject-and-redraw until the
    masked value is `≤ high - 1`.

    `high` must be `≥ 2` — see the `high == 1` warning on [`NumpyLegacyMT19937`](@ref).
    """
    function next_bounded!(r::NumpyLegacyMT19937, high::Integer)
        high ≥ 2 || throw(ArgumentError(
            "next_bounded! requires high ≥ 2 (got $high); PaCMAP's own sampler never calls " *
            "with high == 1, where NumPy and Numba diverge — see NumpyLegacyMT19937's docstring."
        ))
        rng = UInt32(high - 1)
        mask = rng
        mask |= mask >> 1
        mask |= mask >> 2
        mask |= mask >> 4
        mask |= mask >> 8
        mask |= mask >> 16
        while true
            v = next_uint32!(r) & mask
            v ≤ rng && return Int(v)
        end
    end

    # Extends `DelayDynamics.PaCMAPs`' own (unexported) RNG dispatch seam — see that function's
    # docstring in `src/PaCMAPs/pairs.jl` — with the one method that no longer lives in `src/`.
    function DelayDynamics.PaCMAPs._randint1(r::NumpyLegacyMT19937, n::Integer)
        next_bounded!(r, n) + 1
    end

    ## The reference's own deterministic mid-near / further-point samplers ##

    # The reference's deterministic pair samplers reseed a fresh MT19937 per (i,j) [MN] or per i
    # [FP] slot.
    #
    # The two offset formulas below (`random_state + (i-1)*n_MN + (m-1)` for MN,
    # `random_state + (i-1)` for FP) overlap: e.g. MN slot (i=1,m=1) and FP slot i=1 reseed from
    # the identical value `random_state`, so those two draws start from bit-identical MT19937
    # state despite sampling logically unrelated things. This looks like a bug and is not one —
    # it is inherited verbatim from the reference's own per-call-site reseed scheme, which these
    # functions exist purely to reproduce bit-for-bit (confirmed: 1500/1500 exact against
    # `pacmap_pair_mn_ref.csv`, 6000/6000 against `pacmap_pair_fp_ref.csv` — see
    # `test_pacmap_pairs_parity.jl`). Renumbering the offsets to make the two streams disjoint
    # would look tidier, but would draw a *different* sequence than the reference does at every
    # slot past the first, defeating these functions' only reason to exist.

    """
        _sample_mn_pairs_deterministic(X, n_MN, random_state) -> Matrix{Int32}

    The reference package's own mid-near sampling algorithm — same 6-candidates/drop-closest/
    take-new-closest logic as `DelayDynamics.PaCMAPs`' shipped `_sample_mn_pairs`, but reseeding
    a fresh [`NumpyLegacyMT19937`](@ref) per `(i,m)` slot instead of threading one RNG through
    the whole loop, matching the reference's own reseed pattern bit-for-bit.
    """
    function _sample_mn_pairs_deterministic(X::AbstractMatrix{T}, n_MN::Int, random_state::Int) where {T}
        n = size(X, 2)
        out = Matrix{Int32}(undef, n_MN, n)
        cand = Vector{Int}(undef, 6)
        d = Vector{Float64}(undef, 6)
        reject = Int[]
        @inbounds for i in 1:n
            empty!(reject)
            for m in 1:n_MN
                rng = NumpyLegacyMT19937(random_state + (i - 1) * n_MN + (m - 1))
                DelayDynamics.PaCMAPs._reject_sample!(rng, cand, 6, n, i, reject)
                for t in 1:6
                    d[t] = 0.0
                    for dd in axes(X, 1)
                        d[t] += Float64(X[dd, i] - X[dd, cand[t]])^2
                    end
                    d[t] = sqrt(d[t])
                end
                closest = argmin(d)
                deleteat!(d, closest)
                popped = cand[closest]
                deleteat!(cand, closest)
                picked = cand[argmin(d)]
                out[m, i] = Int32(picked)
                push!(reject, picked)
                insert!(cand, closest, popped)
                insert!(d, closest, 0.0)
            end
        end
        return out
    end

    """
        _sample_fp_pairs_deterministic(neighbors, n_FP, random_state) -> Matrix{Int32}

    The reference package's own further-point sampling algorithm — same rejection-sampling logic
    as `DelayDynamics.PaCMAPs`' shipped `_sample_fp_pairs`, but reseeding a fresh
    [`NumpyLegacyMT19937`](@ref) per point `i` instead of threading one RNG through the whole
    loop, matching the reference's own reseed pattern bit-for-bit.
    """
    function _sample_fp_pairs_deterministic(neighbors::Matrix{Int32}, n_FP::Int, random_state::Int)
        n = size(neighbors, 2)
        out = Matrix{Int32}(undef, n_FP, n)
        cand = Vector{Int}(undef, n_FP)
        @inbounds for i in 1:n
            rng = NumpyLegacyMT19937(random_state + (i - 1))
            reject = view(neighbors, :, i)
            DelayDynamics.PaCMAPs._reject_sample!(rng, cand, n_FP, n, i, reject)
            out[:, i] .= Int32.(cand)
        end
        return out
    end
end    # if !@isdefined(NumpyLegacyMT19937)
