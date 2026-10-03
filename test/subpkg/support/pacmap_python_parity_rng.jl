# Test-only bit-exact port of NumPy's legacy MT19937, and per-slot reseeding wrappers that
# drive the shipped PaCMAPs samplers as the reference's `random_state=` path does.
# Included by two test files in one scope; the guard makes the second `include` a no-op.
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

    ## Reference per-slot reseeding ##

    # Seeds follow the reference's `sample_MN_pair_deterministic` (`random_state + i*n_MN + j`)
    # and `sample_FP_pair_deterministic` (`random_state + i`), 0-based; MN slot (1,1) and FP
    # slot 1 share a seed there too. `length(reject)` is the MN slot's `j` (earlier picks).
    struct NumpyReseedMN
        seed::Int
        n_MN::Int
    end

    struct NumpyReseedFP
        seed::Int
    end

    function DelayDynamics.PaCMAPs._reject_sample!(
            r::NumpyReseedMN, out::AbstractVector{Int}, n_samples::Int, n::Int,
            self_idx::Int, reject
    )
        rng = NumpyLegacyMT19937(r.seed + (self_idx - 1) * r.n_MN + length(reject))
        return DelayDynamics.PaCMAPs._reject_sample!(
            rng, out, n_samples, n, self_idx, reject)
    end

    function DelayDynamics.PaCMAPs._reject_sample!(
            r::NumpyReseedFP, out::AbstractVector{Int}, n_samples::Int, n::Int,
            self_idx::Int, reject
    )
        rng = NumpyLegacyMT19937(r.seed + (self_idx - 1))
        return DelayDynamics.PaCMAPs._reject_sample!(
            rng, out, n_samples, n, self_idx, reject)
    end
end    # if !@isdefined(NumpyLegacyMT19937)
