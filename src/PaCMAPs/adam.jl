## Three-phase weight schedule ##

"""
    _phase_weights(itr, num_iters) -> (w_NB, w_MN, w_FP)::NTuple{3,Float32}

The reference package's `find_weight`, with `itr` **0-indexed** (`0:total_iters-1`) exactly
as the reference uses it — do not shift it to 1-indexed before calling this.

`num_iters = (phase_1_iters, phase_2_iters, phase_3_iters)`. Phase 1 (`itr < phase_1_iters`)
ramps `w_MN` from `1000` toward (but never reaching) `3`: `t = itr/phase_1_iters` ranges over
`0, 1/phase_1_iters, …, (phase_1_iters-1)/phase_1_iters` — **`t` never equals 1**, so `w_MN`
at the *last* phase-1 iteration is `1000·(1/phase_1_iters) + 3·(1 - 1/phase_1_iters)`, not
`3`. At the default `phase_1_iters=100` that's `12.97`, not `3.0` — do not "simplify" this to
a `range(1000, 3; length=phase_1_iters)`, which silently gives the wrong endpoint. `w_NB=2,
w_FP=1` throughout phase 1. Phase 2: `w_NB=w_MN=3, w_FP=1`. Phase 3 (and beyond):
`w_MN=0, w_NB=w_FP=1`.

Verified bit-exact against the reference `pacmap_grad`'s own weight inputs (dumped at each
phase's start) — see `test_pacmap_optimizer_parity.jl`.
"""
function _phase_weights(itr::Int, num_iters::NTuple{3, Int})
    phase1, phase2, _ = num_iters
    if itr < phase1
        t = itr / phase1    # Float64 true division
        w_MN = (1.0 - t) * 1000.0 + t * 3.0
        w_NB = 2.0
        w_FP = 1.0
    elseif itr < phase1 + phase2
        w_MN = 3.0
        w_NB = 3.0
        w_FP = 1.0
    else
        w_MN = 0.0
        w_NB = 1.0
        w_FP = 1.0
    end
    return (Float32(w_NB), Float32(w_MN), Float32(w_FP))
end

## Adam ##

# PaCMAP's own reference implementation uses a hand-rolled Adam variant (bias correction
# folded into the learning rate, eps outside the sqrt) that, after direct comparison against
# the installed reference package, differs from textbook Adam by a small but real amount
# (~4% final-embedding difference in an isolated measurement) — but chasing bit-exact
# reproduction of its Numba-compiled floating-point promotion pattern (down to which specific
# binary-exponentiation algorithm it uses for β^t) is not worth the engineering cost this package
# is willing to pay. `PaCMAPs` uses `Optimisers.jl`'s standard `Adam` — a well-maintained,
# lightweight, dependency-light package that fits this exact "manual gradient, manual update
# loop" pattern (no autodiff machinery, no NN-specific baggage) — as its one and only Adam
# implementation, for both the reference-comparable path and ordinary use. `β1/β2/ε` are
# passed through unchanged (`0.9, 0.999, 1e-7` all match PaCMAP's own constants); only the
# exact arithmetic differs from the reference in ways too small to be visible in the
# resulting embedding at the tolerances this package's tests actually assert (see
# `test_pacmap_optimizer_parity.jl`).

"""
    _adam_state(Y::Matrix{T}, lr) -> Optimisers state

Set up an `Optimisers.Adam(lr, (0.9, 0.999), 1e-7)` state tree for `Y`, matching PaCMAP's
`β1`/`β2`/`ε` constants.
"""
function _adam_state(Y::Matrix{T}, lr::T) where {T <: AbstractFloat}
    Optimisers.setup(
        Optimisers.Adam(lr, (T(0.9), T(0.999)), T(1e-7)), Y
    )
end

"""
    _adam_step!(Y, grad, state) -> state

One in-place Adam step on `Y` given `grad` (same shape), returning the updated optimizer
state (`Optimisers.jl`'s API is state-returning, not purely mutating — rebind the caller's
`state` to this return value each call).
"""
function _adam_step!(Y::Matrix{T}, grad::Matrix{T}, state) where {T <: AbstractFloat}
    state, Y = Optimisers.update!(state, Y, grad)
    return state
end
