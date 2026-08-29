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

# PaCMAP's own reference implementation folds Adam's bias correction into the learning rate
# — `lr_t = lr·√(1-β2^t)/(1-β1^t)`, `Y -= lr_t·m/(√v+ε)` — which is an algebraic identity, not
# a variant: expand it and it is exactly `Y -= lr·m̂/(√v̂ + ε/√(1-β2^t))`, i.e. textbook
# bias-corrected Adam with one genuine difference from the textbook (and from
# `Optimisers.Adam`'s) form: an effective epsilon of `ε/√(1-β2^t)` instead of a bare `ε`. This
# is not a Numba-specific quirk either — it is Kingma & Ba's own "efficient" ε̂ formulation
# from §2 of the Adam paper (the same one classic `tf.train.AdamOptimizer` used), verified by
# reading the reference's `update_embedding_adam` line by line and re-deriving the algebra
# above independently.
#
# That epsilon placement is the entire algorithmic gap between the reference and
# `Optimisers.Adam` — but its size should not be understated. `ε_eff = ε/√(1-β2^t)` is
# LARGEST exactly when `t` is small (β2^t → 1), so the per-step relative gap is not a flat
# constant: instrumenting a real 450-iteration run against the *same* gradient sequence with
# both ε placements shows a relative step-to-step difference of up to ~2e-3 during Adam's
# bias-correction warm-up (t≲10), decaying to the ~1e-6-and-below range only once t≳50-100.
# A full closed-loop comparison (same pair graph fed to both optimizers, isolating this from
# every other divergence source) across several real datasets lands the two final embeddings
# anywhere from ~1e-6 to over 40% apart in Procrustes-aligned relative RMS, depending on the
# dataset — not a narrow, predictable band. This is NOT well-described as "ULP noise amplified
# by chaos": perturbing only the *initial* embedding by a relative 1e-10 (already ~1e6× larger
# than a BLAS-level ULP difference) on datasets that gave >40% divergence under the ε-swap
# left the final embedding changed by only ~1e-9 to 1e-13 — i.e. that same 450-iteration
# optimization does NOT amplify a comparably-small perturbation the way the "chaotic
# amplification" framing would predict. The real explanation is simpler and less reassuring:
# the ε-placement difference is a genuine, non-infinitesimal (~0.1-0.2%) perturbation to the
# trajectory within the first several iterations, and PaCMAP's loss is non-convex with
# multiple attractors — so on some datasets the two optimizers' early trajectories diverge
# toward different final configurations, and on others they don't. Chasing bit-exact
# reproduction of the reference's Numba-compiled floating-point promotion pattern (down to
# which specific binary-exponentiation algorithm it uses for β^t) is still not worth the
# engineering cost given `Optimisers.Adam` is a correct, standard implementation of the
# published algorithm — but "how far apart the two optimizers can end up" should be treated
# as dataset-dependent and potentially large, not bounded by a small fixed percentage.
# `PaCMAPs` uses `Optimisers.jl`'s standard `Adam` — a well-maintained, lightweight,
# dependency-light package that fits this exact "manual gradient, manual update loop" pattern
# (no autodiff machinery, no NN-specific baggage) — as its one and only Adam implementation,
# for both the reference-comparable path and ordinary use. `β1/β2/ε` are passed through
# unchanged (`0.9, 0.999, 1e-7` all match PaCMAP's own constants).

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
