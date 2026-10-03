## Three-phase weight schedule ##

"""
    _phase_weights(itr, num_iters) -> (w_NB, w_MN, w_FP)::NTuple{3,Float32}

The reference's `find_weight` for 0-based `itr`. Phase 1 ramps `w_MN` from 1000 toward 3 but
ends at 12.97 for 100 iterations, not 3; see test_pacmap_optimizer_parity.jl
"_phase_weights matches find_weight".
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
    _adam_step!(Y, grad, state, t) -> state

One in-place Adam step on `Y` given `grad` (same shape) at 1-based step `t`, returning the
updated optimizer state (rebind the caller's `state` to it).

Sets `ε̂ = ε/√(1-β2^t)` before the step: Kingma & Ba's (2015, §2) "efficient version" of Adam,
which the reference's `update_embedding_adam` uses. `Optimisers.Adam` adds a bare `ε`, which
moves the trajectory by up to ~2% against the reference snapshots.
"""
function _adam_step!(Y::Matrix{T}, grad::Matrix{T}, state, t::Int) where {T <:
                                                                          AbstractFloat}
    Optimisers.adjust!(state; epsilon = T(1e-7) / sqrt(1 - T(0.999)^t))
    state, Y = Optimisers.update!(state, Y, grad)
    return state
end
