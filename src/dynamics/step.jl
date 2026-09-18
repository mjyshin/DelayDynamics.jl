## Shared step-logic primitives ##
#
# State builders and step functions used by both the SciML path (`sciml.jl`,
# which wraps these as a `DiscreteProblem(f!, u0, tspan, p)`) and the DynSys-style
# `DelayDynamicalSystem` path (`dynsys.jl`):
#   • `u` is a `ComponentArray` of rolling buffers (`Y_buf`, `Z_buf`, …)
#   • `f!(du, u, p, t)` advances those buffers by one timestep
#   • `p::DelayStepParams` carries the dynamics, aggregator, data overlay, and
#     per-trajectory scratch cache + rng (thread-safe — freshly allocated per trajectory)

## Per-trajectory RNG derivation ##
#
# Mirrors the convention `SciMLBase.SDEProblem`/`StochasticDiffEq` use for reproducible
# stochastic solves: a plain `UInt64` seed travels on the problem/params struct
# (`SDEProblem.seed`, here `DelayStepParams.root_seed`), and a stochastic solve
# materializes a **fresh, concretely-typed** RNG from it
# (`StochasticDiffEq` builds `Xorshifts.Xoroshiro128Plus(_seed)`; `DiffEqNoiseProcess`
# guards against handing out a shared/task-local singleton via
# `rng = rng isa Random.TaskLocalRNG ? copy(rng) : rng`).
#
# `_spawn_rng` does the same "seed → fresh instance" step, but as a pure function of
# `(root_seed, index)` rather than a single ambient seed. This sidesteps the
# `TaskLocalRNG`-aliasing hazard entirely — every call always allocates a brand-new
# object, never a reference to a shared/global one — and needs no `Random.default_rng()`
# version-dependent guard, so it works identically on every supported Julia version
# (the package's compat floor is 1.6; `Random.Xoshiro`/`TaskLocalRNG`, and hence
# `StochasticDiffEq`'s own `Xoroshiro128Plus` choice, need 1.7+). `MersenneTwister` is
# used instead of `Xoroshiro128Plus` for the same reason: it needs no extra dependency
# and has been in Base since Julia 1.0.
#
# Being a pure function of `(root_seed, index)` (no shared mutable state) also makes it
# safe to call concurrently for different `index` values — relevant if `EnsembleThreads()`
# is ever exercised for real (see the `EnsembleProblem` `prob_func` in `sciml.jl`).
"""
    _spawn_rng(root_seed::UInt64, index::Integer) -> Random.MersenneTwister

Deterministically derive trajectory `index`'s own independent RNG from a shared
`root_seed`. Pure function of its arguments — safe to call from multiple trajectories
concurrently, unlike reseeding or advancing one shared RNG object.
"""
function _spawn_rng(root_seed::UInt64, index::Integer)
    Random.MersenneTwister(hash((root_seed, index)))
end

## Lag-window indexing ##

"""
    _lag_columns(n, Δt) -> Vector{Int}

Column indices into an `n`-column rolling buffer (last column = "now") at
each time-lag in `Δt`. For lag `Δt[k]`, this is the column `Δt[k]-1` steps
before "now": the `k`-th per-lag GP was trained on pairs
`(z(s), y(s+Δt[k]))`, so rolling forward from "now" needs the buffer column
from `s = now - (Δt[k]-1)`.

Shared by every step function that reads lagged history
(`simple_data_step!`/`extended_data_step!`/`phase_step!`).
"""
_lag_columns(n::Int, Δt::AbstractVector{Int}) = n .- Δt .+ 1

## State builders ##

"""
    build_initial_state(dynamics::Dynamics, Y::AbstractMatrix) -> ComponentArray

Construct the initial flattened state vector for `dynamics` from the observed history
matrix `Y` (ambient rows × time columns). The returned `ComponentArray` exposes:

- `Y_buf::Matrix{T}`  — recent ambient-data window for both encoding and propagation
- `Z_buf::Matrix{T}`  — recent phase window for the propagator

For `PhaseDynamics`, only `Z_buf` is carried plus a single `y_last` vector for
the decoded output.
"""
function build_initial_state(
        dynamics::_NonExtendedDynamics{
            F, Di, P, Do, K}, Y::AbstractMatrix) where {F, Di, P, Do, K}
    size(Y, 1) == Di || throw(
        DimensionMismatch(
        "Y has $(size(Y, 1)) rows, expected indim(enc) = $Di"
    )
    )
    enc = dynamics.embedding.encoder
    Δt_max = maximum(dynamics.propagator.Δt)
    n_y = max(Δt_max, delay_window(enc.d, enc.τ))
    n_z = Δt_max
    n_hist = delay_window(enc.d, enc.τ) - 1 + Δt_max
    size(Y, 2) ≥ n_hist || throw(
        DimensionMismatch(
        "Y has $(size(Y, 2)) time columns, need at least $n_hist"
    )
    )

    Y_buf = Matrix{F}(view(Y, :, (size(Y, 2) - n_y + 1):size(Y, 2)))

    Y_hist = view(Y, :, (size(Y, 2) - n_hist + 1):size(Y, 2))
    Z_buf = Matrix{F}(undef, enc.dim_phase, n_z)
    predict!(Z_buf, enc, Y_hist)

    return ComponentArray(Y_buf = Y_buf, Z_buf = Z_buf)
end

function build_initial_state(dynamics::ExtendedDataDynamics{F, Di, P, Do, K},
        Y::AbstractMatrix) where {F, Di, P, Do, K}
    size(Y, 1) == Di || throw(
        DimensionMismatch(
        "Y has $(size(Y, 1)) rows, expected indim(enc) = $Di"
    )
    )
    enc = dynamics.embedding.encoder
    Δt_max = maximum(dynamics.propagator.Δt)
    n_y = max(Δt_max, delay_window(enc.d, enc.τ))
    n_z = Δt_max
    n_hist = delay_window(enc.d, enc.τ) - 1 + Δt_max
    size(Y, 2) ≥ n_hist || throw(
        DimensionMismatch(
        "Y has $(size(Y, 2)) time columns, need at least $n_hist"
    )
    )

    Y_buf = Matrix{F}(view(Y, :, (size(Y, 2) - n_y + 1):size(Y, 2)))

    Y_hist = view(Y, :, (size(Y, 2) - n_hist + 1):size(Y, 2))
    vars_extend = _vars_extend(dynamics.propagator)
    Dr = length(vars_extend)
    Z_buf = Matrix{F}(undef, Dr + P, n_z)

    # Bottom Dr+1:end rows: phase, via the encoder (Y → Z only, no `extend_phase` awareness).
    predict!(view(Z_buf, (Dr + 1):(Dr + P), :), enc, Y_hist)

    # Top 1:Dr rows: the propagator's own reduced-variable subset (`vars_extend`).
    # Run through the *propagator's own* input transform (not the encoder's):
    # standardized, and `asinh`-warped too if the propagator was fit that way.
    _apply_input_transform!(
        view(Z_buf, 1:Dr, :), dynamics.propagator,
        view(Y_hist, vars_extend, (size(Y_hist, 2) - n_z + 1):size(Y_hist, 2))
    )

    return ComponentArray(Y_buf = Y_buf, Z_buf = Z_buf)
end

function build_initial_state(
        dynamics::PhaseDynamics{F, Di, P, D, K}, Z::AbstractMatrix,
        y0::AbstractVector
) where {F, Di, P, D, K}
    size(Z, 1) == P || throw(
        DimensionMismatch(
        "Z has $(size(Z, 1)) rows, expected phase dim P = $P"
    )
    )
    Δt_max = maximum(dynamics.propagator.Δt)
    size(Z, 2) ≥ Δt_max || throw(
        DimensionMismatch(
        "Z has $(size(Z, 2)) time columns, need at least Δt_max = $Δt_max"
    )
    )

    Z_buf = Matrix{F}(view(Z, :, (size(Z, 2) - Δt_max + 1):size(Z, 2)))
    y_last = Vector{F}(y0)

    return ComponentArray(Z_buf = Z_buf, y_last = y_last)
end

## Step functions ##

"""
    simple_data_step!(du, u, p, t)

In-place discrete-time step for [`DataDynamics`](@ref). Shifts the rolling
`Y_buf`/`Z_buf` left and writes the new `y′` / `z′` to the last column of each.
"""
function simple_data_step!(du, u, p, t)
    prop = p.dynamics.propagator
    enc = p.dynamics.embedding.encoder
    cache = p.cache
    Δt = prop.Δt

    n_y = size(u.Y_buf, 2)
    n_z = size(u.Z_buf, 2)

    # Past Y/Z values at the propagator's time lags (see `_lag_columns`).
    # ColVecs wraps the view without copying — _to_colmajor(ColVecs) returns cv.X.
    j_y = _lag_columns(n_y, Δt)
    j_z = _lag_columns(n_z, Δt)
    Y_past = ColVecs(view(u.Y_buf, :, j_y))
    Z_past = ColVecs(view(u.Z_buf, :, j_z))

    # Sample next data state for the predicted variables.
    y_sss = rand(p.rng, prop(Z_past), Y_past; aggregator = p.aggregator)    # StateSpaceSet{D}
    y_sv = only(y_sss)                                              # SVector{D}

    _shift_write_y!(du, u, p, t, prop.vars, y_sv)

    # Encode new phase column from the last delay_window columns of Y_buf.
    w = delay_window(enc.d, enc.τ)
    Yw = view(du.Y_buf, :, (size(du.Y_buf, 2) - w + 1):size(du.Y_buf, 2))
    predict_step!(cache.z_step, enc, Yw; cache = cache.enc_cache)

    _shift_write_z!(du, u, cache.z_step)

    return du
end

"""
    extended_data_step!(du, u, p, t)

In-place step for `ExtendedDataDynamics`. Same as `simple_data_step!`, but
`Z_buf` carries the `(length(vars_extend) + P)`-dimensional extended phase.
The bottom `P` rows come from the encoder (via `predict_step!`, Y → Z only).
The top rows are the latest raw data column, restricted to the
propagator's own `vars_extend` subset, run through the propagator's own
input transform (`_apply_input_transform!`), not the encoder's.
"""
function extended_data_step!(du, u, p, t)
    prop = p.dynamics.propagator
    enc = p.dynamics.embedding.encoder
    cache = p.cache
    Δt = prop.Δt
    vars_extend = _vars_extend(prop)
    Dr = length(vars_extend)

    n_y = size(u.Y_buf, 2)
    n_z = size(u.Z_buf, 2)

    j_y = _lag_columns(n_y, Δt)
    j_z = _lag_columns(n_z, Δt)
    Y_past = ColVecs(view(u.Y_buf, :, j_y))
    Z_past = ColVecs(view(u.Z_buf, :, j_z))

    y_sss = rand(p.rng, prop(Z_past), Y_past; aggregator = p.aggregator)
    y_sv = only(y_sss)

    _shift_write_y!(du, u, p, t, prop.vars, y_sv)

    w = delay_window(enc.d, enc.τ)
    Yw = view(du.Y_buf, :, (size(du.Y_buf, 2) - w + 1):size(du.Y_buf, 2))
    predict_step!(view(cache.z_step, (Dr + 1):length(cache.z_step)), enc, Yw; cache = cache.enc_cache)
    _apply_input_transform!(view(cache.z_step, 1:Dr), prop, view(Yw, vars_extend, size(Yw, 2)))

    _shift_write_z!(du, u, cache.z_step)

    return du
end

"""
    phase_step!(du, u, p, t)

In-place step for `PhaseDynamics`. Proposes the next phase point via the
phase propagator, and decodes it into (a subset of) the ambient data.

If `p.filter_phase` is `false`, the proposal is committed directly, and
decoding is a decoupled side-computation done only to report `y` (`u`/`du`
carry `Z_buf`+`y_last`). If `true` (the default), the decoded value is
written into `Y_buf` and the re-encoded window is committed instead — the
proposal itself is discarded (`u`/`du` carry `Z_buf`+`Y_buf`, re-encoding
via the shared `_shift_write_y!`/`_shift_write_z!` helpers, as in
`simple_data_step!`). The state shape is fixed, together with
`filter_phase`, at `DynamicalSystem`/`DiscreteProblem` construction time.
"""
function phase_step!(du, u, p, t)
    prop = p.dynamics.propagator
    dec = p.dynamics.decoder
    Δt = prop.Δt

    n_z = size(u.Z_buf, 2)
    j_z = _lag_columns(n_z, Δt)
    Z_past = ColVecs(view(u.Z_buf, :, j_z))

    # Propose the next phase point.
    z_prop = only(rand(p.rng, prop(Z_past); aggregator = p.aggregator))

    # Decode to data.
    y_sv = only(rand(p.rng, dec(z_prop)))

    if p.filter_phase
        enc = p.dynamics.embedding.encoder
        cache = p.cache

        _shift_write_y!(du, u, p, t, dec.vars, y_sv)

        # Re-encode the corrected window into the phase point that gets committed.
        w = delay_window(enc.d, enc.τ)
        Yw = view(du.Y_buf, :, (size(du.Y_buf, 2) - w + 1):size(du.Y_buf, 2))
        predict_step!(cache.z_step, enc, Yw; cache = cache.enc_cache)

        _shift_write_z!(du, u, cache.z_step)
    else
        # No yt overlay here: this branch never touches ambient data (unlike
        # _shift_write_y!'s callers), so there's nothing to rescue a NaN z_prop with.
        _check_informative(z_prop, t, prop.Δt)
        @views du.Z_buf[:, 1:(end - 1)] .= u.Z_buf[:, 2:end]
        du.Z_buf[:, end] .= z_prop
        du.y_last .= y_sv
    end

    return du
end

## Step helpers ##

# If a fixed-value override matrix `yt` is supplied, copy non-NaN entries from
# column `t` into the last column of `Y_buf`. No-op when no override supplied.
_overlay_yt!(::AbstractMatrix, ::Nothing, ::Integer) = nothing

function _overlay_yt!(Y_buf::AbstractMatrix, yt::AbstractMatrix, t::Integer)
    (isempty(yt) || t < 1 || t > size(yt, 2)) && return nothing
    @inbounds for i in axes(Y_buf, 1)
        v = yt[i, t]
        isnan(v) || (Y_buf[i, end] = v)
    end
    return nothing
end

"""
    _check_informative(x, t, Δt, labels = eachindex(x))

Throw `ArgumentError` if any entry of `x` (a step's proposed output row) is `NaN` —
checked after any `yt` overlay has had its chance to supply real data, so a supervised
rollout over a gap isn't aborted by a temporarily-uninformative propagator draw. A
per-entry (not whole-vector) check matters because a non-`Mixture` aggregator degrades
each output dimension independently: one permanently-unrecoverable variable must not be
allowed to ride along as silent `NaN` for the rest of the rollout while others recover.
`labels` names each entry of `x` in the thrown message — pass the caller's own ambient
dimension indices when `x` is a subset (e.g. `vars`), so the message doesn't report a
position local to that subset as if it were the ambient row number. Imputation across
such a gap is out of scope for this feature; the caller's remedy is a shorter horizon or
`yt`.
"""
function _check_informative(x, t, Δt, labels = eachindex(x))
    bad = findall(isnan, x)
    isempty(bad) && return nothing
    throw(ArgumentError(
        "no usable lag remains at step $t (Δt=$Δt) for output row(s) $(collect(labels)[bad]) " *
        "— history is missing there, and no `yt` override supplied real data for this " *
        "step either"
    ))
end

"""
    _shift_write_y!(du, u, p, t, vars, y_sv)

Shift `Y_buf` left by one column. Carry the previous last column forward as the
default for the new one. Write `y_sv` into rows `vars` of that new column. Then
apply any `yt` overlay, and throw if rows `vars` are still entirely NaN (see
[`_check_informative`](@ref)).

Shared tail of every step function that produces a new ambient-data sample each
tick.
"""
function _shift_write_y!(du, u, p, t, vars, y_sv)
    @views du.Y_buf[:, 1:(end - 1)] .= u.Y_buf[:, 2:end]
    @views du.Y_buf[:, end] .= u.Y_buf[:, end]
    @views du.Y_buf[vars, end] .= y_sv
    _overlay_yt!(du.Y_buf, p.yt, t)
    _check_informative(
        view(du.Y_buf, vars, lastindex(du.Y_buf, 2)), t, p.dynamics.propagator.Δt, vars)
    return du
end

"""
    _shift_write_z!(du, u, z_step)

Shift `Z_buf` left by one column and write `z_step` into the new last column. Shared tail of
every step function that produces a new phase sample each tick.
"""
function _shift_write_z!(du, u, z_step)
    @views du.Z_buf[:, 1:(end - 1)] .= u.Z_buf[:, 2:end]
    @views du.Z_buf[:, end] .= z_step
    return du
end

## Consumers ##

# NB: the public `DiscreteProblem(dyn, y0, tspan; ...)` lives in `sciml.jl`
# and extends `SciMLBase.DiscreteProblem` directly. The `build_initial_state`,
# `*_step!`, and `_overlay_yt!` helpers above are the shared step-logic
# primitives used by both the SciML path (`sciml.jl`) and the DynSys-style
# `DelayDynamicalSystem` path (`dynsys.jl`).
