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
# Trajectory `k`'s seed is a pure function of `(root_seed, k)`, with `root_seed` drawn from
# the caller's rng: one seed and one RNG object per trajectory, as in SciML's ensembles and
# AbstractMCMC's `MCMCThreads`.
"""
    _spawn_rng(root_seed::UInt64, index::Integer) -> Random.Xoshiro

Trajectory `index`'s own RNG, a pure function of `(root_seed, index)`: safe to call
concurrently, and independent of the order in which trajectories are built.
"""
function _spawn_rng(root_seed::UInt64, index::Integer)
    Random.Xoshiro(hash(root_seed, UInt64(index)))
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
matrix `Y` (ambient rows × time columns), in transformed units `u` (see `Dynamics`).
The returned `ComponentArray` exposes:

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
    enc = dynamics.rollout_encoder   # u-space: the buffers hold transformed data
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
    enc = dynamics.rollout_encoder   # u-space: the buffers hold transformed data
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
    vars_extended = _vars_extended(dynamics.propagator)
    Dr = length(vars_extended)
    Z_buf = Matrix{F}(undef, Dr + P, n_z)

    # Bottom Dr+1:end rows: phase, via the encoder (Y → Z only, no `extend_phase` awareness).
    predict!(view(Z_buf, (Dr + 1):(Dr + P), :), enc, Y_hist)

    # Top 1:Dr rows: the propagator's own reduced-variable subset (`vars_extended`).
    # Run through the *propagator's own* input z-score (not the encoder's).
    _apply_input_transform!(
        view(Z_buf, 1:Dr, :), dynamics.propagator,
        view(Y_hist, vars_extended, (size(Y_hist, 2) - n_z + 1):size(Y_hist, 2))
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
    prop = _untransformed(p.dynamics.propagator)   # samples in u, as the buffers hold
    enc = p.dynamics.rollout_encoder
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

    _shift_write_y!(du, u, p, t, prop.vars_propagated, y_sv)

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
`Z_buf` carries the `(length(vars_extended) + P)`-dimensional extended phase.
The bottom `P` rows come from the encoder (via `predict_step!`, Y → Z only).
The top rows are the latest raw data column, restricted to the
propagator's own `vars_extended` subset, run through the propagator's own
input transform (`_apply_input_transform!`), not the encoder's.
"""
function extended_data_step!(du, u, p, t)
    prop = _untransformed(p.dynamics.propagator)   # samples in u, as the buffers hold
    enc = p.dynamics.rollout_encoder
    cache = p.cache
    Δt = prop.Δt
    vars_extended = _vars_extended(prop)
    Dr = length(vars_extended)

    n_y = size(u.Y_buf, 2)
    n_z = size(u.Z_buf, 2)

    j_y = _lag_columns(n_y, Δt)
    j_z = _lag_columns(n_z, Δt)
    Y_past = ColVecs(view(u.Y_buf, :, j_y))
    Z_past = ColVecs(view(u.Z_buf, :, j_z))

    y_sss = rand(p.rng, prop(Z_past), Y_past; aggregator = p.aggregator)
    y_sv = only(y_sss)

    _shift_write_y!(du, u, p, t, prop.vars_propagated, y_sv)

    w = delay_window(enc.d, enc.τ)
    Yw = view(du.Y_buf, :, (size(du.Y_buf, 2) - w + 1):size(du.Y_buf, 2))
    predict_step!(view(cache.z_step, (Dr + 1):length(cache.z_step)), enc, Yw; cache = cache.enc_cache)
    _apply_input_transform!(view(cache.z_step, 1:Dr), prop, view(Yw, vars_extended, size(Yw, 2)))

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
    dec = _untransformed(p.dynamics.decoder)
    Δt = prop.Δt

    n_z = size(u.Z_buf, 2)
    j_z = _lag_columns(n_z, Δt)
    Z_past = ColVecs(view(u.Z_buf, :, j_z))

    # Propose the next phase point; Seasonal clock coordinates are computed, not proposed.
    z_prop = only(rand(p.rng, prop(Z_past); aggregator = p.aggregator))
    if !isempty(p.clock)
        z_prop = _with_clock(z_prop, u, p, t)
    end

    # Decode to data. A NaN proposal (no usable lag) is not sent to the decoder GP: its
    # output rows stay NaN, and the checks below report them.
    y_sv = any(isnan, z_prop) ? fill(eltype(z_prop)(NaN), length(dec.vars_decoded)) :
           only(rand(p.rng, dec(z_prop)))

    if p.filter_phase
        enc = p.dynamics.rollout_encoder
        cache = p.cache

        _shift_write_y!(du, u, p, t, dec.vars_decoded, y_sv)

        # Re-encode the corrected window into the phase point that gets committed.
        w = delay_window(enc.d, enc.τ)
        Yw = view(du.Y_buf, :, (size(du.Y_buf, 2) - w + 1):size(du.Y_buf, 2))
        predict_step!(cache.z_step, enc, Yw; cache = cache.enc_cache)

        _shift_write_z!(du, u, cache.z_step)
    else
        # `yt` here only resets Seasonal clocks, so nothing rescues a NaN z_prop
        _check_informative(z_prop, t, prop.Δt)
        @views du.Z_buf[:, 1:(end - 1)] .= u.Z_buf[:, 2:end]
        du.Z_buf[:, end] .= z_prop
        vars = _vars_reported(p.dynamics)
        for (j, v) in enumerate(dec.vars_decoded)
            du.y_last[searchsortedfirst(vars, v)] = y_sv[j]
        end
        for (i, inc) in p.clock
            du.y_last[searchsortedfirst(vars, i)] = _next_clock(u, p, t, i, inc)
        end
        _bound!(du.y_last, p.dynamics.transform, vars)
    end

    return du
end

## Step helpers ##

# The full phase point: `z_prop` on the modelled coordinates, and the Seasonal clock
# coordinates at the next clock value (the `yt` reset if given, else last + increment)
function _with_clock(z_prop, u, p, t)
    enc = p.dynamics.rollout_encoder
    T = eltype(u.Z_buf)
    z = Vector{T}(undef, outdim(enc))
    z[_phase_vars_out(p.dynamics.propagator)] .= z_prop
    clock = fill(T(NaN), indim(enc))
    for (i, inc) in p.clock
        clock[i] = _next_clock(u, p, t, i, inc)
    end
    return _clock_phase!(z, enc, clock)
end

# Clock row `i` at step `t`: the finite `yt` reset if given, else its last value + `inc`
function _next_clock(u, p, t, i, inc)
    reset = p.Yt === nothing || t > size(p.Yt, 2) ? NaN : p.Yt[i, t]
    isnan(reset) || return reset
    hasproperty(u, :Y_buf) && return u.Y_buf[i, end] + inc
    return u.y_last[searchsortedfirst(_vars_reported(p.dynamics), i)] + inc
end

# Copy the non-NaN entries of column `t` of `yt` into the last column of `Y_buf`. No-op when
# no `yt` is supplied, or when `yt` has no column `t`.
_overlay_yt!(::AbstractMatrix, ::Nothing, ::Integer) = nothing

function _overlay_yt!(Y_buf::AbstractMatrix, yt::AbstractMatrix, t::Integer)
    (t < 1 || t > size(yt, 2)) && return nothing
    @inbounds for i in axes(Y_buf, 1)
        v = yt[i, t]
        isnan(v) || (Y_buf[i, end] = v)
    end
    return nothing
end

"""
    _check_informative(x, t, Δt, labels = eachindex(x))

Throw `ArgumentError` if any entry of `x` (a step's proposed data or phase-space vector)
is `NaN`, naming the offending `labels` entries. Checked per-entry, after any `yt`
overlay — see `test_missing_data.jl`'s "y0 gap" testset for why both matter.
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

# Throw if a row the step does not sample is still NaN after the `yt` overlay
function _check_exogenous(y::AbstractVector, t)
    any(isnan, y) || return nothing
    throw(ArgumentError("at step $t, " * _exogenous_msg(findall(isnan, y))))
end

function _exogenous_msg(rows)
    "ambient row(s) $rows are not modelled (not in the propagator's `propagate` or the " *
    "decoder's `decode` rows), so `yt` must give a finite value for them at every step. " *
    "Supply them in `yt`, or refit with them in `DataSpace(; propagate)` or " *
    "`PhaseSpace(; decode)`."
end

"""
    _shift_write_y!(du, u, p, t, vars, y_sv)

Shift `Y_buf` left by one column. Fill the new last column with `NaN`, write `y_sv` into
rows `vars`, clamp them to the data bounds ([`_bound!`](@ref)), advance each
[`Seasonal`](@ref) clock row by its increment, and apply any `yt` overlay. Then throw if a
row `vars` is still NaN (see [`_check_informative`](@ref)), or if any other row is (`yt`
gave no value for it).

Shared tail of every step function that produces a new ambient-data sample each
tick.
"""
function _shift_write_y!(du, u, p, t, vars, y_sv)
    @views du.Y_buf[:, 1:(end - 1)] .= u.Y_buf[:, 2:end]
    y_new = view(du.Y_buf, :, lastindex(du.Y_buf, 2))
    fill!(y_new, NaN)
    y_new[vars] .= y_sv
    _bound!(y_new, p.dynamics.transform, 1:length(y_new))   # censor at the data bounds
    for (i, inc) in p.clock
        y_new[i] = u.Y_buf[i, end] + inc
    end
    _overlay_yt!(du.Y_buf, p.Yt, t)
    _check_informative(view(y_new, vars), t, p.dynamics.propagator.Δt, vars)
    _check_exogenous(y_new, t)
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
