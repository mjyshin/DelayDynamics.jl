## Shared step-logic primitives ##
# State builders and `f!(du, u, p, t)` step functions shared by the SciML path (`sciml.jl`)
# and `DelayDynamicalSystem` (`dynsys.jl`). `u` is a `ComponentArray` of rolling buffers.

## Per-trajectory RNG derivation ##
# One seed and one RNG per trajectory, as in SciML's ensembles and AbstractMCMC's `MCMCThreads`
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
    _lag_columns(n, dt) -> Vector{Int}

Column indices into an `n`-column rolling buffer (last column = "now") at
each time-lag in `dt`. For lag `dt[k]`, this is the column `dt[k]-1` steps
before "now": the `k`-th per-lag GP was trained on pairs
`(z(s), y(s+dt[k]))`, so rolling forward from "now" needs the buffer column
from `s = now - (dt[k]-1)`.

Shared by every step function that reads lagged history
(`data_step!`/`phase_step!`).
"""
_lag_columns(n::Int, dt::AbstractVector{Int}) = n .- dt .+ 1

## State builders ##

"""
    build_initial_state(dynamics::Dynamics, Y::AbstractMatrix) -> ComponentArray

Construct the initial flattened state vector for `dynamics` from the observed history
matrix `Y` (ambient rows × time columns), in transformed units `u` (see `Dynamics`).
The returned `ComponentArray` exposes:
- `Y_buf::Matrix{T}`  — recent ambient-data window for both encoding and propagation
- `Z_buf::Matrix{T}`  — recent input window for the propagator: the phase point, below the
  standardized extended rows of an [`ExtendedInput`](@ref)

An unfiltered phase-space rollout carries `Z_buf` and a single `y_last` vector instead
(the `(dynamics, Z, y0)` method).
"""
function build_initial_state(dynamics::Dynamics, Y::AbstractMatrix)
    F = eltype(dynamics)
    enc = dynamics.rollout_encoder   # u-space: the buffers hold transformed data
    size(Y, 1) == indim(enc) ||
        throw(DimensionMismatch("Y has $(size(Y, 1)) rows, expected indim(enc) = $(indim(enc))"))
    dt_max = maximum(_dt(dynamics.propagator))
    n_y = max(dt_max, delay_window(enc.d, enc.τ))
    n_z = dt_max
    n_hist = delay_window(enc.d, enc.τ) - 1 + dt_max
    size(Y, 2) ≥ n_hist ||
        throw(DimensionMismatch("Y has $(size(Y, 2)) time columns, need at least $n_hist"))
    Y_buf = Matrix{F}(view(Y, :, (size(Y, 2) - n_y + 1):size(Y, 2)))
    Y_hist = view(Y, :, (size(Y, 2) - n_hist + 1):size(Y, 2))
    input = _input(dynamics.propagator)
    n_ext = _n_extended(input)
    Z_buf = Matrix{F}(undef, n_ext + enc.dim_phase, n_z)
    predict!(view(Z_buf, (n_ext + 1):size(Z_buf, 1), :), enc, Y_hist)
    _extend_rows!(Z_buf, input, Y_hist)
    return ComponentArray(Y_buf = Y_buf, Z_buf = Z_buf)
end

# Write the standardized extended rows into the top of `Z_buf`, from the last columns of `Y`
_extend_rows!(Z_buf, ::PhaseInput, Y) = nothing
function _extend_rows!(Z_buf, input::ExtendedInput, Y)
    n, n_z = length(input.vars_extended), size(Z_buf, 2)
    _apply_input_transform!(view(Z_buf, 1:n, :), input,
        view(Y, input.vars_extended, (size(Y, 2) - n_z + 1):size(Y, 2)))
end

function build_initial_state(dynamics::_PhaseDynamics{F}, Z::AbstractMatrix,
        y0::AbstractVector) where {F}
    P = outdim(dynamics.embedding.encoder)
    size(Z, 1) == P || throw(
        DimensionMismatch(
        "Z has $(size(Z, 1)) rows, expected phase dim P = $P"
    )
    )
    dt_max = maximum(_dt(dynamics.propagator))
    size(Z, 2) ≥ dt_max || throw(
        DimensionMismatch(
        "Z has $(size(Z, 2)) time columns, need at least dt_max = $dt_max"
    )
    )

    input = _input(dynamics.propagator)
    vars_extended = something(_vars_extended(input), Int[])
    issubset(vars_extended, _vars_reported(dynamics)) || throw(ArgumentError(
        "filter_phase=false: the extended rows $vars_extended must be decoded rows; add " *
        "them to the decoder's `decode`"))
    Z_buf = vcat(fill(F(NaN), length(vars_extended), dt_max),
        Matrix{F}(view(Z, :, (size(Z, 2) - dt_max + 1):size(Z, 2))))
    u = ComponentArray(Z_buf = Z_buf, y_last = Vector{F}(y0))
    _extend_last!(u, dynamics, input)
    return u
end

# Unfiltered phase rollout: write the newest column's extended rows from `u.y_last`; older
# columns of the initial window have no data history and stay NaN (those lags are unusable)
_extend_last!(u, dyn, ::PhaseInput) = u
function _extend_last!(u, dyn, input::ExtendedInput)
    pos = _positions_in(_vars_reported(dyn), input.vars_extended)
    _apply_input_transform!(view(u.Z_buf, 1:length(pos), size(u.Z_buf, 2)), input,
        u.y_last[pos])
    return u
end

## Step functions ##

"""
    data_step!(du, u, p, t)

In-place discrete-time step for a data-space [`Dynamics`](@ref). Shifts the rolling
`Y_buf`/`Z_buf` left and writes the new `y′` / `z′` to the last column of each. The new
input column is the encoded phase point, below the standardized extended rows of an
[`ExtendedInput`](@ref).
"""
function data_step!(du, u, p, t)
    prop = _untransformed(p.dynamics.propagator)   # samples in u, as the buffers hold
    enc = p.dynamics.rollout_encoder
    dt = _dt(prop)

    # Past Y/Z at the propagator's lags; ColVecs wraps the views without copying
    Y_past = ColVecs(view(u.Y_buf, :, _lag_columns(size(u.Y_buf, 2), dt)))
    Z_past = ColVecs(view(u.Z_buf, :, _lag_columns(size(u.Z_buf, 2), dt)))

    y_sv = only(rand(p.rng, prop(Z_past), Y_past; aggregator = p.aggregator))
    _shift_write_y!(du, u, p, t, _vars_propagated(prop), y_sv)

    w = delay_window(enc.d, enc.τ)
    Yw = view(du.Y_buf, :, (size(du.Y_buf, 2) - w + 1):size(du.Y_buf, 2))
    _encode_step!(p.cache, enc, _input(prop), Yw)
    _shift_write_z!(du, u, p.cache.z_step)
    return du
end

# Encode the newest window `Yw` into `cache.z_step`, the propagator's next input column
function _encode_step!(cache, enc, ::PhaseInput, Yw)
    predict_step!(cache.z_step, enc, Yw; cache = cache.enc_cache)
end
function _encode_step!(cache, enc, input::ExtendedInput, Yw)
    n = length(input.vars_extended)
    predict_step!(view(cache.z_step, (n + 1):length(cache.z_step)), enc, Yw;
        cache = cache.enc_cache)
    _apply_input_transform!(
        view(cache.z_step, 1:n), input, view(Yw, input.vars_extended, size(Yw, 2)))
end

"""
    phase_step!(du, u, p, t)

In-place step for a phase-space [`Dynamics`](@ref). Proposes the next phase point via the
phase propagator, and decodes it into (a subset of) the ambient data.

If `p.filter_phase` is `false`, the proposal is committed directly, and
decoding is a decoupled side-computation done only to report `y` (`u`/`du`
carry `Z_buf`+`y_last`). If `true` (the default), the decoded value is
written into `Y_buf` and the re-encoded window is committed instead — the
proposal itself is discarded (`u`/`du` carry `Z_buf`+`Y_buf`, re-encoding
via the shared `_shift_write_y!`/`_shift_write_z!` helpers, as in
[`data_step!`](@ref)). The state shape is fixed, together with
`filter_phase`, at `DynamicalSystem`/`DiscreteProblem` construction time.
"""
function phase_step!(du, u, p, t)
    prop = p.dynamics.propagator
    dec = _untransformed(p.dynamics.decoder)
    dt = _dt(prop)

    n_z = size(u.Z_buf, 2)
    j_z = _lag_columns(n_z, dt)
    Z_past = ColVecs(view(u.Z_buf, :, j_z))

    # Propose the next phase point; Seasonal clock coordinates are computed, not proposed.
    z_prop = only(rand(p.rng, prop(Z_past); aggregator = p.aggregator))
    if !isempty(p.clock)
        z_prop = _with_clock(z_prop, u, p, t)
    end

    # A NaN proposal (no usable lag) is not decoded; the checks below report its NaN rows
    y_sv = any(isnan, z_prop) ? fill(eltype(z_prop)(NaN), length(_vars_decoded(dec))) :
           only(rand(p.rng, dec(z_prop)))

    if p.filter_phase
        enc = p.dynamics.rollout_encoder
        cache = p.cache

        _shift_write_y!(du, u, p, t, _vars_decoded(dec), y_sv)

        # Re-encode the corrected window into the phase point that gets committed.
        w = delay_window(enc.d, enc.τ)
        Yw = view(du.Y_buf, :, (size(du.Y_buf, 2) - w + 1):size(du.Y_buf, 2))
        _encode_step!(cache, enc, _input(prop), Yw)

        _shift_write_z!(du, u, cache.z_step)
    else
        # `yt` here only resets Seasonal clocks, so nothing rescues a NaN z_prop
        _check_informative(z_prop, t, dt)
        @views du.Z_buf[:, 1:(end - 1)] .= u.Z_buf[:, 2:end]
        du.Z_buf[(end - length(z_prop) + 1):end, end] .= z_prop
        vars = _vars_reported(p.dynamics)
        for (j, v) in enumerate(_vars_decoded(dec))
            du.y_last[searchsortedfirst(vars, v)] = y_sv[j]
        end
        for (i, inc) in p.clock
            du.y_last[searchsortedfirst(vars, i)] = _next_clock(u, p, t, i, inc)
        end
        _bound!(du.y_last, _transform(p.dynamics), vars)
        _extend_last!(du, p.dynamics, _input(prop))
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
    z[_vars_propagated(p.dynamics.propagator)] .= z_prop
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

# Copy the non-NaN entries of `yt[:, t]` (if any) into the last column of `Y_buf`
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
    _check_informative(x, t, dt, labels = eachindex(x))

Throw `ArgumentError` if any entry of `x` (a step's proposed data or phase-space vector)
is `NaN`, naming the offending `labels` entries. Checked per-entry, after any `yt`
overlay — see `test_missing_data.jl`'s "y0 gap" testset for why both matter.
"""
function _check_informative(x, t, dt, labels = eachindex(x))
    bad = findall(isnan, x)
    isempty(bad) && return nothing
    throw(ArgumentError(
        "no usable lag remains at step $t (dt=$dt) for output row(s) $(collect(labels)[bad]) " *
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
    "Supply them in `yt`, or refit with them in `PropagatorOptions(; propagate)` or " *
    "`DecoderOptions(; decode)`."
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
    _bound!(y_new, _transform(p.dynamics), 1:length(y_new))   # censor at the data bounds
    for (i, inc) in p.clock
        y_new[i] = u.Y_buf[i, end] + inc
    end
    _overlay_yt!(du.Y_buf, p.Yt, t)
    _check_informative(view(y_new, vars), t, _dt(p.dynamics.propagator), vars)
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

# `DiscreteProblem(dyn, y0, tspan; ...)` lives in `sciml.jl`
