## Shared step-logic primitives ##
#
# State builders and step functions used by both the SciML path (`sciml.jl`,
# which wraps these as a `DiscreteProblem(f!, u0, tspan, p)`) and the DynSys-style
# `DelayDynamicalSystem` path (`dynsys.jl`):
#   • `u` is a `ComponentArray` of rolling buffers (`Y_buf`, `Z_buf`, …)
#   • `f!(du, u, p, t)` advances those buffers by one timestep
#   • `p::DelayStepParams` carries the dynamics, aggregator, data overlay, and
#     per-trajectory scratch cache (thread-safe — freshly allocated per trajectory)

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
        dynamics::DataDynamics{
            F, Di, P, Do, K}, Y::AbstractMatrix) where {F, Di, P, Do, K}
    size(Y, 1) == Di || throw(
        DimensionMismatch(
        "Y has $(size(Y, 1)) rows, expected indim(enc) = $Di"
    )
    )
    enc = dynamics.encoder
    Δt_max = maximum(dynamics.propagator.Δt)
    n_y = max(Δt_max, delay_window(enc.d, enc.τ))
    n_z = Δt_max
    n_hist = (enc.d - 1) * enc.τ + Δt_max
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
    enc = dynamics.encoder
    Δt_max = maximum(dynamics.propagator.Δt)
    n_y = max(Δt_max, delay_window(enc.d, enc.τ))
    n_z = Δt_max
    n_hist = (enc.d - 1) * enc.τ + Δt_max
    size(Y, 2) ≥ n_hist || throw(
        DimensionMismatch(
        "Y has $(size(Y, 2)) time columns, need at least $n_hist"
    )
    )

    Y_buf = Matrix{F}(view(Y, :, (size(Y, 2) - n_y + 1):size(Y, 2)))

    Y_hist = view(Y, :, (size(Y, 2) - n_hist + 1):size(Y, 2))
    Z_buf = Matrix{F}(undef, Di + P, n_z)

    # Bottom Di+1:end rows: phase, via the encoder (Y → Z only, no `extend_phase` awareness).
    predict!(view(Z_buf, (Di + 1):(Di + P), :), enc, Y_hist)

    # Top 1:Di rows: raw data run through the *propagator's own* input transform (not the
    # encoder's) — standardized, and `asinh`-warped too if the propagator was fit that way.
    _apply_input_transform!(
        view(Z_buf, 1:Di, :), dynamics.propagator,
        view(Y_hist, :, (size(Y_hist, 2) - n_z + 1):size(Y_hist, 2))
    )

    return ComponentArray(Y_buf = Y_buf, Z_buf = Z_buf)
end

function build_initial_state(
        dynamics::PhaseDynamics{F, P, D, K}, Z::AbstractMatrix,
        y0::AbstractVector = fill(F(NaN), D)
) where {F, P, D, K}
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
    enc = p.dynamics.encoder
    cache = p.cache
    Δt = prop.Δt
    Δt_max = maximum(Δt)

    n_y = size(u.Y_buf, 2)
    n_z = size(u.Z_buf, 2)

    # Past Y/Z values at the propagator's time lags (reverse chronological).
    # ColVecs wraps the view without copying — _to_colmajor(ColVecs) returns cv.X.
    j_y = reverse(n_y .- (Δt_max .- Δt))
    j_z = reverse(n_z .- (Δt_max .- Δt))
    Y_past = ColVecs(view(u.Y_buf, :, j_y))
    Z_past = ColVecs(view(u.Z_buf, :, j_z))

    # Sample next data state for the predicted variables.
    y_sss = rand(prop(Z_past), Y_past; aggregator = p.aggregator)    # StateSpaceSet{D}
    y_sv = only(y_sss)                                              # SVector{D}

    # Shift Y_buf left, then carry non-selected vars forward and write selected.
    @views du.Y_buf[:, 1:(end - 1)] .= u.Y_buf[:, 2:end]
    @views du.Y_buf[:, end] .= u.Y_buf[:, end]      # carry all (overwritten below)
    @views du.Y_buf[prop.vars, end] .= y_sv

    # Overlay any user-supplied fixed values for this horizon step.
    _overlay_yt!(du.Y_buf, p.yt, t)

    # Encode new phase column from the last delay_window columns of Y_buf.
    w = delay_window(enc.d, enc.τ)
    Yw = view(du.Y_buf, :, (size(du.Y_buf, 2) - w + 1):size(du.Y_buf, 2))
    predict_step!(cache.z_step, enc, Yw; cache = cache.enc_cache)

    # Shift Z_buf left, append z_new.
    @views du.Z_buf[:, 1:(end - 1)] .= u.Z_buf[:, 2:end]
    @views du.Z_buf[:, end] .= cache.z_step

    return du
end

"""
    extended_data_step!(du, u, p, t)

In-place step for `ExtendedDataDynamics` — same as `simple_data_step!` but `Z_buf` carries
the `(Di + P)`-dimensional extended phase: the bottom `P` rows come from the encoder (via
`predict_step!`, Y → Z only); the top `Di` rows are the latest raw data column run through
the *propagator's own* input transform (`_apply_input_transform!`), not the encoder's.
"""
function extended_data_step!(du, u, p, t)
    prop = p.dynamics.propagator
    enc = p.dynamics.encoder
    cache = p.cache
    Δt = prop.Δt
    Δt_max = maximum(Δt)
    Di = enc.dim_data

    n_y = size(u.Y_buf, 2)
    n_z = size(u.Z_buf, 2)

    j_y = reverse(n_y .- (Δt_max .- Δt))
    j_z = reverse(n_z .- (Δt_max .- Δt))
    Y_past = ColVecs(view(u.Y_buf, :, j_y))
    Z_past = ColVecs(view(u.Z_buf, :, j_z))

    y_sss = rand(prop(Z_past), Y_past; aggregator = p.aggregator)
    y_sv = only(y_sss)

    @views du.Y_buf[:, 1:(end - 1)] .= u.Y_buf[:, 2:end]
    @views du.Y_buf[:, end] .= u.Y_buf[:, end]
    @views du.Y_buf[prop.vars, end] .= y_sv

    _overlay_yt!(du.Y_buf, p.yt, t)

    w = delay_window(enc.d, enc.τ)
    Yw = view(du.Y_buf, :, (size(du.Y_buf, 2) - w + 1):size(du.Y_buf, 2))
    predict_step!(view(cache.z_step, (Di + 1):length(cache.z_step)), enc, Yw; cache = cache.enc_cache)
    _apply_input_transform!(view(cache.z_step, 1:Di), prop, view(Yw, :, size(Yw, 2)))

    @views du.Z_buf[:, 1:(end - 1)] .= u.Z_buf[:, 2:end]
    @views du.Z_buf[:, end] .= cache.z_step

    return du
end

"""
    phase_step!(du, u, p, t)

In-place step for `PhaseDynamics`. Propagates phase forward, decodes into the
data vector, and shifts the phase buffer.
"""
function phase_step!(du, u, p, _t)
    prop = p.dynamics.propagator
    dec = p.dynamics.decoder
    Δt = prop.Δt
    Δt_max = maximum(Δt)

    n_z = size(u.Z_buf, 2)
    j_z = reverse(n_z .- (Δt_max .- Δt))
    Z_past = ColVecs(view(u.Z_buf, :, j_z))

    # Sample next phase
    z_sss = rand(prop(Z_past); aggregator = p.aggregator)   # StateSpaceSet{P}
    z_sv = only(z_sss)                                      # SVector{P}

    # Decode to data
    y_sss = rand(dec(z_sv))                                  # StateSpaceSet{D}

    @views du.Z_buf[:, 1:(end - 1)] .= u.Z_buf[:, 2:end]
    du.Z_buf[:, end] .= z_sv
    du.y_last .= only(y_sss)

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

## Consumers ##

# NB: the public `DiscreteProblem(dyn, y0, tspan; ...)` lives in `sciml.jl`
# and extends `SciMLBase.DiscreteProblem` directly. The `build_initial_state`,
# `*_step!`, and `_overlay_yt!` helpers above are the shared step-logic
# primitives used by both the SciML path (`sciml.jl`) and the DynSys-style
# `DelayDynamicalSystem` path (`dynsys.jl`).
