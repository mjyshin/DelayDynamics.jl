#=================================#
#= DiscreteProblem builders + step =#
#=================================#
#
# Each `Dynamics` subtype maps to a `DiscreteProblem(f!, u0, tspan, p)` where:
#   • `u` is a `ComponentArray` of rolling buffers (`Y_buf`, `Z_buf`, …)
#   • `f!(du, u, p, t)` advances those buffers by one timestep
#   • `p::DelayStepParams` carries the dynamics, aggregator, data overlay, and
#     per-trajectory scratch cache (thread-safe — freshly allocated per trajectory)


#====================#
#= State builders   =#
#====================#

"""
    build_initial_state(dynamics::Dynamics, Y::AbstractMatrix) -> ComponentArray

Construct the initial flattened state vector for `dynamics` from the observed history
matrix `Y` (ambient rows × time columns). The returned `ComponentArray` exposes:

- `Y_buf::Matrix{T}`  — recent ambient-data window for both encoding and propagation
- `Z_buf::Matrix{T}`  — recent phase window for the propagator

For `PhaseDynamics`, only `Z_buf` is carried plus a single `y_last` vector for
the decoded output.
"""
function build_initial_state(dynamics::SimpleDataDynamics{F, I, P, O, K}, Y::AbstractMatrix) where {F, I, P, O, K}
    size(Y, 1) == I || throw(DimensionMismatch(
        "Y has $(size(Y, 1)) rows, expected indim(enc) = $I"
    ))
    enc    = dynamics.encoder
    Δt_max = maximum(dynamics.propagator.Δt)
    n_y    = max(Δt_max, delay_window(enc.d, enc.τ))
    n_z    = Δt_max
    n_hist = (enc.d - 1) * enc.τ + Δt_max
    size(Y, 2) ≥ n_hist || throw(DimensionMismatch(
        "Y has $(size(Y, 2)) time columns, need at least $n_hist"
    ))

    Y_buf = Matrix{F}(view(Y, :, size(Y, 2) - n_y + 1 : size(Y, 2)))

    # Encode the Δt_max most recent columns
    Z_full = transform(enc, view(Y, :, size(Y, 2) - n_hist + 1 : size(Y, 2)); extend = false)
    Z_buf  = Matrix{F}(view(Z_full, :, size(Z_full, 2) - n_z + 1 : size(Z_full, 2)))

    return ComponentArray(Y_buf = Y_buf, Z_buf = Z_buf)
end

function build_initial_state(dynamics::ExtendedDataDynamics{F, I, P, O, K}, Y::AbstractMatrix) where {F, I, P, O, K}
    size(Y, 1) == I || throw(DimensionMismatch(
        "Y has $(size(Y, 1)) rows, expected indim(enc) = $I"
    ))
    enc    = dynamics.encoder
    Δt_max = maximum(dynamics.propagator.Δt)
    n_y    = max(Δt_max, delay_window(enc.d, enc.τ))
    n_z    = Δt_max
    n_hist = (enc.d - 1) * enc.τ + Δt_max
    size(Y, 2) ≥ n_hist || throw(DimensionMismatch(
        "Y has $(size(Y, 2)) time columns, need at least $n_hist"
    ))

    Y_buf = Matrix{F}(view(Y, :, size(Y, 2) - n_y + 1 : size(Y, 2)))

    Z_full = transform(enc, view(Y, :, size(Y, 2) - n_hist + 1 : size(Y, 2)); extend = true)
    Z_buf  = Matrix{F}(view(Z_full, :, size(Z_full, 2) - n_z + 1 : size(Z_full, 2)))

    return ComponentArray(Y_buf = Y_buf, Z_buf = Z_buf)
end

function build_initial_state(dynamics::PhaseDynamics{F, P, D, K}, Z::AbstractMatrix,
                             y0::AbstractVector = fill(F(NaN), D)) where {F, P, D, K}
    size(Z, 1) == P || throw(DimensionMismatch(
        "Z has $(size(Z, 1)) rows, expected phase dim P = $P"
    ))
    Δt_max = maximum(dynamics.propagator.Δt)
    size(Z, 2) ≥ Δt_max || throw(DimensionMismatch(
        "Z has $(size(Z, 2)) time columns, need at least Δt_max = $Δt_max"
    ))

    Z_buf  = Matrix{F}(view(Z, :, size(Z, 2) - Δt_max + 1 : size(Z, 2)))
    y_last = Vector{F}(y0)

    return ComponentArray(Z_buf = Z_buf, y_last = y_last)
end


#====================#
#= Step functions   =#
#====================#

"""
    simple_data_step!(du, u, p, t)

In-place discrete-time step for `SimpleDataDynamics`. Shifts the rolling
`Y_buf`/`Z_buf` left and writes the new `y′` / `z′` to the last column of each.
"""
function simple_data_step!(du, u, p, t)
    prop   = p.dynamics.propagator
    enc    = p.dynamics.encoder
    cache  = p.cache
    Δt     = prop.Δt
    Δt_max = maximum(Δt)

    n_y = size(u.Y_buf, 2)
    n_z = size(u.Z_buf, 2)

    # Past Y/Z values at the propagator's time lags (reverse chronological)
    j_y = reverse(n_y .- (Δt_max .- Δt))
    j_z = reverse(n_z .- (Δt_max .- Δt))
    Y_past = view(u.Y_buf, :, j_y)
    Z_past = view(u.Z_buf, :, j_z)

    # Sample next data vector (non-selected vars come back as NaN)
    y_new = rand(prop, Z_past, Y_past; aggregator = p.aggregator)

    # Overlay any user-supplied fixed values for this horizon step
    _overlay_data!(y_new, p.data, t)

    # Shift Y_buf left, append y_new
    @views du.Y_buf[:, 1:end-1] .= u.Y_buf[:, 2:end]
    @views du.Y_buf[:, end]     .= y_new

    # Encode new phase column from the last delay_window columns of Y_buf
    w  = delay_window(enc.d, enc.τ)
    Yw = view(du.Y_buf, :, size(du.Y_buf, 2) - w + 1 : size(du.Y_buf, 2))
    transform_step!(cache.z_step, enc, Yw; cache = cache.enc_cache)

    # Shift Z_buf left, append z_new
    @views du.Z_buf[:, 1:end-1] .= u.Z_buf[:, 2:end]
    @views du.Z_buf[:, end]     .= cache.z_step

    return du
end

"""
    extended_data_step!(du, u, p, t)

In-place step for `ExtendedDataDynamics` — same as `simple_data_step!` but
encodes via [`transform_step_extended!`](@ref) so `Z_buf` carries the
`(I + P)`-dimensional extended phase.
"""
function extended_data_step!(du, u, p, t)
    prop   = p.dynamics.propagator
    enc    = p.dynamics.encoder
    cache  = p.cache
    Δt     = prop.Δt
    Δt_max = maximum(Δt)

    n_y = size(u.Y_buf, 2)
    n_z = size(u.Z_buf, 2)

    j_y = reverse(n_y .- (Δt_max .- Δt))
    j_z = reverse(n_z .- (Δt_max .- Δt))
    Y_past = view(u.Y_buf, :, j_y)
    Z_past = view(u.Z_buf, :, j_z)

    y_new = rand(prop, Z_past, Y_past; aggregator = p.aggregator)
    _overlay_data!(y_new, p.data, t)

    @views du.Y_buf[:, 1:end-1] .= u.Y_buf[:, 2:end]
    @views du.Y_buf[:, end]     .= y_new

    w  = delay_window(enc.d, enc.τ)
    Yw = view(du.Y_buf, :, size(du.Y_buf, 2) - w + 1 : size(du.Y_buf, 2))
    transform_step_extended!(cache.z_step, enc, Yw; cache = cache.enc_cache)

    @views du.Z_buf[:, 1:end-1] .= u.Z_buf[:, 2:end]
    @views du.Z_buf[:, end]     .= cache.z_step

    return du
end

"""
    phase_step!(du, u, p, t)

In-place step for `PhaseDynamics`. Propagates phase forward, decodes into the
data vector, and shifts the phase buffer.
"""
function phase_step!(du, u, p, _t)
    prop   = p.dynamics.propagator
    dec    = p.dynamics.decoder
    Δt     = prop.Δt
    Δt_max = maximum(Δt)

    n_z = size(u.Z_buf, 2)
    j_z = reverse(n_z .- (Δt_max .- Δt))
    Z_past = view(u.Z_buf, :, j_z)

    # Sample next phase
    z_new = rand(prop, Z_past; aggregator = p.aggregator)

    # Decode to data
    y_new = rand(dec, z_new)

    @views du.Z_buf[:, 1:end-1] .= u.Z_buf[:, 2:end]
    @views du.Z_buf[:, end]     .= z_new
    du.y_last .= y_new

    return du
end


#========================#
#= Step helpers         =#
#========================#

# If a fixed-value override matrix `data` is supplied, copy the non-NaN entries
# from column `t` over the freshly sampled `y_new`.
# No-op fast path when no override matrix was supplied.
_overlay_data!(y_new::AbstractVector, ::Nothing, ::Integer) = y_new

function _overlay_data!(y_new::AbstractVector, data::AbstractMatrix, t::Integer)
    (isempty(data) || t < 1 || t > size(data, 2)) && return y_new
    @inbounds for i ∈ eachindex(y_new)
        v = data[i, t]
        isnan(v) || (y_new[i] = v)
    end
    return y_new
end


#========================#
#= DiscreteProblem      =#
#========================#

# NB: the public `DiscreteProblem(dyn, y0, tspan; ...)` lives in `sciml.jl`
# and extends `SciMLBase.DiscreteProblem` directly. The `build_initial_state`,
# `*_step!`, and `_overlay_data!` helpers above are the shared step-logic
# primitives used by both the SciML path and the DynSys-style
# `DelayDynamicalSystem` path in `system.jl`.
