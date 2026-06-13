#=====================================#
#= Propagator training constructors  =#
#=====================================#
#
# Type-specific entry points (each type carries the rollout mode and family in
# its type signature, so no `method` kwarg is needed):
#
#     DataDeltaPropagator(z, y; Δt=[1], vars=…, heteroscedastic=true, …)
#     DataValuePropagator(z, y; …)
#     JointDataPropagator(z, y; …) — fits both delta + value, returns the joint
#     PhaseDeltaPropagator(z;    Δt=[1], …)
#     PhaseValuePropagator(z;    …)
#     JointPhasePropagator(z;    …)
#
# Convenience dispatcher:
#
#     Propagator(z, y; prop_mode=:delta/:value/:joint, …) → DataPropagator
#     Propagator(z;    prop_mode=:delta/:value/:joint, …) → PhasePropagator
#     Propagator(emb;  prop_mode=:delta/:value/:joint, …) → PhasePropagator
#
# Input conventions (same as Predictor):
#   - StateSpaceSet (preferred, no warning)
#   - ColVecs / RowVecs (preferred, no warning)
#   - AbstractVector{<:AbstractVector} (no warning)
#   - raw AbstractMatrix → ambiguity warning; assumed dims × samples (column-major)
#


# Core: Z and Y are already in (dims × samples) column-major format.
function _fit_data_prop_mat(
        mode::Symbol, Z::AbstractMatrix, Y::AbstractMatrix, vars, Δt,
        heteroscedastic,
        θ_init, kernel, δ, δ_max, progress, kwargs
    )
    dims_data, n = size(Y)
    @assert all(0 .< vars .≤ dims_data)
    vars = vars isa Int ? [vars] : sort(unique(collect(Int, vars)))
    Δt = Δt isa Int ? [Δt] : sort(unique(collect(Int, Δt)))
    progress_outer = length(Δt) == 1 ? false : progress
    progress_inner = progress && !progress_outer

    pm = progress_outer ? Progress(length(Δt)) : nothing
    models = [
        begin
                X_l = Z[:, 1:(n - l)]
                y_l = mode == :delta ? diff(Y[vars, :], l, dims = 2) : Y[vars, (1 + l):n]
                m = _fit_predictor(
                    X_l, y_l;
                    heteroscedastic = heteroscedastic,
                    θ_init = θ_init, kernel = kernel,
                    δ = δ, δ_max = δ_max, progress = progress_inner, kwargs...
                )
                if progress_outer
                    next!(pm)
            end
                m
            end for l in Δt
    ]
    if progress_outer
        finish!(pm)
    end

    PropType = mode == :delta ? DataDeltaPropagator : DataValuePropagator
    return PropType(Predictor(models), vars, Δt)
end

# Public entry for data propagators: coerces inputs to column-major, aligns, then delegates.
# `vars=nothing` means "use all data dimensions" (resolved once Y is available).
function _fit_data_prop(
        mode::Symbol, z::_Input, y::_Target,
        vars::Union{Int, AbstractVector{Int}, Nothing},
        Δt,
        heteroscedastic,
        θ_init, kernel, δ, δ_max, progress, kwargs
    )
    Z = _to_colmajor(z)
    Y = _align_yz(Z, _targets_to_colmajor(y))
    resolved_vars = isnothing(vars) ? (1:size(Y, 1)) : vars
    return _fit_data_prop_mat(
        mode, Z, Y, resolved_vars, Δt,
        heteroscedastic, θ_init, kernel, δ, δ_max, progress, kwargs
    )
end

# Internal workhorse for phase propagators
function _fit_phase_prop(
        mode::Symbol, z::_Input, Δt,
        heteroscedastic,
        θ_init, kernel, δ, δ_max, progress, kwargs
    )
    Z = _to_colmajor(z)
    Δt = Δt isa Int ? [Δt] : sort(unique(collect(Int, Δt)))
    progress_outer = length(Δt) == 1 ? false : progress
    progress_inner = progress && !progress_outer
    n = size(Z, 2)

    pm = progress_outer ? Progress(length(Δt)) : nothing
    models = [
        begin
                X_l = view(Z, :, 1:(n - l))
                y_l = mode == :delta ? diff(Z, l, dims = 2) : view(Z, :, (1 + l):n)
                m = _fit_predictor(
                    X_l, y_l;
                    heteroscedastic = heteroscedastic,
                    θ_init = θ_init, kernel = kernel,
                    δ = δ, δ_max = δ_max, progress = progress_inner, kwargs...
                )
                if progress_outer
                    next!(pm)
            end
                m
            end for l in Δt
    ]
    if progress_outer
        finish!(pm)
    end

    PropType = mode == :delta ? PhaseDeltaPropagator : PhaseValuePropagator
    return PropType(Predictor(models), Δt)
end


#============================#
#= Type-specific entries   =#
#============================#

for (T, mode) in ((:DataDeltaPropagator, :delta), (:DataValuePropagator, :value))
    @eval function $(T)(
            z::_Input,
            y::_Target;
            vars::Union{Int, AbstractVector{Int}, Nothing} = nothing,
            Δt::Union{Int, AbstractVector{Int}} = 1,
            heteroscedastic::Union{Bool, Symbol} = true,
            θ_init::NamedTuple = NamedTuple(),
            kernel::Kernel = SEKernel(),
            δ::Real = 1.0e-12,
            δ_max::Real = 1.0e-3,
            progress::Bool = true,
            kwargs...,
        )
        return _fit_data_prop(
            $(QuoteNode(mode)), z, y, vars, Δt,
            heteroscedastic,
            θ_init, kernel, δ, δ_max, progress, kwargs
        )
    end
end

function JointDataPropagator(
        z::_Input,
        y::_Target;
        kwargs...,
    )
    delta = DataDeltaPropagator(z, y; kwargs...)
    value = DataValuePropagator(z, y; kwargs...)
    return JointDataPropagator(delta, value)
end

for (T, mode) in ((:PhaseDeltaPropagator, :delta), (:PhaseValuePropagator, :value))
    @eval function $(T)(
            z::_Input;
            Δt::Union{Int, AbstractVector{Int}} = 1,
            heteroscedastic::Union{Bool, Symbol} = true,
            θ_init::NamedTuple = NamedTuple(),
            kernel::Kernel = SEKernel(),
            δ::Real = 1.0e-12,
            δ_max::Real = 1.0e-3,
            progress::Bool = true,
            kwargs...,
        )
        return _fit_phase_prop(
            $(QuoteNode(mode)), z, Δt,
            heteroscedastic,
            θ_init, kernel, δ, δ_max, progress, kwargs
        )
    end
end

function JointPhasePropagator(
        z::_Input;
        kwargs...,
    )
    delta = PhaseDeltaPropagator(z; kwargs...)
    value = PhaseValuePropagator(z; kwargs...)
    return JointPhasePropagator(delta, value)
end


#============================#
#= Convenience dispatcher  =#
#============================#

"""
    Propagator(z, y; prop_mode=:joint, …) -> DataPropagator
    Propagator(z;    prop_mode=:joint, …) -> PhasePropagator
    Propagator(emb;  prop_mode=:joint, …) -> PhasePropagator

Fit a propagator. Accepts `StateSpaceSet`, `ColVecs`, `RowVecs`,
`AbstractVector{<:AbstractVector}`, or a raw `AbstractMatrix` (dims × samples,
emits an ambiguity warning). If sample counts of `z` and `y` differ, `y` is
auto-aligned to `z` with a warning.

`prop_mode` selects `:delta`, `:value`, or `:joint`.

To train an [`ExtendedDataPropagator`](@ref) on `vcat(Y_std, Z)` where `Y_std`
is standardized via the encoder, use `Propagator(emb, y; extend_phase=true, …)`.
"""
function Propagator(
        z::_Input,
        y::_Target;
        prop_mode::Symbol = :joint,
        kwargs...,
    )
    if prop_mode == :delta
        return DataDeltaPropagator(z, y; kwargs...)
    elseif prop_mode == :value
        return DataValuePropagator(z, y; kwargs...)
    elseif prop_mode == :joint
        return JointDataPropagator(z, y; kwargs...)
    else
        throw(ArgumentError("prop_mode must be :delta, :value, or :joint, got $prop_mode"))
    end
end

function Propagator(
        z::_Input;
        prop_mode::Symbol = :joint,
        kwargs...,
    )
    if prop_mode == :delta
        return PhaseDeltaPropagator(z; kwargs...)
    elseif prop_mode == :value
        return PhaseValuePropagator(z; kwargs...)
    elseif prop_mode == :joint
        return JointPhasePropagator(z; kwargs...)
    else
        throw(ArgumentError("prop_mode must be :delta, :value, or :joint, got $prop_mode"))
    end
end

"""
    Propagator(emb::Embedding, y; prop_mode=:joint, extend_phase=false, …)

Fit a data propagator using the phase coordinates from `emb` and training data
`y`. `y` is auto-aligned to `emb.z`; a warning fires if sample counts differ.

With `extend_phase=false` (default), delegates to `Propagator(emb.z, y; prop_mode=:joint, …)`.

With `extend_phase=true`, returns an [`ExtendedDataPropagator`](@ref) trained on
`vcat(Y_std, Z)` where `Y_std` is `y` standardised by the encoder's `std_data`
stage — matching what [`predict_step_extended!`](@ref) produces at inference
time. Not supported with `prop_mode=:joint`.
"""
function Propagator(
        emb::Embedding,
        y::_Target;
        prop_mode::Symbol = :joint,
        extend_phase::Bool = false,
        kwargs...,
    )
    extend_phase || return Propagator(emb.z, y; prop_mode, kwargs...)

    Z = _to_colmajor(emb.z)
    Y_al = _align_yz(Z, _targets_to_colmajor(y))           # Di × n′
    Y_std = let out = copy(Y_al)
        apply!(out, emb.encoder.std_data, out); out
    end
    Z_ext = vcat(Y_std, Z)                                    # (Di + P) × n′

    if prop_mode == :joint
        delta = ExtendedDataPropagator(DataDeltaPropagator(ColVecs(Z_ext), ColVecs(Y_al); kwargs...))
        value = ExtendedDataPropagator(DataValuePropagator(ColVecs(Z_ext), ColVecs(Y_al); kwargs...))
        return JointExtendedDataPropagator(delta, value)
    end

    PropType = prop_mode == :delta ? DataDeltaPropagator : DataValuePropagator
    return ExtendedDataPropagator(PropType(ColVecs(Z_ext), ColVecs(Y_al); kwargs...))
end

"""
    Propagator(emb::Embedding; prop_mode=:joint, …) -> PhasePropagator

Fit a phase propagator from an `Embedding`. Equivalent to
`Propagator(emb.z; prop_mode, …)`.
"""
Propagator(emb::Embedding; kwargs...) = Propagator(emb.z; kwargs...)

function JointExtendedDataPropagator(
        emb::Embedding,
        y::_Target;
        kwargs...,
    )
    return Propagator(emb, y; prop_mode = :joint, extend_phase = true, kwargs...)
end
