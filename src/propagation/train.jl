#=====================#
#= Utility functions =#
#=====================#

Base.diff(A::AbstractVector{<:Real}, n::Int=1) = A[1+n:end] - A[1:end-n]
Base.diff(A::AbstractMatrix{<:Real}, n::Int=1; dims::Int) = begin
    @assert dims ∈ [1, 2]
    isone(dims) ? A[1+n:end, :] .- A[1:end-n, :] : A[:, 1+n:end] .- A[:, 1:end-n]
end


#=====================================#
#= Propagator training constructors  =#
#=====================================#
#
# Type-specific entry points (each type carries the rollout mode and family in
# its type signature, so no `method` kwarg is needed):
#
#     DataDeltaPropagator(Z, Y; Δt=[1], vars=…, heteroscedastic=true, …)
#     DataValuePropagator(Z, Y; …)
#     JointDataPropagator(Z, Y; …) — fits both delta + value, returns the joint
#     PhaseDeltaPropagator(Z;    Δt=[1], …)
#     PhaseValuePropagator(Z;    …)
#     JointPhasePropagator(Z;    …)
#
# Convenience dispatcher:
#
#     Propagator(Z, Y; method=:delta/:value/:joint, …) → DataPropagator
#     Propagator(Z;    method=:delta/:value/:joint, …) → PhasePropagator
#
# Input conventions (same as Predictor):
#   - StateSpaceSet (preferred, no warning)
#   - ColVecs / RowVecs (preferred, no warning)
#   - AbstractVector{<:AbstractVector} (no warning)
#   - raw AbstractMatrix → ambiguity warning; assumed dims × samples (column-major)
#
# Previously _dimsxsamples was used here (assumed samples×dims, silently transposed).
# That has been replaced by _inputs_to_colmajor / _targets_to_colmajor which follow
# the predictors/ convention and warn on raw AbstractMatrix.


# Core: Zmat and Ymat are already in (dims × samples) column-major format.
function _fit_data_prop_mat(mode::Symbol, Zmat::AbstractMatrix, Ymat::AbstractMatrix, vars, Δt,
                             heteroscedastic,
                             θ_init, kernel, δ, δ_max, progress, kwargs)
    dims_data, n = size(Ymat)
    @assert all(0 .< vars .≤ dims_data)
    vars = vars isa Int ? [vars] : sort(unique(collect(Int, vars)))
    Δt   = Δt   isa Int ? [Δt]   : sort(unique(collect(Int, Δt)))
    progress_outer = length(Δt) == 1 ? false : progress
    progress_inner = progress && !progress_outer

    pm = progress_outer ? Progress(length(Δt)) : nothing
    models = [begin
        X_l = Zmat[:, 1:n-l]
        y_l = mode == :delta ? diff(Ymat[vars, :], l, dims=2) : Ymat[vars, 1+l:n]
        m = _fit_predictor(X_l, y_l;
                           heteroscedastic=heteroscedastic,
                           θ_init=θ_init, kernel=kernel,
                           δ=δ, δ_max=δ_max, progress=progress_inner, kwargs...)
        if progress_outer next!(pm) end
        m
    end for l ∈ Δt]
    if progress_outer finish!(pm) end

    PropType = mode == :delta ? DataDeltaPropagator : DataValuePropagator
    return PropType(Predictor(models), vars, Δt)
end

# Align Ymat (dims×N) to Zmat (dims×N): warn if sizes differ, throw if Y shorter.
function _align_yz(Zmat::AbstractMatrix, Ymat::AbstractMatrix)
    n_z = size(Zmat, 2)
    n_y = size(Ymat, 2)
    n_y == n_z && return Ymat
    n_y < n_z  && throw(DimensionMismatch(
        "Y has $n_y samples but Z has $n_z; need at least as many Y samples as phase points"
    ))
    @warn "Y has $n_y samples but Z has $n_z; using the last $n_z Y samples."
    return Ymat[:, end - n_z + 1 : end]
end

# Public entry for data propagators: coerces inputs to column-major, aligns, then delegates.
# `vars=nothing` means "use all data dimensions" (resolved once Ymat is available).
function _fit_data_prop(mode::Symbol, Z::_XInput, Y::_YInput,
                        vars::Union{Int, AbstractVector{Int}, Nothing},
                        Δt,
                        heteroscedastic,
                        θ_init, kernel, δ, δ_max, progress, kwargs)
    Zmat = _inputs_to_colmajor(Z)
    Ymat = _align_yz(Zmat, _targets_to_colmajor(Y))
    resolved_vars = isnothing(vars) ? (1:size(Ymat, 1)) : vars
    return _fit_data_prop_mat(mode, Zmat, Ymat, resolved_vars, Δt,
                              heteroscedastic, θ_init, kernel, δ, δ_max, progress, kwargs)
end

# Internal workhorse for phase propagators
function _fit_phase_prop(mode::Symbol, Z::_XInput, Δt,
                         heteroscedastic,
                         θ_init, kernel, δ, δ_max, progress, kwargs)
    Zmat = _inputs_to_colmajor(Z)
    Δt = Δt isa Int ? [Δt] : sort(unique(collect(Int, Δt)))
    progress_outer = length(Δt) == 1 ? false : progress
    progress_inner = progress && !progress_outer
    n = size(Zmat, 2)

    pm = progress_outer ? Progress(length(Δt)) : nothing
    models = [begin
        X_l = view(Zmat, :, 1:n-l)
        y_l = mode == :delta ? diff(Zmat, l, dims=2) : view(Zmat, :, 1+l:n)
        m = _fit_predictor(X_l, y_l;
                           heteroscedastic=heteroscedastic,
                           θ_init=θ_init, kernel=kernel,
                           δ=δ, δ_max=δ_max, progress=progress_inner, kwargs...)
        if progress_outer next!(pm) end
        m
    end for l ∈ Δt]
    if progress_outer finish!(pm) end

    PropType = mode == :delta ? PhaseDeltaPropagator : PhaseValuePropagator
    return PropType(Predictor(models), Δt)
end


#============================#
#= Type-specific entries   =#
#============================#

for (T, mode) ∈ ((:DataDeltaPropagator, :delta), (:DataValuePropagator, :value))
    @eval function $(T)(
        Z::_XInput,
        Y::_YInput;
        vars::Union{Int, AbstractVector{Int}, Nothing} = nothing,
        Δt::Union{Int, AbstractVector{Int}}   = 1,
        heteroscedastic::Union{Bool, Symbol}  = true,
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = SEKernel(),
        δ::Real = 1e-12,
        δ_max::Real = 1e-3,
        progress::Bool = true,
        kwargs...,
    )
        return _fit_data_prop($(QuoteNode(mode)), Z, Y, vars, Δt,
                              heteroscedastic,
                              θ_init, kernel, δ, δ_max, progress, kwargs)
    end
end

function JointDataPropagator(
    Z::_XInput,
    Y::_YInput;
    kwargs...,
)
    delta = DataDeltaPropagator(Z, Y; kwargs...)
    value = DataValuePropagator(Z, Y; kwargs...)
    return JointDataPropagator(delta, value)
end

for (T, mode) ∈ ((:PhaseDeltaPropagator, :delta), (:PhaseValuePropagator, :value))
    @eval function $(T)(
        Z::_XInput;
        Δt::Union{Int, AbstractVector{Int}} = 1,
        heteroscedastic::Union{Bool, Symbol} = true,
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = SEKernel(),
        δ::Real = 1e-12,
        δ_max::Real = 1e-3,
        progress::Bool = true,
        kwargs...,
    )
        return _fit_phase_prop($(QuoteNode(mode)), Z, Δt,
                               heteroscedastic,
                               θ_init, kernel, δ, δ_max, progress, kwargs)
    end
end

function JointPhasePropagator(
    Z::_XInput;
    kwargs...,
)
    delta = PhaseDeltaPropagator(Z; kwargs...)
    value = PhaseValuePropagator(Z; kwargs...)
    return JointPhasePropagator(delta, value)
end


#============================#
#= Convenience dispatcher  =#
#============================#

"""
    Propagator(Z, Y; method=:delta, …) -> DataPropagator
    Propagator(Z;    method=:delta, …) -> PhasePropagator

Fit a propagator. Accepts `StateSpaceSet`, `ColVecs`, `RowVecs`,
`AbstractVector{<:AbstractVector}`, or a raw `AbstractMatrix` (dims × samples,
emits an ambiguity warning). If sample counts of Z and Y differ, Y is
auto-aligned to Z with a warning.

`method` selects `:delta`, `:value`, or `:joint`.

To train an [`ExtendedDataPropagator`](@ref) on `vcat(Y_std, Z)` where `Y_std`
is standardized via the encoder, use `Propagator(emb, Y; extend=true, …)`.
"""
function Propagator(
    Z::_XInput,
    Y::_YInput;
    method::Symbol = :delta,
    kwargs...,
)
    if method == :delta
        return DataDeltaPropagator(Z, Y; kwargs...)
    elseif method == :value
        return DataValuePropagator(Z, Y; kwargs...)
    elseif method == :joint
        return JointDataPropagator(Z, Y; kwargs...)
    else
        throw(ArgumentError("method must be :delta, :value, or :joint, got $method"))
    end
end

function Propagator(
    Z::_XInput;
    method::Symbol = :delta,
    kwargs...,
)
    if method == :delta
        return PhaseDeltaPropagator(Z; kwargs...)
    elseif method == :value
        return PhaseValuePropagator(Z; kwargs...)
    elseif method == :joint
        return JointPhasePropagator(Z; kwargs...)
    else
        throw(ArgumentError("method must be :delta, :value, or :joint, got $method"))
    end
end

"""
    Propagator(emb::Embedding, Y; method=:delta, extend=false, …)

Fit a data propagator using the phase coordinates from `emb` and training data
`Y`. `Y` is auto-aligned to `emb.z`; a warning fires if sample counts differ.

With `extend=false` (default), delegates to `Propagator(emb.z, Y; method, …)`.

With `extend=true`, returns an [`ExtendedDataPropagator`](@ref) trained on
`vcat(Y_std, Z)` where `Y_std` is `Y` standardised by the encoder's `std_data`
stage — matching what [`transform_step_extended!`](@ref) produces at inference
time. Not supported with `method=:joint`.
"""
function Propagator(
    emb::Embedding,
    Y::_YInput;
    method::Symbol = :delta,
    extend::Bool   = false,
    kwargs...,
)
    extend || return Propagator(emb.z, Y; method, kwargs...)

    Zmat  = _inputs_to_colmajor(emb.z)
    Y_al  = _align_yz(Zmat, _targets_to_colmajor(Y))           # Di × n′
    Y_std = let out = copy(Y_al); apply!(out, emb.encoder.std_data, out); out; end
    Z_ext = vcat(Y_std, Zmat)                                    # (Di + P) × n′

    if method == :joint
        delta = ExtendedDataPropagator(DataDeltaPropagator(ColVecs(Z_ext), ColVecs(Y_al); kwargs...))
        value = ExtendedDataPropagator(DataValuePropagator(ColVecs(Z_ext), ColVecs(Y_al); kwargs...))
        return JointExtendedDataPropagator(delta, value)
    end

    PropType = method == :delta ? DataDeltaPropagator : DataValuePropagator
    return ExtendedDataPropagator(PropType(ColVecs(Z_ext), ColVecs(Y_al); kwargs...))
end

function JointExtendedDataPropagator(
    emb::Embedding,
    Y::_YInput;
    kwargs...,
)
    return Propagator(emb, Y; method=:joint, extend=true, kwargs...)
end
