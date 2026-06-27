## Propagator training constructors ##
#
# Type-specific entry points:
#
#     IndepDataDeltaPropagator(z, y; Δt=[1], vars=…, method=:heteroscedastic, …)
#     IndepDataValuePropagator(z, y; …)
#     JointIndepDataPropagator(z, y; …)
#     IndepPhaseDeltaPropagator(z; Δt=[1], …)
#     IndepPhaseValuePropagator(z; …)
#     JointIndepPhasePropagator(z; …)
#     PCADataDeltaPropagator(z, y; Δt=[1], vars=…, pratio=1.0, …)
#     PCADataValuePropagator(z, y; …)
#     JointPCADataPropagator(z, y; …)
#     PCADeltaPhasePropagator(z; …)
#     PCAValuePhasePropagator(z; …)
#     JointPCAPhasePropagator(z; …)
#
# Backward-compatible aliases:
#     DataDeltaPropagator(z, y; …)    → IndepDataDeltaPropagator(z, y; …)
#     DataValuePropagator(z, y; …)   → IndepDataValuePropagator(z, y; …)
#     JointDataPropagator(z, y; …)   → JointIndepDataPropagator(z, y; …)
#     PhaseDeltaPropagator(z; …)     → IndepPhaseDeltaPropagator(z; …)
#     PhaseValuePropagator(z; …)     → IndepPhaseValuePropagator(z; …)
#     JointPhasePropagator(z; …)     → JointIndepPhasePropagator(z; …)
#
# Convenience dispatcher:
#     Propagator(z, y; prop_mode=:delta/:value/:joint, pca=false, pratio=1.0, …)
#     Propagator(z;    prop_mode=:delta/:value/:joint, pca=false, pratio=1.0, …)
#     Propagator(emb;  prop_mode=:delta/:value/:joint, …)
#


## Shared GP fitting helpers ##

# Normalize method kwarg: Bool → Symbol (backward compat for heteroscedastic=true/false).
_normalize_method(m::Symbol) = m
_normalize_method(m::Bool) = m ? :heteroscedastic : :homoscedastic

# Fit K MIMO GPs (one per lag) for data propagators.
function _fit_data_gps(
        mode::Symbol,          # :delta or :value
        Z::AbstractMatrix,
        Y::AbstractMatrix,
        vars::Vector{Int},
        Δt::Vector{Int};
        method::Symbol,
        pca::Bool,
        pratio::Real,
        kwargs...,
    )
    n = size(Y, 2)
    return [
        begin
            X_l = Z[:, 1:(n - l)]
            Y_l = if mode === :delta
                Y[vars, (1 + l):n] .- Y[vars, 1:(n - l)]   # increments
            else
                Y[vars, (1 + l):n]                           # raw values
            end
            fit(GaussianProcess, X_l, Y_l; method, pca, pratio, kwargs...)
        end
        for l in Δt
    ]
end

# Fit K MIMO GPs for phase propagators.
function _fit_phase_gps(
        mode::Symbol,
        Z::AbstractMatrix,
        Δt::Vector{Int};
        method::Symbol,
        pca::Bool,
        pratio::Real,
        kwargs...,
    )
    n = size(Z, 2)
    return [
        begin
            X_l = Z[:, 1:(n - l)]
            Z_l = if mode === :delta
                Z[:, (1 + l):n] .- Z[:, 1:(n - l)]
            else
                Z[:, (1 + l):n]
            end
            fit(GaussianProcess, X_l, Z_l; method, pca, pratio, kwargs...)
        end
        for l in Δt
    ]
end


## Core data propagator constructors ##

for (TypeName, mode) in (
        (:IndepDataDeltaPropagator, :delta),
        (:IndepDataValuePropagator, :value),
    )
    @eval function $(TypeName)(
            z::_Input,
            y::_Target;
            vars::Union{Int, AbstractVector{Int}, Nothing} = nothing,
            Δt::Union{Int, AbstractVector{Int}} = 1,
            method::Union{Symbol, Bool} = :heteroscedastic,
            θ_init::NamedTuple = NamedTuple(),
            kernel::Kernel = SEKernel(),
            δ::Real = 1.0e-12,
            δ_max::Real = 1.0e-3,
            kwargs...,
        )
        Z = _to_colmajor(z)
        Y = _align_yz(Z, _targets_to_colmajor(y))
        resolved_vars = isnothing(vars) ? collect(1:size(Y, 1)) : sort(unique(collect(Int, vars)))
        Δt_vec = Δt isa Int ? [Δt] : sort(unique(collect(Int, Δt)))
        m = _normalize_method(method)
        gps = _fit_data_gps(
            $(QuoteNode(mode)), Z, Y, resolved_vars, Δt_vec;
            method = m, pca = false, pratio = 1.0,
            θ_init, kernel, δ, δ_max, kwargs...,
        )
        return $(TypeName)(gps, resolved_vars, Δt_vec)
    end
end

# Backward-compatible aliases.
DataDeltaPropagator(z::_Input, y::_Target; kwargs...) = IndepDataDeltaPropagator(z, y; kwargs...)
DataValuePropagator(z::_Input, y::_Target; kwargs...) = IndepDataValuePropagator(z, y; kwargs...)

function JointIndepDataPropagator(z::_Input, y::_Target; kwargs...)
    delta = IndepDataDeltaPropagator(z, y; kwargs...)
    value = IndepDataValuePropagator(z, y; kwargs...)
    return JointIndepDataPropagator(delta, value)
end

# const JointDataPropagator defined in propagator.jl


## Core phase propagator constructors ##

for (TypeName, mode) in (
        (:IndepPhaseDeltaPropagator, :delta),
        (:IndepPhaseValuePropagator, :value),
    )
    @eval function $(TypeName)(
            z::_Input;
            Δt::Union{Int, AbstractVector{Int}} = 1,
            method::Union{Symbol, Bool} = :heteroscedastic,
            θ_init::NamedTuple = NamedTuple(),
            kernel::Kernel = SEKernel(),
            δ::Real = 1.0e-12,
            δ_max::Real = 1.0e-3,
            kwargs...,
        )
        Z = _to_colmajor(z)
        Δt_vec = Δt isa Int ? [Δt] : sort(unique(collect(Int, Δt)))
        m = _normalize_method(method)
        gps = _fit_phase_gps(
            $(QuoteNode(mode)), Z, Δt_vec;
            method = m, pca = false, pratio = 1.0,
            θ_init, kernel, δ, δ_max, kwargs...,
        )
        return $(TypeName)(gps, Δt_vec)
    end
end

# Backward-compatible aliases.
PhaseDeltaPropagator(z::_Input; kwargs...) = IndepPhaseDeltaPropagator(z; kwargs...)
PhaseValuePropagator(z::_Input; kwargs...) = IndepPhaseValuePropagator(z; kwargs...)

function JointIndepPhasePropagator(z::_Input; kwargs...)
    delta = IndepPhaseDeltaPropagator(z; kwargs...)
    value = IndepPhaseValuePropagator(z; kwargs...)
    return JointIndepPhasePropagator(delta, value)
end

# const JointPhasePropagator defined in propagator.jl


## PCA data propagator constructors ##

for (TypeName, mode) in (
        (:PCADataDeltaPropagator, :delta),
        (:PCADataValuePropagator, :value),
    )
    @eval function $(TypeName)(
            z::_Input,
            y::_Target;
            vars::Union{Int, AbstractVector{Int}, Nothing} = nothing,
            Δt::Union{Int, AbstractVector{Int}} = 1,
            method::Union{Symbol, Bool} = :heteroscedastic,
            pratio::Real = 1.0,
            θ_init::NamedTuple = NamedTuple(),
            kernel::Kernel = SEKernel(),
            δ::Real = 1.0e-12,
            δ_max::Real = 1.0e-3,
            kwargs...,
        )
        Z = _to_colmajor(z)
        Y = _align_yz(Z, _targets_to_colmajor(y))
        resolved_vars = isnothing(vars) ? collect(1:size(Y, 1)) : sort(unique(collect(Int, vars)))
        Δt_vec = Δt isa Int ? [Δt] : sort(unique(collect(Int, Δt)))
        m = _normalize_method(method)
        # Degenerate: single variable — PCA is trivial, fall back to Indep.
        if length(resolved_vars) <= 1
            mode_type = $(TypeName) === PCADataDeltaPropagator ?
                IndepDataDeltaPropagator : IndepDataValuePropagator
            gps = _fit_data_gps(
                $(QuoteNode(mode)), Z, Y, resolved_vars, Δt_vec;
                method = m, pca = false, pratio = 1.0,
                θ_init, kernel, δ, δ_max, kwargs...,
            )
            return mode_type(gps, resolved_vars, Δt_vec)
        end
        gps = _fit_data_gps(
            $(QuoteNode(mode)), Z, Y, resolved_vars, Δt_vec;
            method = m, pca = true, pratio,
            θ_init, kernel, δ, δ_max, kwargs...,
        )
        return $(TypeName)(gps, resolved_vars, Δt_vec)
    end
end

function JointPCADataPropagator(
        z::_Input,
        y::_Target;
        vars::Union{Int, AbstractVector{Int}, Nothing} = nothing,
        Δt::Union{Int, AbstractVector{Int}} = 1,
        method::Union{Symbol, Bool} = :heteroscedastic,
        pratio::Real = 1.0,
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = SEKernel(),
        δ::Real = 1.0e-12,
        δ_max::Real = 1.0e-3,
        kwargs...,
    )
    delta = PCADataDeltaPropagator(
        z, y; vars, Δt, method, pratio, θ_init, kernel, δ, δ_max, kwargs...,
    )
    value = PCADataValuePropagator(
        z, y; vars, Δt, method, pratio, θ_init, kernel, δ, δ_max, kwargs...,
    )
    return JointPCADataPropagator(value, delta)
end


## PCA phase propagator constructors ##

for (TypeName, mode) in (
        (:PCADeltaPhasePropagator, :delta),
        (:PCAValuePhasePropagator, :value),
    )
    @eval function $(TypeName)(
            z::_Input;
            Δt::Union{Int, AbstractVector{Int}} = 1,
            method::Union{Symbol, Bool} = :heteroscedastic,
            pratio::Real = 1.0,
            θ_init::NamedTuple = NamedTuple(),
            kernel::Kernel = SEKernel(),
            δ::Real = 1.0e-12,
            δ_max::Real = 1.0e-3,
            kwargs...,
        )
        Z = _to_colmajor(z)
        Δt_vec = Δt isa Int ? [Δt] : sort(unique(collect(Int, Δt)))
        m = _normalize_method(method)
        gps = _fit_phase_gps(
            $(QuoteNode(mode)), Z, Δt_vec;
            method = m, pca = true, pratio,
            θ_init, kernel, δ, δ_max, kwargs...,
        )
        return $(TypeName)(gps, Δt_vec)
    end
end

function JointPCAPhasePropagator(z::_Input; kwargs...)
    value = PCAValuePhasePropagator(z; kwargs...)
    delta = PCADeltaPhasePropagator(z; kwargs...)
    return JointPCAPhasePropagator(value, delta)
end


## Convenience dispatcher ##

"""
    Propagator(z, y; prop_mode=:joint, pca=false, pratio=1.0, …)
    Propagator(z;    prop_mode=:joint, pca=false, pratio=1.0, …)
    Propagator(emb;  prop_mode=:joint, …)

Fit a propagator. `pca=true` selects PCA-based MIMO GPs (all output variables
jointly); `pca=false` (default) trains independent GPs per output. `pratio`
sets the PCA variance-retention threshold (only used when `pca=true`).
"""
function Propagator(
        z::_Input,
        y::_Target;
        prop_mode::Symbol = :joint,
        pca::Bool = false,
        pratio::Real = 1.0,
        kwargs...,
    )
    DeltaType = pca ? PCADataDeltaPropagator  : IndepDataDeltaPropagator
    ValueType = pca ? PCADataValuePropagator  : IndepDataValuePropagator
    JointFn   = pca ? JointPCADataPropagator  : JointIndepDataPropagator

    if prop_mode === :delta
        return DeltaType(z, y; pratio, kwargs...)
    elseif prop_mode === :value
        return ValueType(z, y; pratio, kwargs...)
    elseif prop_mode === :joint
        return JointFn(z, y; pratio, kwargs...)
    else
        throw(ArgumentError("prop_mode must be :delta, :value, or :joint, got $prop_mode"))
    end
end

function Propagator(
        z::_Input;
        prop_mode::Symbol = :joint,
        pca::Bool = false,
        pratio::Real = 1.0,
        kwargs...,
    )
    DeltaType = pca ? PCADeltaPhasePropagator  : IndepPhaseDeltaPropagator
    ValueType = pca ? PCAValuePhasePropagator  : IndepPhaseValuePropagator
    JointFn   = pca ? JointPCAPhasePropagator  : JointIndepPhasePropagator

    if prop_mode === :delta
        return DeltaType(z; pratio, kwargs...)
    elseif prop_mode === :value
        return ValueType(z; pratio, kwargs...)
    elseif prop_mode === :joint
        return JointFn(z; pratio, kwargs...)
    else
        throw(ArgumentError("prop_mode must be :delta, :value, or :joint, got $prop_mode"))
    end
end

"""
    Propagator(emb::Embedding, y; prop_mode=:joint, extend_phase=false, pca=false, …)

Fit a data propagator using the phase coordinates from `emb` and training data `y`.

With `extend_phase=true`, returns an [`IndepExtendedData*Propagator`](@ref) trained on
`vcat(Y_std, Z)`. Not compatible with `pca=true` or `prop_mode=:joint`.
"""
function Propagator(
        emb::Embedding,
        y::_Target;
        prop_mode::Symbol = :joint,
        extend_phase::Bool = false,
        pca::Bool = false,
        pratio::Real = 1.0,
        kwargs...,
    )
    extend_phase || return Propagator(emb.z, y; prop_mode, pca, pratio, kwargs...)

    Z = _to_colmajor(emb.z)
    Y_al = _align_yz(Z, _targets_to_colmajor(y))           # Di × n′
    Y_std = let out = copy(Y_al)
        apply!(out, emb.encoder.std_data, out); out
    end
    Z_ext = vcat(Y_std, Z)                                    # (Di + P) × n′

    if prop_mode === :joint
        delta = ExtendedDataPropagator(IndepDataDeltaPropagator(ColVecs(Z_ext), ColVecs(Y_al); kwargs...))
        value = ExtendedDataPropagator(IndepDataValuePropagator(ColVecs(Z_ext), ColVecs(Y_al); kwargs...))
        return JointIndepExtendedDataPropagator(delta, value)
    end

    PropType = prop_mode === :delta ? IndepDataDeltaPropagator : IndepDataValuePropagator
    return ExtendedDataPropagator(PropType(ColVecs(Z_ext), ColVecs(Y_al); kwargs...))
end

Propagator(emb::Embedding; pca::Bool = false, pratio::Real = 1.0, kwargs...) =
    Propagator(emb.z; pca, pratio, kwargs...)

function JointIndepExtendedDataPropagator(emb::Embedding, y::_Target; kwargs...)
    return Propagator(emb, y; prop_mode = :joint, extend_phase = true, kwargs...)
end
# const JointExtendedDataPropagator defined in propagator.jl
