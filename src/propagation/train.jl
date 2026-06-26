## Propagator training constructors ##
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


## Type-specific entries ##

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


## Convenience dispatcher ##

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
        vars_pca::Union{Nothing, AbstractVector{Int}} = nothing,
        vars_prop::Union{Nothing, AbstractVector{Int}} = nothing,
        pratio::Real = 1.0,
        kwargs...,
    )
    if !isnothing(vars_pca)
        if prop_mode == :delta
            return PCADeltaPropagator(z, y; vars_prop, vars_pca, pratio, kwargs...)
        elseif prop_mode == :value
            return PCAValuePropagator(z, y; vars_prop, vars_pca, pratio, kwargs...)
        elseif prop_mode == :joint
            return JointPCAPropagator(z, y; vars_prop, vars_pca, pratio, kwargs...)
        else
            throw(ArgumentError("prop_mode must be :delta, :value, or :joint, got $prop_mode"))
        end
    end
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
        pca_phase::Bool = false,
        pratio::Real = 1.0,
        kwargs...,
    )
    if pca_phase
        if prop_mode == :delta
            return PCADeltaPhasePropagator(z; pratio, kwargs...)
        elseif prop_mode == :value
            return PCAValuePhasePropagator(z; pratio, kwargs...)
        elseif prop_mode == :joint
            return JointPCAPhasePropagator(z; pratio, kwargs...)
        else
            throw(ArgumentError("prop_mode must be :delta, :value, or :joint, got $prop_mode"))
        end
    end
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
        vars_pca::Union{Nothing, AbstractVector{Int}} = nothing,
        vars_prop::Union{Nothing, AbstractVector{Int}} = nothing,
        pratio::Real = 1.0,
        kwargs...,
    )
    extend_phase || return Propagator(emb.z, y; prop_mode, vars_pca, vars_prop, pratio, kwargs...)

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
Propagator(emb::Embedding; pca_phase::Bool = false, pratio::Real = 1.0, kwargs...) =
    Propagator(emb.z; pca_phase, pratio, kwargs...)

function JointExtendedDataPropagator(
        emb::Embedding,
        y::_Target;
        kwargs...,
    )
    return Propagator(emb, y; prop_mode = :joint, extend_phase = true, kwargs...)
end


## PCA propagator training ##

function _fit_pca(Ỹ::AbstractMatrix{T}, pratio::Real) where {T}
    Dpca = size(Ỹ, 1)
    pca = fit(PCA, Ỹ; mean = 0, maxoutdim = Dpca)
    λ = principalvars(pca)
    W_full = projection(pca)                             # Dpca × Dpca
    cum = cumsum(λ) ./ sum(λ)
    R = something(findfirst(≥(T(pratio)), T.(cum)), Dpca)
    return W_full, W_full[:, 1:R], λ[R + 1:end], R
end

function _fit_pca_data_prop(
        ::Type{M},
        Z::AbstractMatrix{T},
        Y::AbstractMatrix{T},
        vars_pca::Vector{Int},
        vars_indep::Vector{Int},
        Δt::Vector{Int},
        pratio::Real,
        heteroscedastic, θ_init, kernel, δ, δ_max, progress, kwargs,
    ) where {M <: PropMode, T}
    n = size(Y, 2)
    Y_p = Y[vars_pca, :]                                # Dpca × n
    progress_inner = progress && length(Δt) == 1

    if M === ValueMode
        std_target = StatsBase.fit(ZScoreTransform, Y_p; dims = 2)
        Ỹ = StatsBase.transform(std_target, Y_p)
        W_full, W_r, λ_res, R = _fit_pca(Ỹ, pratio)
        C = W_r' * Ỹ                                    # R × n
        models_pca = [
            _fit_predictor(
                Z[:, 1:n - l], C[:, 1 + l:n];
                heteroscedastic = heteroscedastic, θ_init = θ_init, kernel = kernel,
                δ = δ, δ_max = δ_max, progress = progress_inner, kwargs...,
            ) for l in Δt
        ]
    else   # DeltaMode
        ΔY_p = diff(Y_p, dims = 2)                      # Dpca × (n-1), lag-1 differences
        std_target = StatsBase.fit(ZScoreTransform, ΔY_p; dims = 2)
        ΔỸ = StatsBase.transform(std_target, ΔY_p)
        W_full, W_r, λ_res, R = _fit_pca(ΔỸ, pratio)
        models_pca = [
            begin
                ΔY_p_l = Y_p[:, 1 + l:n] .- Y_p[:, 1:n - l]
                C_l = W_r' * StatsBase.transform(std_target, ΔY_p_l)
                _fit_predictor(
                    Z[:, 1:n - l], C_l;
                    heteroscedastic = heteroscedastic, θ_init = θ_init, kernel = kernel,
                    δ = δ, δ_max = δ_max, progress = progress_inner, kwargs...,
                )
            end for l in Δt
        ]
    end

    inner_pca = DataValuePropagator(Predictor(models_pca), collect(1:R), Δt)

    inner_indep = if isempty(vars_indep)
        nothing
    else
        mode_sym = M === DeltaMode ? :delta : :value
        _fit_data_prop_mat(
            mode_sym, Z, Y, vars_indep, Δt,
            heteroscedastic, θ_init, kernel, δ, δ_max, progress, kwargs,
        )
    end

    return PCAPropagator(M, std_target, W_full, λ_res, inner_pca, inner_indep, vars_pca, vars_indep, Δt)
end

function _fit_pca_phase_prop(
        ::Type{M},
        Z::AbstractMatrix{T},
        Δt::Vector{Int},
        pratio::Real,
        heteroscedastic, θ_init, kernel, δ, δ_max, progress, kwargs,
    ) where {M <: PropMode, T}
    n = size(Z, 2)
    progress_inner = progress && length(Δt) == 1

    if M === ValueMode
        std_target = StatsBase.fit(ZScoreTransform, Z; dims = 2)
        Z̃ = StatsBase.transform(std_target, Z)
        W_full, W_r, λ_res, R = _fit_pca(Z̃, pratio)
        C = W_r' * Z̃                                    # R × n
        models_inner = [
            _fit_predictor(
                Z[:, 1:n - l], C[:, 1 + l:n];
                heteroscedastic = heteroscedastic, θ_init = θ_init, kernel = kernel,
                δ = δ, δ_max = δ_max, progress = progress_inner, kwargs...,
            ) for l in Δt
        ]
    else   # DeltaMode
        ΔZ = diff(Z, dims = 2)                          # P × (n-1)
        std_target = StatsBase.fit(ZScoreTransform, ΔZ; dims = 2)
        ΔZ̃ = StatsBase.transform(std_target, ΔZ)
        W_full, W_r, λ_res, R = _fit_pca(ΔZ̃, pratio)
        models_inner = [
            begin
                ΔZ_l = Z[:, 1 + l:n] .- Z[:, 1:n - l]
                C_l = W_r' * StatsBase.transform(std_target, ΔZ_l)
                _fit_predictor(
                    Z[:, 1:n - l], C_l;
                    heteroscedastic = heteroscedastic, θ_init = θ_init, kernel = kernel,
                    δ = δ, δ_max = δ_max, progress = progress_inner, kwargs...,
                )
            end for l in Δt
        ]
    end

    inner = DataValuePropagator(Predictor(models_inner), collect(1:R), Δt)
    return PCAPhasePropagator(M, std_target, W_full, λ_res, inner, Δt)
end

for (TypeName, ModeType) in ((:PCADeltaPropagator, :DeltaMode), (:PCAValuePropagator, :ValueMode))
    @eval function $(TypeName)(
            z::_Input,
            y::_Target;
            vars_prop::Union{Nothing, AbstractVector{Int}} = nothing,
            vars_pca::Union{Nothing, AbstractVector{Int}} = nothing,
            Δt::Union{Int, AbstractVector{Int}} = 1,
            pratio::Real = 1.0,
            heteroscedastic::Union{Bool, Symbol} = true,
            θ_init::NamedTuple = NamedTuple(),
            kernel::Kernel = SEKernel(),
            δ::Real = 1.0e-12,
            δ_max::Real = 1.0e-3,
            progress::Bool = true,
            kwargs...,
        )
        Z = _to_colmajor(z)
        Y = _align_yz(Z, _targets_to_colmajor(y))
        Di = size(Y, 1)
        Δt_vec = Δt isa Int ? [Δt] : sort(unique(collect(Int, Δt)))
        vp = isnothing(vars_prop) ? collect(1:Di) : sort(unique(collect(Int, vars_prop)))
        vc = isnothing(vars_pca) ? vp : sort(unique(collect(Int, vars_pca)))
        vi = sort(setdiff(vp, vc))
        return _fit_pca_data_prop(
            $(ModeType), Z, Y, vc, vi, Δt_vec, pratio,
            heteroscedastic, θ_init, kernel, δ, δ_max, progress, kwargs,
        )
    end
end

function JointPCAPropagator(
        z::_Input,
        y::_Target;
        vars_prop::Union{Nothing, AbstractVector{Int}} = nothing,
        vars_pca::Union{Nothing, AbstractVector{Int}} = nothing,
        Δt::Union{Int, AbstractVector{Int}} = 1,
        pratio::Real = 1.0,
        heteroscedastic::Union{Bool, Symbol} = true,
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = SEKernel(),
        δ::Real = 1.0e-12,
        δ_max::Real = 1.0e-3,
        progress::Bool = true,
        kwargs...,
    )
    Z = _to_colmajor(z)
    Y = _align_yz(Z, _targets_to_colmajor(y))
    Di = size(Y, 1)
    Δt_vec = Δt isa Int ? [Δt] : sort(unique(collect(Int, Δt)))
    vp = isnothing(vars_prop) ? collect(1:Di) : sort(unique(collect(Int, vars_prop)))
    vc = isnothing(vars_pca) ? vp : sort(unique(collect(Int, vars_pca)))
    vi = sort(setdiff(vp, vc))
    # Fit val/del PCA propagators for vars_pca only (no inner_indep — handled below)
    val_prop = _fit_pca_data_prop(
        ValueMode, Z, Y, vc, Int[], Δt_vec, pratio,
        heteroscedastic, θ_init, kernel, δ, δ_max, progress, kwargs,
    )
    del_prop = _fit_pca_data_prop(
        DeltaMode, Z, Y, vc, Int[], Δt_vec, pratio,
        heteroscedastic, θ_init, kernel, δ, δ_max, progress, kwargs,
    )
    inner_indep = if isempty(vi)
        nothing
    else
        JointDataPropagator(
            DataDeltaPropagator(ColVecs(Z), ColVecs(Y); vars = vi, Δt = Δt_vec,
                                heteroscedastic = heteroscedastic, θ_init = θ_init,
                                kernel = kernel, δ = δ, δ_max = δ_max, progress = progress, kwargs...),
            DataValuePropagator(ColVecs(Z), ColVecs(Y); vars = vi, Δt = Δt_vec,
                                heteroscedastic = heteroscedastic, θ_init = θ_init,
                                kernel = kernel, δ = δ, δ_max = δ_max, progress = progress, kwargs...),
        )
    end
    return JointPCAPropagator(val_prop, del_prop, inner_indep, vc, vi)
end

for (TypeName, ModeType) in ((:PCADeltaPhasePropagator, :DeltaMode), (:PCAValuePhasePropagator, :ValueMode))
    @eval function $(TypeName)(
            z::_Input;
            Δt::Union{Int, AbstractVector{Int}} = 1,
            pratio::Real = 1.0,
            heteroscedastic::Union{Bool, Symbol} = true,
            θ_init::NamedTuple = NamedTuple(),
            kernel::Kernel = SEKernel(),
            δ::Real = 1.0e-12,
            δ_max::Real = 1.0e-3,
            progress::Bool = true,
            kwargs...,
        )
        Z = _to_colmajor(z)
        Δt_vec = Δt isa Int ? [Δt] : sort(unique(collect(Int, Δt)))
        return _fit_pca_phase_prop(
            $(ModeType), Z, Δt_vec, pratio,
            heteroscedastic, θ_init, kernel, δ, δ_max, progress, kwargs,
        )
    end
end

function JointPCAPhasePropagator(
        z::_Input;
        kwargs...,
    )
    val_prop = PCAValuePhasePropagator(z; kwargs...)
    del_prop = PCADeltaPhasePropagator(z; kwargs...)
    return JointPCAPhasePropagator(val_prop, del_prop)
end
