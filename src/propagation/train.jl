## Propagator training constructors ##
#
# Type-specific entry points:
#
#     IndepDataDeltaPropagator(z, y; Δt=[1], vars=…, heteroscedastic=true, …)
#     IndepDataValuePropagator(z, y; …)
#     JointIndepDataPropagator(z, y; …)
#     IndepPhaseDeltaPropagator(z; Δt=[1], …)
#     IndepPhaseValuePropagator(z; …)
#     JointIndepPhasePropagator(z; …)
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
#     Propagator(z, y; prop_mode=:delta/:value/:joint, vars_pca=false/true/[1,2], …)
#     Propagator(z;    prop_mode=:delta/:value/:joint, pca_phase=false/true, …)
#     Propagator(emb;  prop_mode=:delta/:value/:joint, …)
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

    PropType = mode == :delta ? IndepDataDeltaPropagator : IndepDataValuePropagator
    return PropType(Predictor(models), vars, Δt)
end

# Public entry for data propagators: coerces inputs to column-major, aligns, then delegates.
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

    PropType = mode == :delta ? IndepPhaseDeltaPropagator : IndepPhaseValuePropagator
    return PropType(Predictor(models), Δt)
end


## Type-specific entries ##

for (T, mode) in ((:IndepDataDeltaPropagator, :delta), (:IndepDataValuePropagator, :value))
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

# Backward-compatible aliases.
for (Alias, Impl) in ((:DataDeltaPropagator, :IndepDataDeltaPropagator), (:DataValuePropagator, :IndepDataValuePropagator))
    @eval $(Alias)(z::_Input, y::_Target; kwargs...) = $(Impl)(z, y; kwargs...)
end

function JointIndepDataPropagator(
        z::_Input,
        y::_Target;
        kwargs...,
    )
    delta = IndepDataDeltaPropagator(z, y; kwargs...)
    value = IndepDataValuePropagator(z, y; kwargs...)
    return JointIndepDataPropagator(delta, value)
end

# const JointDataPropagator = JointIndepDataPropagator already handles calling JointDataPropagator(z, y; ...)

for (T, mode) in ((:IndepPhaseDeltaPropagator, :delta), (:IndepPhaseValuePropagator, :value))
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

# Backward-compatible aliases.
for (Alias, Impl) in ((:PhaseDeltaPropagator, :IndepPhaseDeltaPropagator), (:PhaseValuePropagator, :IndepPhaseValuePropagator))
    @eval $(Alias)(z::_Input; kwargs...) = $(Impl)(z; kwargs...)
end

function JointIndepPhasePropagator(
        z::_Input;
        kwargs...,
    )
    delta = IndepPhaseDeltaPropagator(z; kwargs...)
    value = IndepPhaseValuePropagator(z; kwargs...)
    return JointIndepPhasePropagator(delta, value)
end

# const JointPhasePropagator = JointIndepPhasePropagator already handles calling JointPhasePropagator(z; ...)


## Convenience dispatcher ##

"""
    Propagator(z, y; prop_mode=:joint, vars_pca=false, vars_prop=nothing, pratio=1.0, …)
    Propagator(z;    prop_mode=:joint, pca_phase=false, pratio=1.0, …)
    Propagator(emb;  prop_mode=:joint, …)

Fit a propagator. `vars_pca` controls PCA-based correlated prediction:
- `false` (default): independent GPs for each variable
- `true`: PCA on all `vars_prop` dimensions
- `AbstractVector{Int}` (e.g. `2:4`): PCA on the specified variable indices

`prop_mode` selects `:delta`, `:value`, or `:joint`.
"""
function Propagator(
        z::_Input,
        y::_Target;
        prop_mode::Symbol = :joint,
        vars_pca::Union{Bool, AbstractVector{Int}} = false,
        vars_prop::Union{Nothing, AbstractVector{Int}} = nothing,
        pratio::Real = 1.0,
        kwargs...,
    )
    if vars_pca !== false
        if prop_mode == :delta
            return PCADataDeltaPropagator(z, y; vars_prop, vars_pca, pratio, kwargs...)
        elseif prop_mode == :value
            return PCADataValuePropagator(z, y; vars_prop, vars_pca, pratio, kwargs...)
        elseif prop_mode == :joint
            return JointPCADataPropagator(z, y; vars_prop, vars_pca, pratio, kwargs...)
        else
            throw(ArgumentError("prop_mode must be :delta, :value, or :joint, got $prop_mode"))
        end
    end
    if prop_mode == :delta
        return IndepDataDeltaPropagator(z, y; kwargs...)
    elseif prop_mode == :value
        return IndepDataValuePropagator(z, y; kwargs...)
    elseif prop_mode == :joint
        return JointIndepDataPropagator(z, y; kwargs...)
    else
        throw(ArgumentError("prop_mode must be :delta, :value, or :joint, got $prop_mode"))
    end
end

function Propagator(
        z::_Input;
        prop_mode::Symbol = :joint,
        pca_phase::Bool = false,
        pratio::Real = 1.0,
        vars_pca::Union{Bool, AbstractVector{Int}} = false,   # declared but ignored for phase
        vars_prop::Union{Nothing, AbstractVector{Int}} = nothing,  # declared but ignored for phase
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
        return IndepPhaseDeltaPropagator(z; kwargs...)
    elseif prop_mode == :value
        return IndepPhaseValuePropagator(z; kwargs...)
    elseif prop_mode == :joint
        return JointIndepPhasePropagator(z; kwargs...)
    else
        throw(ArgumentError("prop_mode must be :delta, :value, or :joint, got $prop_mode"))
    end
end

"""
    Propagator(emb::Embedding, y; prop_mode=:joint, extend_phase=false, vars_pca=false, …)

Fit a data propagator using the phase coordinates from `emb` and training data `y`.

With `extend_phase=true`, returns an [`IndepExtendedData*Propagator`](@ref) trained on
`vcat(Y_std, Z)`. Not supported with `prop_mode=:joint`.
"""
function Propagator(
        emb::Embedding,
        y::_Target;
        prop_mode::Symbol = :joint,
        extend_phase::Bool = false,
        vars_pca::Union{Bool, AbstractVector{Int}} = false,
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
        delta = ExtendedDataPropagator(IndepDataDeltaPropagator(ColVecs(Z_ext), ColVecs(Y_al); kwargs...))
        value = ExtendedDataPropagator(IndepDataValuePropagator(ColVecs(Z_ext), ColVecs(Y_al); kwargs...))
        return JointIndepExtendedDataPropagator(delta, value)
    end

    PropType = prop_mode == :delta ? IndepDataDeltaPropagator : IndepDataValuePropagator
    return ExtendedDataPropagator(PropType(ColVecs(Z_ext), ColVecs(Y_al); kwargs...))
end

"""
    Propagator(emb::Embedding; prop_mode=:joint, pca_phase=false, …) -> PhasePropagator

Fit a phase propagator from an `Embedding`.
"""
Propagator(emb::Embedding; pca_phase::Bool = false, pratio::Real = 1.0,
           vars_pca::Union{Bool, AbstractVector{Int}} = false,
           vars_prop::Union{Nothing, AbstractVector{Int}} = nothing, kwargs...) =
    Propagator(emb.z; pca_phase, pratio, kwargs...)

function JointIndepExtendedDataPropagator(
        emb::Embedding,
        y::_Target;
        kwargs...,
    )
    return Propagator(emb, y; prop_mode = :joint, extend_phase = true, kwargs...)
end
# const JointExtendedDataPropagator = JointIndepExtendedDataPropagator already handles this alias.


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
        ::Type{PropT},
        Z::AbstractMatrix{T},
        Y::AbstractMatrix{T},
        vars_pca::Vector{Int},
        vars_indep::Vector{Int},
        Δt::Vector{Int},
        pratio::Real,
        heteroscedastic, θ_init, kernel, δ, δ_max, progress, kwargs,
    ) where {PropT, T}
    n = size(Y, 2)
    Y_p = Y[vars_pca, :]                                # Dpca × n
    progress_inner = progress && length(Δt) == 1

    is_delta = PropT === PCADataDeltaPropagator
    if !is_delta   # ValueMode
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

    pca_inner = IndepDataValuePropagator(Predictor(models_pca), collect(1:R), Δt)

    indep = if isempty(vars_indep)
        nothing
    else
        mode_sym = is_delta ? :delta : :value
        _fit_data_prop_mat(
            mode_sym, Z, Y, vars_indep, Δt,
            heteroscedastic, θ_init, kernel, δ, δ_max, progress, kwargs,
        )
    end

    return PropT(std_target, W_full, λ_res, pca_inner, indep, vars_pca, vars_indep, Δt)
end

function _fit_pca_phase_prop(
        ::Type{PropT},
        Z::AbstractMatrix{T},
        Δt::Vector{Int},
        pratio::Real,
        heteroscedastic, θ_init, kernel, δ, δ_max, progress, kwargs,
    ) where {PropT, T}
    n = size(Z, 2)
    progress_inner = progress && length(Δt) == 1

    is_delta = PropT === PCADeltaPhasePropagator
    if !is_delta   # ValueMode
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

    pca_inner = IndepDataValuePropagator(Predictor(models_inner), collect(1:R), Δt)
    return PropT(std_target, W_full, λ_res, pca_inner, Δt)
end

# Shared kwarg resolution for PCA data constructors.
function _resolve_pca_vars(Di, vars_prop, vars_pca)
    vp = isnothing(vars_prop) ? collect(1:Di) : sort(unique(collect(Int, vars_prop)))
    vc = vars_pca === true ? vp : sort(unique(collect(Int, vars_pca)))
    vi = sort(setdiff(vp, vc))
    return vp, vc, vi
end

for (TypeName, PropType) in ((:PCADataDeltaPropagator, :PCADataDeltaPropagator), (:PCADataValuePropagator, :PCADataValuePropagator))
    @eval function $(TypeName)(
            z::_Input,
            y::_Target;
            vars_prop::Union{Nothing, AbstractVector{Int}} = nothing,
            vars_pca::Union{Bool, AbstractVector{Int}} = true,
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
        _, vc, vi = _resolve_pca_vars(Di, vars_prop, vars_pca)
        # Single-variable degenerate case: PCA on 1 dim is trivial, fall back to Indep.
        if length(vc) <= 1
            vi_all = sort(union(vc, vi))
            mode_sym = $(TypeName) === PCADataDeltaPropagator ? :delta : :value
            return _fit_data_prop_mat(mode_sym, Z, Y, vi_all, Δt_vec,
                heteroscedastic, θ_init, kernel, δ, δ_max, progress, kwargs)
        end
        return _fit_pca_data_prop(
            $(PropType), Z, Y, vc, vi, Δt_vec, pratio,
            heteroscedastic, θ_init, kernel, δ, δ_max, progress, kwargs,
        )
    end
end

function JointPCADataPropagator(
        z::_Input,
        y::_Target;
        vars_prop::Union{Nothing, AbstractVector{Int}} = nothing,
        vars_pca::Union{Bool, AbstractVector{Int}} = true,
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
    _, vc, vi = _resolve_pca_vars(Di, vars_prop, vars_pca)
    # Single-variable degenerate case: fall back to JointIndep.
    if length(vc) <= 1
        vi_all = sort(union(vc, vi))
        return JointIndepDataPropagator(z, y; vars = vi_all, Δt = Δt_vec,
            heteroscedastic = heteroscedastic, θ_init = θ_init, kernel = kernel,
            δ = δ, δ_max = δ_max, progress = progress, kwargs...)
    end
    # Fit val/del PCA propagators for vars_pca only (no indep — handled below)
    val_prop = _fit_pca_data_prop(
        PCADataValuePropagator, Z, Y, vc, Int[], Δt_vec, pratio,
        heteroscedastic, θ_init, kernel, δ, δ_max, progress, kwargs,
    )
    del_prop = _fit_pca_data_prop(
        PCADataDeltaPropagator, Z, Y, vc, Int[], Δt_vec, pratio,
        heteroscedastic, θ_init, kernel, δ, δ_max, progress, kwargs,
    )
    indep = if isempty(vi)
        nothing
    else
        JointIndep(
            IndepDataValuePropagator(ColVecs(Z), ColVecs(Y); vars = vi, Δt = Δt_vec,
                                     heteroscedastic = heteroscedastic, θ_init = θ_init,
                                     kernel = kernel, δ = δ, δ_max = δ_max, progress = progress, kwargs...),
            IndepDataDeltaPropagator(ColVecs(Z), ColVecs(Y); vars = vi, Δt = Δt_vec,
                                     heteroscedastic = heteroscedastic, θ_init = θ_init,
                                     kernel = kernel, δ = δ, δ_max = δ_max, progress = progress, kwargs...),
        )
    end
    return JointPCADataPropagator(val_prop, del_prop, indep, vc, vi)
end

for (TypeName, PropType) in ((:PCADeltaPhasePropagator, :PCADeltaPhasePropagator), (:PCAValuePhasePropagator, :PCAValuePhasePropagator))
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
            vars_pca::Union{Bool, AbstractVector{Int}} = false,   # consumed, ignored for phase
            vars_prop::Union{Nothing, AbstractVector{Int}} = nothing,  # consumed, ignored for phase
            kwargs...,
        )
        Z = _to_colmajor(z)
        Δt_vec = Δt isa Int ? [Δt] : sort(unique(collect(Int, Δt)))
        return _fit_pca_phase_prop(
            $(PropType), Z, Δt_vec, pratio,
            heteroscedastic, θ_init, kernel, δ, δ_max, progress, kwargs,
        )
    end
end

function JointPCAPhasePropagator(
        z::_Input;
        vars_pca::Union{Bool, AbstractVector{Int}} = false,   # consumed, ignored for phase
        vars_prop::Union{Nothing, AbstractVector{Int}} = nothing,  # consumed, ignored for phase
        kwargs...,
    )
    val_prop = PCAValuePhasePropagator(z; kwargs...)
    del_prop = PCADeltaPhasePropagator(z; kwargs...)
    return JointPCAPhasePropagator(val_prop, del_prop)
end
