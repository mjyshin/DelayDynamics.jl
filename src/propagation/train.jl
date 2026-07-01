## Propagator training constructors ##


## Shared GP fitting helpers ##

_normalize_noise(n::Symbol) = n

# Fit K MO GPs (one per lag) for data propagators.
function _fit_data_gps(
        mode::Symbol,
        Z::AbstractMatrix,
        Y::AbstractMatrix,
        vars::Vector{Int},
        Δt::Vector{Int};
        noise::Symbol,
        corr::Union{Bool, Symbol},
        pratio_trend::Real,
        pratio_noise::Real,
        θ_init::NamedTuple,
        kernel::Kernel,
        δ::Real,
        δ_max::Real,
        v::Int,
        optimizer,
        backend,
        iterations::Int,
        g_tol::Real,
        show_trace::Bool,
    )
    n = size(Y, 2)
    # Build kwargs for fit(); v is only valid for ImprovedMLHGP-family noise models.
    fit_kw = (; θ_init, kernel, δ, δ_max, iterations, g_tol, show_trace)
    noise ∈ (:heteroscedastic, :imlhgp) && (fit_kw = merge(fit_kw, (; v)))
    isnothing(optimizer) || (fit_kw = merge(fit_kw, (; optimizer)))
    isnothing(backend)   || (fit_kw = merge(fit_kw, (; backend)))
    return [
        begin
            X_l = ColVecs(Z[:, 1:(n - l)])
            Y_l = ColVecs(if mode === :delta
                Y[vars, (1 + l):n] .- Y[vars, 1:(n - l)]
            else
                Y[vars, (1 + l):n]
            end)
            fit(GaussianProcess, X_l, Y_l; noise, corr, pratio_trend, pratio_noise, fit_kw...)
        end
        for l in Δt
    ]
end

# Fit K MO GPs for phase propagators.
function _fit_phase_gps(
        mode::Symbol,
        Z::AbstractMatrix,
        vars::Vector{Int},
        Δt::Vector{Int};
        noise::Symbol,
        corr::Union{Bool, Symbol},
        pratio_trend::Real,
        pratio_noise::Real,
        θ_init::NamedTuple,
        kernel::Kernel,
        δ::Real,
        δ_max::Real,
        v::Int,
        optimizer,
        backend,
        iterations::Int,
        g_tol::Real,
        show_trace::Bool,
    )
    n = size(Z, 2)
    fit_kw = (; θ_init, kernel, δ, δ_max, iterations, g_tol, show_trace)
    noise ∈ (:heteroscedastic, :imlhgp) && (fit_kw = merge(fit_kw, (; v)))
    isnothing(optimizer) || (fit_kw = merge(fit_kw, (; optimizer)))
    isnothing(backend)   || (fit_kw = merge(fit_kw, (; backend)))
    return [
        begin
            X_l = ColVecs(Z[:, 1:(n - l)])
            Z_l = ColVecs(if mode === :delta
                Z[vars, (1 + l):n] .- Z[vars, 1:(n - l)]
            else
                Z[vars, (1 + l):n]
            end)
            fit(GaussianProcess, X_l, Z_l; noise, corr, pratio_trend, pratio_noise, fit_kw...)
        end
        for l in Δt
    ]
end


function _build_gp_vectors(
        mode::Symbol,
        Z::AbstractMatrix, Y::AbstractMatrix,
        vars_indep::Vector{Int}, vars_corr::Vector{Int}, corr_strategy::Union{Bool, Symbol},
        Δt::Vector{Int};
        noise::Symbol, pratio_trend::Real, pratio_noise::Real,
        θ_init, kernel, δ, δ_max, v, optimizer, backend, iterations, g_tol, show_trace,
    )
    gp_kw = (; noise, pratio_trend, pratio_noise, θ_init, kernel, δ, δ_max, v, optimizer, backend, iterations, g_tol, show_trace)
    gps_i = isempty(vars_indep) ? nothing : _fit_data_gps(mode, Z, Y, vars_indep, Δt; corr = false, gp_kw...)
    gps_c = isempty(vars_corr)  ? nothing : _fit_data_gps(mode, Z, Y, vars_corr,  Δt; corr = corr_strategy, gp_kw...)
    return gps_i, gps_c
end

function _build_phase_gp_vectors(
        mode::Symbol, Z::AbstractMatrix,
        vars_indep::Vector{Int}, vars_corr::Vector{Int}, corr_strategy::Union{Bool, Symbol},
        Δt::Vector{Int};
        noise::Symbol, pratio_trend::Real, pratio_noise::Real,
        θ_init, kernel, δ, δ_max, v, optimizer, backend, iterations, g_tol, show_trace,
    )
    gp_kw = (; noise, pratio_trend, pratio_noise, θ_init, kernel, δ, δ_max, v, optimizer, backend, iterations, g_tol, show_trace)
    gps_i = isempty(vars_indep) ? nothing : _fit_phase_gps(mode, Z, vars_indep, Δt; corr = false, gp_kw...)
    gps_c = isempty(vars_corr)  ? nothing : _fit_phase_gps(mode, Z, vars_corr,  Δt; corr = corr_strategy, gp_kw...)
    return gps_i, gps_c
end


## Data propagator constructors ##

for (TypeName, mode) in (
        (:DataDeltaPropagator, :delta),
        (:DataValuePropagator, :value),
    )
    @eval function $(TypeName)(
            z::_Input,
            y::_Target;
            vars::Union{Int, AbstractVector{Int}, Nothing} = nothing,
            corr::Union{Bool, Symbol, AbstractVector{Int}} = false,
            Δt::Union{Int, AbstractVector{Int}} = 1,
            noise::Symbol = :heteroscedastic,
            pratio_trend::Real = 1.0,
            pratio_noise::Real = 1.0,
            θ_init::NamedTuple = NamedTuple(),
            kernel::Kernel = SEKernel(),
            δ::Real = 1.0e-12,
            δ_max::Real = 1.0e-3,
            v::Int = 2,
            optimizer = nothing,
            backend = nothing,
            iterations::Int = 1_000,
            g_tol::Real = 1.0e-6,
            show_trace::Bool = false,
        )
        Z = _to_colmajor(z)
        Y = _align_yz(Z, _targets_to_colmajor(y))
        all_vars = isnothing(vars) ? collect(1:size(Y, 1)) : sort(unique(collect(Int, vars)))
        Δt_vec = Δt isa Int ? [Δt] : sort(unique(collect(Int, Δt)))
        n = _normalize_noise(noise)
        vars_indep, vars_corr_v, corr_strategy = _resolve_corr(all_vars, corr)
        gps_i, gps_c = _build_gp_vectors(
            $(QuoteNode(mode)), Z, Y, vars_indep, vars_corr_v, corr_strategy, Δt_vec;
            noise = n, pratio_trend, pratio_noise, θ_init, kernel, δ, δ_max, v, optimizer, backend,
            iterations, g_tol, show_trace,
        )
        return $(TypeName)(gps_i, gps_c, vars_indep, vars_corr_v, Δt_vec)
    end
end

function JointDataPropagator(z::_Input, y::_Target; kwargs...)
    delta = DataDeltaPropagator(z, y; kwargs...)
    value = DataValuePropagator(z, y; kwargs...)
    return JointDataPropagator(delta, value)
end


## Phase propagator constructors ##

for (TypeName, mode) in (
        (:PhaseDeltaPropagator, :delta),
        (:PhaseValuePropagator, :value),
    )
    @eval function $(TypeName)(
            z::_Input;
            corr::Union{Bool, Symbol, AbstractVector{Int}} = false,
            Δt::Union{Int, AbstractVector{Int}} = 1,
            noise::Symbol = :heteroscedastic,
            pratio_trend::Real = 1.0,
            pratio_noise::Real = 1.0,
            θ_init::NamedTuple = NamedTuple(),
            kernel::Kernel = SEKernel(),
            δ::Real = 1.0e-12,
            δ_max::Real = 1.0e-3,
            v::Int = 2,
            optimizer = nothing,
            backend = nothing,
            iterations::Int = 1_000,
            g_tol::Real = 1.0e-6,
            show_trace::Bool = false,
        )
        Z = _to_colmajor(z)
        P = size(Z, 1)
        all_vars = collect(1:P)
        Δt_vec = Δt isa Int ? [Δt] : sort(unique(collect(Int, Δt)))
        n = _normalize_noise(noise)
        vars_indep, vars_corr_v, corr_strategy = _resolve_corr(all_vars, corr)
        gps_i, gps_c = _build_phase_gp_vectors(
            $(QuoteNode(mode)), Z, vars_indep, vars_corr_v, corr_strategy, Δt_vec;
            noise = n, pratio_trend, pratio_noise, θ_init, kernel, δ, δ_max, v, optimizer, backend,
            iterations, g_tol, show_trace,
        )
        return $(TypeName)(gps_i, gps_c, vars_indep, vars_corr_v, Δt_vec)
    end
end

function JointPhasePropagator(z::_Input; kwargs...)
    delta = PhaseDeltaPropagator(z; kwargs...)
    value = PhaseValuePropagator(z; kwargs...)
    return JointPhasePropagator(delta, value)
end


## Convenience dispatcher ##

## Shared GP kwarg bundler (avoids repetition across the three Propagator overloads) ##

function _gp_kw(; θ_init, kernel, δ, δ_max, v, optimizer, backend, iterations, g_tol, show_trace)
    (; θ_init, kernel, δ, δ_max, v, optimizer, backend, iterations, g_tol, show_trace)
end


"""
    Propagator(z, y; prop_mode=:joint, corr=false, pratio_trend=1.0, pratio_noise=1.0, …)
    Propagator(z;    prop_mode=:joint, corr=false, pratio_trend=1.0, pratio_noise=1.0, …)
    Propagator(emb;  prop_mode=:joint, extend_phase=false, …)

Fit a propagator. `corr=false` (default) trains independent GPs for all variables.
`corr=true`/`:dual` couples all variables via `DualPCAImprovedMLHGP`; `corr=:residual`
couples them via `ResidualPCA*`. `corr=[i,j,…]` mixes: the listed variables are
coupled (via `:dual`); the rest use independent GPs. `pratio_trend`/`pratio_noise`
control PCA variance retention for the coupled variables (signal/noise basis
respectively; only used when `corr≠false`).

GP training: `noise`, `θ_init`, `kernel`, `δ`, `δ_max`, `v` (ImprovedMLHGP),
`optimizer`, `backend`, `iterations`, `g_tol`, `show_trace`.
"""
function Propagator(
        z::_Input,
        y::_Target;
        prop_mode::Symbol = :joint,
        vars::Union{Int, AbstractVector{Int}, Nothing} = nothing,
        corr::Union{Bool, Symbol, AbstractVector{Int}} = false,
        Δt::Union{Int, AbstractVector{Int}} = 1,
        noise::Symbol = :heteroscedastic,
        pratio_trend::Real = 1.0,
        pratio_noise::Real = 1.0,
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = SEKernel(),
        δ::Real = 1.0e-12,
        δ_max::Real = 1.0e-3,
        v::Int = 2,
        optimizer = nothing,
        backend = nothing,
        iterations::Int = 1_000,
        g_tol::Real = 1.0e-6,
        show_trace::Bool = false,
    )
    kw = (; vars, corr, Δt, noise, pratio_trend, pratio_noise, _gp_kw(; θ_init, kernel, δ, δ_max, v, optimizer, backend, iterations, g_tol, show_trace)...)
    if prop_mode === :delta
        return DataDeltaPropagator(z, y; kw...)
    elseif prop_mode === :value
        return DataValuePropagator(z, y; kw...)
    elseif prop_mode === :joint
        return JointDataPropagator(z, y; kw...)
    else
        throw(ArgumentError("prop_mode must be :delta, :value, or :joint, got $prop_mode"))
    end
end

function Propagator(
        z::_Input;
        prop_mode::Symbol = :joint,
        corr::Union{Bool, Symbol, AbstractVector{Int}} = false,
        Δt::Union{Int, AbstractVector{Int}} = 1,
        noise::Symbol = :heteroscedastic,
        pratio_trend::Real = 1.0,
        pratio_noise::Real = 1.0,
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = SEKernel(),
        δ::Real = 1.0e-12,
        δ_max::Real = 1.0e-3,
        v::Int = 2,
        optimizer = nothing,
        backend = nothing,
        iterations::Int = 1_000,
        g_tol::Real = 1.0e-6,
        show_trace::Bool = false,
    )
    kw = (; corr, Δt, noise, pratio_trend, pratio_noise, _gp_kw(; θ_init, kernel, δ, δ_max, v, optimizer, backend, iterations, g_tol, show_trace)...)
    if prop_mode === :delta
        return PhaseDeltaPropagator(z; kw...)
    elseif prop_mode === :value
        return PhaseValuePropagator(z; kw...)
    elseif prop_mode === :joint
        return JointPhasePropagator(z; kw...)
    else
        throw(ArgumentError("prop_mode must be :delta, :value, or :joint, got $prop_mode"))
    end
end

"""
    Propagator(emb::Embedding, y; prop_mode=:joint, extend_phase=false, corr=false, …)

Fit a data propagator using the phase coordinates from `emb` and training data `y`.

With `extend_phase=true`, returns an [`ExtendedData*Propagator`](@ref) trained on
`vcat(Y_std, Z)`. GP training kwargs: `noise`, `θ_init`, `kernel`, `δ`, `δ_max`,
`v` (ImprovedMLHGP only), `optimizer`, `backend`, `iterations`, `g_tol`, `show_trace`.
"""
function Propagator(
        emb::Embedding,
        y::_Target;
        prop_mode::Symbol = :joint,
        extend_phase::Bool = false,
        vars::Union{Int, AbstractVector{Int}, Nothing} = nothing,
        corr::Union{Bool, Symbol, AbstractVector{Int}} = false,
        Δt::Union{Int, AbstractVector{Int}} = 1,
        noise::Symbol = :heteroscedastic,
        pratio_trend::Real = 1.0,
        pratio_noise::Real = 1.0,
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = SEKernel(),
        δ::Real = 1.0e-12,
        δ_max::Real = 1.0e-3,
        v::Int = 2,
        optimizer = nothing,
        backend = nothing,
        iterations::Int = 1_000,
        g_tol::Real = 1.0e-6,
        show_trace::Bool = false,
    )
    gp_kw = _gp_kw(; θ_init, kernel, δ, δ_max, v, optimizer, backend, iterations, g_tol, show_trace)
    extend_phase || return Propagator(emb.z, y;
        prop_mode, vars, corr, Δt, noise, pratio_trend, pratio_noise, gp_kw...)

    Z = _to_colmajor(emb.z)
    Y_al = _align_yz(Z, _targets_to_colmajor(y))
    Y_std = let out = copy(Y_al)
        apply!(out, emb.encoder.std_data, out); out
    end
    Z_ext = vcat(Y_std, Z)
    inner_kw = (; vars, corr, pratio_trend, pratio_noise, gp_kw...)

    if prop_mode === :joint
        delta = ExtendedDataDeltaPropagator(DataDeltaPropagator(ColVecs(Z_ext), ColVecs(Y_al); inner_kw...))
        value = ExtendedDataValuePropagator(DataValuePropagator(ColVecs(Z_ext), ColVecs(Y_al); inner_kw...))
        return JointExtendedDataPropagator(delta, value)
    end

    PropType = prop_mode === :delta ? DataDeltaPropagator : DataValuePropagator
    WrapType = prop_mode === :delta ? ExtendedDataDeltaPropagator : ExtendedDataValuePropagator
    return WrapType(PropType(ColVecs(Z_ext), ColVecs(Y_al); inner_kw...))
end

Propagator(emb::Embedding; corr::Union{Bool, Symbol, AbstractVector{Int}} = false,
           pratio_trend::Real = 1.0, pratio_noise::Real = 1.0, kwargs...) =
    Propagator(emb.z; corr, pratio_trend, pratio_noise, kwargs...)

function JointExtendedDataPropagator(emb::Embedding, y::_Target; kwargs...)
    return Propagator(emb, y; prop_mode = :joint, extend_phase = true, kwargs...)
end
