## Propagator training constructors ##


## Shared GP fitting helpers ##

# Build the target for one lag `l` under a rollout mode.
_lag_target(::DeltaMode, A, vars, l, n) = A[vars, (1 + l):n] .- A[vars, 1:(n - l)]
_lag_target(::ValueMode, A, vars, l, n) = A[vars, (1 + l):n]

# Fit K MO GPs (one per lag) for data propagators.
function _fit_data_gps(
        mode::PropMode,
        Z::AbstractMatrix,
        Y::AbstractMatrix,
        vars::Vector{Int},
        Δt::Vector{Int};
        noise::NoiseModel,
        corr::MultiOutput,
        θ_init::NamedTuple,
        kernel::Kernel,
        δ::Real,
        δ_max::Real,
        optimizer,
        backend,
        iterations::Int,
        g_tol::Real,
        show_trace::Bool,
    )
    n = size(Y, 2)
    fit_kw = (; θ_init, kernel, δ, δ_max, iterations, g_tol, show_trace)
    isnothing(optimizer) || (fit_kw = merge(fit_kw, (; optimizer)))
    isnothing(backend)   || (fit_kw = merge(fit_kw, (; backend)))
    return [
        begin
            X_l = ColVecs(Z[:, 1:(n - l)])
            Y_l = ColVecs(_lag_target(mode, Y, vars, l, n))
            fit(GaussianProcess, X_l, Y_l; noise, corr, fit_kw...)
        end
        for l in Δt
    ]
end

# Fit K MO GPs for phase propagators.
function _fit_phase_gps(
        mode::PropMode,
        Z::AbstractMatrix,
        vars::Vector{Int},
        Δt::Vector{Int};
        noise::NoiseModel,
        corr::MultiOutput,
        θ_init::NamedTuple,
        kernel::Kernel,
        δ::Real,
        δ_max::Real,
        optimizer,
        backend,
        iterations::Int,
        g_tol::Real,
        show_trace::Bool,
    )
    n = size(Z, 2)
    fit_kw = (; θ_init, kernel, δ, δ_max, iterations, g_tol, show_trace)
    isnothing(optimizer) || (fit_kw = merge(fit_kw, (; optimizer)))
    isnothing(backend)   || (fit_kw = merge(fit_kw, (; backend)))
    return [
        begin
            X_l = ColVecs(Z[:, 1:(n - l)])
            Z_l = ColVecs(_lag_target(mode, Z, vars, l, n))
            fit(GaussianProcess, X_l, Z_l; noise, corr, fit_kw...)
        end
        for l in Δt
    ]
end


function _build_gp_vectors(
        mode::PropMode,
        Z::AbstractMatrix, Y::AbstractMatrix,
        vars_indep::Vector{Int}, vars_corr::Vector{Int}, coupling::MultiOutput,
        Δt::Vector{Int};
        noise::NoiseModel, θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace,
    )
    gp_kw = (; noise, θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace)
    gps_i = isempty(vars_indep) ? nothing : _fit_data_gps(mode, Z, Y, vars_indep, Δt; corr = Independent(), gp_kw...)
    gps_c = isempty(vars_corr)  ? nothing : _fit_data_gps(mode, Z, Y, vars_corr,  Δt; corr = coupling, gp_kw...)
    return gps_i, gps_c
end

function _build_phase_gp_vectors(
        mode::PropMode, Z::AbstractMatrix,
        vars_indep::Vector{Int}, vars_corr::Vector{Int}, coupling::MultiOutput,
        Δt::Vector{Int};
        noise::NoiseModel, θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace,
    )
    gp_kw = (; noise, θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace)
    gps_i = isempty(vars_indep) ? nothing : _fit_phase_gps(mode, Z, vars_indep, Δt; corr = Independent(), gp_kw...)
    gps_c = isempty(vars_corr)  ? nothing : _fit_phase_gps(mode, Z, vars_corr,  Δt; corr = coupling, gp_kw...)
    return gps_i, gps_c
end


## Data propagator constructors ##

# Shared implementation for the delta/value data propagators (explicit, so the
# methods precompile — no runtime @eval).
function _data_propagator(
        ::Type{PropType}, mode::PropMode,
        z::_Input, y::_Target;
        vars::Union{Int, AbstractVector{Int}, Nothing} = nothing,
        corr::Union{Nothing, Bool, MultiOutput} = nothing,
        vars_corr::Union{Nothing, AbstractVector{Int}} = nothing,
        Δt::Union{Int, AbstractVector{Int}} = 1,
        noise::NoiseModel = ImprovedMLHGP(),
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = SEKernel(),
        δ::Real = 1.0e-12,
        δ_max::Real = 1.0e-3,
        optimizer = nothing,
        backend = nothing,
        iterations::Int = 1_000,
        g_tol::Real = 1.0e-6,
        show_trace::Bool = false,
    ) where {PropType}
    Z = _to_colmajor(z)
    Y = _align_yz(Z, _targets_to_colmajor(y))
    all_vars = isnothing(vars) ? collect(1:size(Y, 1)) : sort(unique(collect(Int, vars)))
    Δt_vec = Δt isa Int ? [Δt] : sort(unique(collect(Int, Δt)))
    vars_indep, vars_corr_v, coupling = _resolve_corr(all_vars, corr, vars_corr)
    gps_i, gps_c = _build_gp_vectors(
        mode, Z, Y, vars_indep, vars_corr_v, coupling, Δt_vec;
        noise, θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace,
    )
    return PropType(gps_i, gps_c, vars_indep, vars_corr_v, Δt_vec)
end

DataDeltaPropagator(z::_Input, y::_Target; kwargs...) =
    _data_propagator(DataDeltaPropagator, DeltaMode(), z, y; kwargs...)
DataValuePropagator(z::_Input, y::_Target; kwargs...) =
    _data_propagator(DataValuePropagator, ValueMode(), z, y; kwargs...)

function JointDataPropagator(z::_Input, y::_Target; kwargs...)
    delta = DataDeltaPropagator(z, y; kwargs...)
    value = DataValuePropagator(z, y; kwargs...)
    return JointDataPropagator(delta, value)
end


## Phase propagator constructors ##

function _phase_propagator(
        ::Type{PropType}, mode::PropMode,
        z::_Input;
        corr::Union{Nothing, Bool, MultiOutput} = nothing,
        vars_corr::Union{Nothing, AbstractVector{Int}} = nothing,
        Δt::Union{Int, AbstractVector{Int}} = 1,
        noise::NoiseModel = ImprovedMLHGP(),
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = SEKernel(),
        δ::Real = 1.0e-12,
        δ_max::Real = 1.0e-3,
        optimizer = nothing,
        backend = nothing,
        iterations::Int = 1_000,
        g_tol::Real = 1.0e-6,
        show_trace::Bool = false,
    ) where {PropType}
    Z = _to_colmajor(z)
    P = size(Z, 1)
    all_vars = collect(1:P)
    Δt_vec = Δt isa Int ? [Δt] : sort(unique(collect(Int, Δt)))
    vars_indep, vars_corr_v, coupling = _resolve_corr(all_vars, corr, vars_corr)
    gps_i, gps_c = _build_phase_gp_vectors(
        mode, Z, vars_indep, vars_corr_v, coupling, Δt_vec;
        noise, θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace,
    )
    return PropType(gps_i, gps_c, vars_indep, vars_corr_v, Δt_vec)
end

PhaseDeltaPropagator(z::_Input; kwargs...) =
    _phase_propagator(PhaseDeltaPropagator, DeltaMode(), z; kwargs...)
PhaseValuePropagator(z::_Input; kwargs...) =
    _phase_propagator(PhaseValuePropagator, ValueMode(), z; kwargs...)

function JointPhasePropagator(z::_Input; kwargs...)
    delta = PhaseDeltaPropagator(z; kwargs...)
    value = PhaseValuePropagator(z; kwargs...)
    return JointPhasePropagator(delta, value)
end


## Convenience dispatcher ##

## Shared GP kwarg bundler (avoids repetition across the three Propagator overloads) ##

function _gp_kw(; θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace)
    (; θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace)
end


"""
    Propagator(z, y; prop_mode=JointMode(), corr=nothing, vars_corr=nothing, …)
    Propagator(z;    prop_mode=JointMode(), corr=nothing, vars_corr=nothing, …)
    Propagator(emb;  prop_mode=JointMode(), extend_phase=false, …)

Fit a propagator. `corr` selects the output-coupling strategy: `false` /
[`Independent`](@ref)`()` trains independent GPs; `true` / [`DualPCA`](@ref)`()`
couples via `DualPCAImprovedMLHGP`; [`ResidualPCA`](@ref)`()` couples via `ResidualPCA*`.
`vars_corr` restricts coupling to a subset of variable indices (default `nothing` =
all); the remaining variables use independent GPs. Leaving `corr` at its default
(`nothing`) resolves to `false` unless `vars_corr` is given explicitly, in which
case it resolves to `true` — naming a coupled subset implies you want it coupled.
The PCA variance thresholds are fields of the coupling spec (e.g.
`DualPCA(pratio_signal=…, pratio_noise=…)`).

`prop_mode::`[`PropMode`](@ref) selects the rollout rule ([`DeltaMode`](@ref) /
[`ValueMode`](@ref) / [`JointMode`](@ref)).

GP training: `noise::`[`NoiseModel`](@ref) (default [`Heteroscedastic`](@ref)`()`),
`θ_init`, `kernel`, `δ`, `δ_max`, `optimizer`, `backend`, `iterations`, `g_tol`,
`show_trace`.
"""
function Propagator(
        z::_Input,
        y::_Target;
        prop_mode::PropMode = JointMode(),
        vars::Union{Int, AbstractVector{Int}, Nothing} = nothing,
        corr::Union{Nothing, Bool, MultiOutput} = nothing,
        vars_corr::Union{Nothing, AbstractVector{Int}} = nothing,
        Δt::Union{Int, AbstractVector{Int}} = 1,
        noise::NoiseModel = ImprovedMLHGP(),
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = SEKernel(),
        δ::Real = 1.0e-12,
        δ_max::Real = 1.0e-3,
        optimizer = nothing,
        backend = nothing,
        iterations::Int = 1_000,
        g_tol::Real = 1.0e-6,
        show_trace::Bool = false,
    )
    kw = (; vars, corr, vars_corr, Δt, noise, _gp_kw(; θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace)...)
    if prop_mode isa DeltaMode
        return DataDeltaPropagator(z, y; kw...)
    elseif prop_mode isa ValueMode
        return DataValuePropagator(z, y; kw...)
    else
        return JointDataPropagator(z, y; kw...)
    end
end

function Propagator(
        z::_Input;
        prop_mode::PropMode = JointMode(),
        corr::Union{Nothing, Bool, MultiOutput} = nothing,
        vars_corr::Union{Nothing, AbstractVector{Int}} = nothing,
        Δt::Union{Int, AbstractVector{Int}} = 1,
        noise::NoiseModel = ImprovedMLHGP(),
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = SEKernel(),
        δ::Real = 1.0e-12,
        δ_max::Real = 1.0e-3,
        optimizer = nothing,
        backend = nothing,
        iterations::Int = 1_000,
        g_tol::Real = 1.0e-6,
        show_trace::Bool = false,
    )
    kw = (; corr, vars_corr, Δt, noise, _gp_kw(; θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace)...)
    if prop_mode isa DeltaMode
        return PhaseDeltaPropagator(z; kw...)
    elseif prop_mode isa ValueMode
        return PhaseValuePropagator(z; kw...)
    else
        return JointPhasePropagator(z; kw...)
    end
end

"""
    Propagator(emb::Embedding, y; prop_mode=JointMode(), extend_phase=false, corr=false, …)

Fit a data propagator using the phase coordinates from `emb` and training data `y`.

With `extend_phase=true`, returns an [`ExtendedData*Propagator`](@ref) trained on
`vcat(Y_std, Z)`. GP training kwargs: `noise::`[`NoiseModel`](@ref), `θ_init`,
`kernel`, `δ`, `δ_max`, `optimizer`, `backend`, `iterations`, `g_tol`, `show_trace`.
"""
function Propagator(
        emb::Embedding,
        y::_Target;
        prop_mode::PropMode = JointMode(),
        extend_phase::Bool = false,
        vars::Union{Int, AbstractVector{Int}, Nothing} = nothing,
        corr::Union{Nothing, Bool, MultiOutput} = nothing,
        vars_corr::Union{Nothing, AbstractVector{Int}} = nothing,
        Δt::Union{Int, AbstractVector{Int}} = 1,
        noise::NoiseModel = ImprovedMLHGP(),
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = SEKernel(),
        δ::Real = 1.0e-12,
        δ_max::Real = 1.0e-3,
        optimizer = nothing,
        backend = nothing,
        iterations::Int = 1_000,
        g_tol::Real = 1.0e-6,
        show_trace::Bool = false,
    )
    gp_kw = _gp_kw(; θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace)
    extend_phase || return Propagator(emb.z, y;
        prop_mode, vars, corr, vars_corr, Δt, noise, gp_kw...)

    Z = _to_colmajor(emb.z)
    Y_al = _align_yz(Z, _targets_to_colmajor(y))
    Y_std = let out = copy(Y_al)
        apply!(out, emb.encoder.std_data, out); out
    end
    Z_ext = vcat(Y_std, Z)
    inner_kw = (; vars, corr, vars_corr, noise, gp_kw...)

    if prop_mode isa JointMode
        delta = ExtendedDataDeltaPropagator(DataDeltaPropagator(ColVecs(Z_ext), ColVecs(Y_al); inner_kw...))
        value = ExtendedDataValuePropagator(DataValuePropagator(ColVecs(Z_ext), ColVecs(Y_al); inner_kw...))
        return JointExtendedDataPropagator(delta, value)
    end

    PropType = prop_mode isa DeltaMode ? DataDeltaPropagator : DataValuePropagator
    WrapType = prop_mode isa DeltaMode ? ExtendedDataDeltaPropagator : ExtendedDataValuePropagator
    return WrapType(PropType(ColVecs(Z_ext), ColVecs(Y_al); inner_kw...))
end

Propagator(emb::Embedding; corr::Union{Nothing, Bool, MultiOutput} = nothing,
           vars_corr::Union{Nothing, AbstractVector{Int}} = nothing, kwargs...) =
    Propagator(emb.z; corr, vars_corr, kwargs...)

function JointExtendedDataPropagator(emb::Embedding, y::_Target; kwargs...)
    return Propagator(emb, y; prop_mode = JointMode(), extend_phase = true, kwargs...)
end
