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
# methods precompile — no runtime @eval). Returns `(prop, transform)`: `prop` is always
# the plain, untransformed-type propagator (fit on the target after applying `transform`,
# when `asinh`); `transform` is `nothing` when `asinh=false`. Deliberately never wraps —
# `prop` may still be composed further (into `JointDataPropagator`, `ExtendedData*`, …)
# before a public constructor decides, exactly once, whether to wrap the *fully composed*
# result in a `TransformedDataPropagator` (see the callers below and in `Propagator(emb,
# y; extend_phase=true, ...)` — wrapping a piece that's about to be wrapped again would
# violate e.g. `ExtendedDataDeltaPropagator`'s `prop::DataDeltaPropagator{...}` field type).
function _data_propagator(
        ::Type{PropType}, mode::PropMode,
        z::_Input, y::_Target;
        vars::Union{Int, AbstractVector{Int}, Nothing} = nothing,
        corr::Union{Nothing, Bool, MultiOutput} = nothing,
        vars_corr::Union{Nothing, AbstractVector{Int}} = nothing,
        asinh::Bool = false,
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
    tr = asinh ? _fit_target_transform(Y, all_vars) : nothing
    Yt = isnothing(tr) ? Y : _apply_target_transform(tr, Y, all_vars)
    Δt_vec = Δt isa Int ? [Δt] : sort(unique(collect(Int, Δt)))
    vars_indep, vars_corr_v, coupling = _resolve_corr(all_vars, corr, vars_corr)
    gps_i, gps_c = _build_gp_vectors(
        mode, Z, Yt, vars_indep, vars_corr_v, coupling, Δt_vec;
        noise, θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace,
    )
    return PropType(gps_i, gps_c, vars_indep, vars_corr_v, Δt_vec), tr
end

function DataDeltaPropagator(z::_Input, y::_Target; kwargs...)
    prop, tr = _data_propagator(DataDeltaPropagator, DeltaMode(), z, y; kwargs...)
    return isnothing(tr) ? prop : TransformedDataPropagator(prop, tr)
end
function DataValuePropagator(z::_Input, y::_Target; kwargs...)
    prop, tr = _data_propagator(DataValuePropagator, ValueMode(), z, y; kwargs...)
    return isnothing(tr) ? prop : TransformedDataPropagator(prop, tr)
end

function JointDataPropagator(z::_Input, y::_Target; asinh::Bool = false, kwargs...)
    delta, tr = _data_propagator(DataDeltaPropagator, DeltaMode(), z, y; asinh, kwargs...)
    value, _ = _data_propagator(DataValuePropagator, ValueMode(), z, y; asinh, kwargs...)
    joint = JointDataPropagator(delta, value)
    return isnothing(tr) ? joint : TransformedDataPropagator(joint, tr)
end


## Extended data propagator constructors ##
#
# `extend_phase=true` trains the GP(s) on `vcat(Y_std, Z)` instead of just `Z`, where
# `Y_std` is `y` standardized by a `ZScoreTransform` fit fresh, right here, on the
# propagator's own (aligned) `y` — never on anything belonging to an `Embedding`/`Encoder`.
# That transform is carried inside the resulting `ExtendedData*Propagator` (see `.std` in
# `propagator.jl`) so rollout can replay the exact same standardization used at training
# time (see `dynamics/problem.jl`).

# Build the extended input block + fit its transform. Shared by single-mode and joint
# extended construction below.
function _extended_input(z::_Input, y::_Target)
    Z = _to_colmajor(z)
    Y_al = _align_yz(Z, _targets_to_colmajor(y))
    std, Y_std = _fit_std(Y_al)
    return vcat(Y_std, Z), Y_al, std
end

function _extended_data_propagator(z::_Input, y::_Target; prop_mode::PropMode, kwargs...)
    Z_ext, Y_al, std = _extended_input(z, y)
    if prop_mode isa JointMode
        delta, tr = _data_propagator(DataDeltaPropagator, DeltaMode(), ColVecs(Z_ext), ColVecs(Y_al); kwargs...)
        value, _ = _data_propagator(DataValuePropagator, ValueMode(), ColVecs(Z_ext), ColVecs(Y_al); kwargs...)
        joint = JointExtendedDataPropagator(ExtendedDataDeltaPropagator(delta, std), ExtendedDataValuePropagator(value, std))
        return isnothing(tr) ? joint : TransformedDataPropagator(joint, tr)
    end
    PropType = prop_mode isa DeltaMode ? DataDeltaPropagator : DataValuePropagator
    WrapType = prop_mode isa DeltaMode ? ExtendedDataDeltaPropagator : ExtendedDataValuePropagator
    raw, tr = _data_propagator(PropType, prop_mode, ColVecs(Z_ext), ColVecs(Y_al); kwargs...)
    wrapped = WrapType(raw, std)
    return isnothing(tr) ? wrapped : TransformedDataPropagator(wrapped, tr)
end

"""
    JointExtendedDataPropagator(z, y; kwargs...)

Standalone convenience constructor equivalent to `Propagator(z, y; prop_mode=JointMode(),
extend_phase=true, kwargs...)`. See [`Propagator`](@ref) for the `extend_phase` mechanism.
"""
JointExtendedDataPropagator(z::_Input, y::_Target; kwargs...) =
    Propagator(z, y; prop_mode = JointMode(), extend_phase = true, kwargs...)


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
    Propagator(z, y; prop_mode=JointMode(), extend_phase=false, corr=nothing, vars_corr=nothing, …)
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

`extend_phase::Bool=false` trains the GP(s) on `vcat(Y_std, z)` instead of just `z`, where
`Y_std` is `y` standardized by a `ZScoreTransform` fit fresh, right here, from `y` alone —
entirely self-contained, no `Embedding` required. Returns
an [`ExtendedDataDeltaPropagator`](@ref)/[`ExtendedDataValuePropagator`](@ref)/
[`JointExtendedDataPropagator`](@ref) instead of the usual concrete type; that fitted
transform travels with the returned propagator (its `.std` field, reachable through
wrapping via `TransformedDataPropagator` too) so rollout (`ExtendedDataDynamics`) can
replay the exact same standardization. `Propagator(emb, y; extend_phase=true, …)` is a
convenience wrapper around this (`Propagator(emb.z, y; extend_phase=true, …)`) — the `emb`
it was fit from plays no further role. (For now, `Y_std` is *never* `asinh`'d regardless of
the `asinh` flag below — `asinh` only ever affects the GP's regression target; see that
kwarg's docs.)

`asinh::Bool=false` fits the GP(s) against `asinh(zscore(y))` instead of raw `y` — a
variance-stabilizing "warped GP" target transform (see the module docs / `Decoder`'s
`asinh` kwarg for the full rationale: `asinh`, unlike `log`/Box-Cox, is defined for the
zero/negative values that `DeltaMode` increments can take). Self-contained: works with or
without an `Embedding` in scope (`Propagator(z, y; asinh=true)` needs no `Embedding` at
all), and is completely independent of any `asinh` used to fit `z`'s `Embedding` — that
choice only affects the *input* side (see `Propagator(emb, y; ...)` below). When `true`,
returns a [`TransformedDataPropagator`](@ref) instead of the usual concrete propagator
type; its predictions (`mean`/`var`/`std`/`rand`) are automatically reported in native `y`
units.

GP training: `noise::`[`NoiseModel`](@ref) (default [`Heteroscedastic`](@ref)`()`),
`θ_init`, `kernel`, `δ`, `δ_max`, `optimizer`, `backend`, `iterations`, `g_tol`,
`show_trace`.
"""
function Propagator(
        z::_Input,
        y::_Target;
        prop_mode::PropMode = JointMode(),
        extend_phase::Bool = false,
        vars::Union{Int, AbstractVector{Int}, Nothing} = nothing,
        corr::Union{Nothing, Bool, MultiOutput} = nothing,
        vars_corr::Union{Nothing, AbstractVector{Int}} = nothing,
        asinh::Bool = false,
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
    kw = (; vars, corr, vars_corr, asinh, Δt, noise, _gp_kw(; θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace)...)
    extend_phase && return _extended_data_propagator(z, y; prop_mode, kw...)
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
    Propagator(emb::Embedding, y; prop_mode=JointMode(), extend_phase=false, corr=false,
               asinh=nothing, …)

Convenience wrapper around `Propagator(emb.z, y; ...)` — fits a data propagator using the
phase coordinates from `emb` and training data `y`. `emb` contributes only `emb.z`; nothing
about how `emb` was fit (its own standardization, its own `asinh`, …) feeds into how the
returned propagator standardizes or transforms `y` — see [`Propagator`](@ref)'s `z, y`
method for what `extend_phase`/`asinh` actually do.

The one thing `emb` *does* set as a default: `asinh::Union{Nothing,Bool}=nothing`, left at
its default, mirrors `has_asinh(emb.encoder)` — fitting `emb` with `asinh=true` means the
propagator's target uses it too, by default, with no extra flag to remember. Pass
`true`/`false` explicitly to override.

GP training kwargs: `noise::`[`NoiseModel`](@ref), `θ_init`,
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
        asinh::Union{Nothing, Bool} = nothing,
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
    asinh_target = isnothing(asinh) ? has_asinh(emb.encoder) : asinh
    gp_kw = _gp_kw(; θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace)
    return Propagator(emb.z, y;
        prop_mode, extend_phase, vars, corr, vars_corr, asinh = asinh_target, Δt, noise, gp_kw...)
end

Propagator(emb::Embedding; corr::Union{Nothing, Bool, MultiOutput} = nothing,
           vars_corr::Union{Nothing, AbstractVector{Int}} = nothing, kwargs...) =
    Propagator(emb.z; corr, vars_corr, kwargs...)

function JointExtendedDataPropagator(emb::Embedding, y::_Target; kwargs...)
    return Propagator(emb, y; prop_mode = JointMode(), extend_phase = true, kwargs...)
end
