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
        multi::MultiOutput,
        θ_init::NamedTuple,
        kernel::Kernel,
        δ::Real,
        δ_max::Real,
        optimizer,
        backend,
        iterations::Int,
        g_tol::Union{Nothing, Real},
        show_trace::Bool
)
    n = size(Y, 2)
    fit_kw = (; θ_init, kernel, δ, δ_max, iterations, g_tol, show_trace)
    isnothing(optimizer) || (fit_kw = merge(fit_kw, (; optimizer)))
    isnothing(backend) || (fit_kw = merge(fit_kw, (; backend)))
    return [begin
                X_raw = Z[:, 1:(n - l)]
                Y_raw = _lag_target(mode, Y, vars, l, n)
                X_l, Y_l = _drop_nan_pairs(X_raw, Y_raw, "lag $l")
                fit(GaussianProcess, ColVecs(X_l), ColVecs(Y_l); noise, multi, fit_kw...)
            end
            for l in Δt]
end

# Fit K MO GPs for phase propagators.
function _fit_phase_gps(
        mode::PropMode,
        Z::AbstractMatrix,
        vars::Vector{Int},
        Δt::Vector{Int};
        noise::NoiseModel,
        multi::MultiOutput,
        θ_init::NamedTuple,
        kernel::Kernel,
        δ::Real,
        δ_max::Real,
        optimizer,
        backend,
        iterations::Int,
        g_tol::Union{Nothing, Real},
        show_trace::Bool
)
    n = size(Z, 2)
    fit_kw = (; θ_init, kernel, δ, δ_max, iterations, g_tol, show_trace)
    isnothing(optimizer) || (fit_kw = merge(fit_kw, (; optimizer)))
    isnothing(backend) || (fit_kw = merge(fit_kw, (; backend)))
    return [begin
                X_raw = Z[:, 1:(n - l)]
                Z_raw = _lag_target(mode, Z, vars, l, n)
                X_l, Z_l = _drop_nan_pairs(X_raw, Z_raw, "lag $l")
                fit(GaussianProcess, ColVecs(X_l), ColVecs(Z_l); noise, multi, fit_kw...)
            end
            for l in Δt]
end

function _build_gp_vectors(
        mode::PropMode,
        Z::AbstractMatrix, Y::AbstractMatrix,
        vars_indep::Vector{Int}, vars_corr::Vector{Int}, coupling::MultiOutput,
        Δt::Vector{Int};
        noise::NoiseModel, θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace
)
    gp_kw = (;
        noise, θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace)
    gps_i = isempty(vars_indep) ? nothing :
            _fit_data_gps(mode, Z, Y, vars_indep, Δt; multi = Independent(), gp_kw...)
    gps_c = isempty(vars_corr) ? nothing :
            _fit_data_gps(mode, Z, Y, vars_corr, Δt; multi = coupling, gp_kw...)
    return gps_i, gps_c
end

function _build_phase_gp_vectors(
        mode::PropMode, Z::AbstractMatrix,
        vars_indep::Vector{Int}, vars_corr::Vector{Int}, coupling::MultiOutput,
        Δt::Vector{Int};
        noise::NoiseModel, θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace
)
    gp_kw = (;
        noise, θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace)
    gps_i = isempty(vars_indep) ? nothing :
            _fit_phase_gps(mode, Z, vars_indep, Δt; multi = Independent(), gp_kw...)
    gps_c = isempty(vars_corr) ? nothing :
            _fit_phase_gps(mode, Z, vars_corr, Δt; multi = coupling, gp_kw...)
    return gps_i, gps_c
end

## Data propagator constructors ##

# Same expression every `all_vars`-resolving constructor below needs.
function _resolve_vars(Y::AbstractMatrix, vars)
    isnothing(vars) ? collect(1:size(Y, 1)) : sort(unique(collect(Int, vars)))
end

# Pure GP-fitting tail (resolves Δt/corr, runs the fit, no transform decisions), shared
# by every data-propagator constructor after it resolves `Yt`/`all_vars`.
function _build_data_propagator(
        ::Type{PropType}, mode::PropMode, Z::AbstractMatrix, Yt::AbstractMatrix, all_vars::Vector{Int};
        corr::Union{Nothing, Bool, MultiOutput},
        vars_corr::Union{Nothing, AbstractVector{Int}},
        Δt::Union{Int, AbstractVector{Int}},
        noise::NoiseModel,
        θ_init::NamedTuple,
        kernel::Kernel,
        δ::Real,
        δ_max::Real,
        optimizer,
        backend,
        iterations::Int,
        g_tol::Union{Nothing, Real},
        show_trace::Bool
) where {PropType}
    Δt_vec = Δt isa Int ? [Δt] : sort(unique(collect(Int, Δt)))
    vars_indep, vars_corr_v, coupling = _resolve_corr(all_vars, corr, vars_corr)
    gps_i, gps_c = _build_gp_vectors(
        mode, Z, Yt, vars_indep, vars_corr_v, coupling, Δt_vec;
        noise, θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace
    )
    return PropType(gps_i, gps_c, vars_indep, vars_corr_v, Δt_vec)
end

# Shared delta/value implementation (explicit, not a runtime @eval, so it precompiles).
# Returns `(prop, std)`: the plain untransformed propagator, and its sliced std
# (`nothing` if `asinh=false`). Never wraps the result — `prop` may still be composed
# further (JointDataPropagator, ExtendedData*), and only a public constructor decides
# whether to wrap the fully composed result in a TransformedDataPropagator.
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
        kernel::Kernel = Matern52Kernel(),
        δ::Real = 1.0e-9,
        δ_max::Real = 1.0e-3,
        optimizer = nothing,
        backend = nothing,
        iterations::Int = 1_000,
        g_tol::Union{Nothing, Real} = nothing,
        show_trace::Bool = false
) where {PropType}
    Z = _to_colmajor(z)
    Y = _align_yz(Z, _targets_to_colmajor(y))
    all_vars = _resolve_vars(Y, vars)
    Yt, std = _asinh_target(Y, asinh)
    tr = isnothing(std) ? nothing : _slice_std(std, all_vars)
    prop = _build_data_propagator(PropType, mode, Z, Yt, all_vars;
        corr, vars_corr, Δt, noise, θ_init, kernel, δ, δ_max,
        optimizer, backend, iterations, g_tol, show_trace)
    return prop, tr
end

function DataDeltaPropagator(z::_Input, y::_Target; kwargs...)
    prop, tr = _data_propagator(DataDeltaPropagator, DeltaMode(), z, y; kwargs...)
    return isnothing(tr) ? prop : TransformedDataPropagator(prop, tr)
end
function DataValuePropagator(z::_Input, y::_Target; kwargs...)
    prop, tr = _data_propagator(DataValuePropagator, ValueMode(), z, y; kwargs...)
    return isnothing(tr) ? prop : TransformedDataPropagator(prop, tr)
end

# Resolves the target transform once and fits delta/value off the same `Yt` — calling
# `_data_propagator` twice would re-fit the ZScoreTransform independently for each.
function JointDataPropagator(
        z::_Input, y::_Target;
        vars::Union{Int, AbstractVector{Int}, Nothing} = nothing,
        corr::Union{Nothing, Bool, MultiOutput} = nothing,
        vars_corr::Union{Nothing, AbstractVector{Int}} = nothing,
        asinh::Bool = false,
        Δt::Union{Int, AbstractVector{Int}} = 1,
        noise::NoiseModel = ImprovedMLHGP(),
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = Matern52Kernel(),
        δ::Real = 1.0e-9,
        δ_max::Real = 1.0e-3,
        optimizer = nothing,
        backend = nothing,
        iterations::Int = 1_000,
        g_tol::Union{Nothing, Real} = nothing,
        show_trace::Bool = false
)
    Z = _to_colmajor(z)
    Y = _align_yz(Z, _targets_to_colmajor(y))
    all_vars = _resolve_vars(Y, vars)
    Yt, std = _asinh_target(Y, asinh)
    tr = isnothing(std) ? nothing : _slice_std(std, all_vars)
    fit_kw = (; corr, vars_corr, Δt, noise, θ_init, kernel, δ, δ_max,
        optimizer, backend, iterations, g_tol, show_trace)
    delta = _build_data_propagator(
        DataDeltaPropagator, DeltaMode(), Z, Yt, all_vars; fit_kw...)
    value = _build_data_propagator(
        DataValuePropagator, ValueMode(), Z, Yt, all_vars; fit_kw...)
    joint = JointDataPropagator(delta, value)
    return isnothing(tr) ? joint : TransformedDataPropagator(joint, tr)
end

## Extended data propagator constructors ##
# `extend_phase=true` trains the GP(s) on `vcat(Y_std, Z)`. `Y_std` is `y` standardized by
# a `ZScoreTransform` fit fresh here, on the propagator's own (aligned) `y` — never on
# anything belonging to an `Embedding`/`Encoder`. When `asinh=true`, that same fit also
# backs the GP's regression-target warp (sliced via `_slice_std`): one ZScoreTransform,
# never two. The unsliced fit travels inside the result (`.transform`, see `types.jl`), so
# rollout can replay it (see `_apply_input_transform!`, `dynamics/step.jl`).
function _extended_data_propagator(
        z::_Input, y::_Target;
        prop_mode::PropMode,
        vars::Union{Int, AbstractVector{Int}, Nothing} = nothing,
        vars_extend::Union{Nothing, AbstractVector{Int}} = nothing,
        corr::Union{Nothing, Bool, MultiOutput} = nothing,
        vars_corr::Union{Nothing, AbstractVector{Int}} = nothing,
        asinh::Bool = false,
        Δt::Union{Int, AbstractVector{Int}} = 1,
        noise::NoiseModel = ImprovedMLHGP(),
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = Matern52Kernel(),
        δ::Real = 1.0e-9,
        δ_max::Real = 1.0e-3,
        optimizer = nothing,
        backend = nothing,
        iterations::Int = 1_000,
        g_tol::Union{Nothing, Real} = nothing,
        show_trace::Bool = false
)
    Z = _to_colmajor(z)
    Y = _align_yz(Z, _targets_to_colmajor(y))
    std, Y_std = _fit_std(Y)               # ONE fit, over ALL dim_data rows. Kept
    # full-width so `tr` below can still slice to
    # any `vars`, independent of `vars_extend`.
    asinh && (Y_std .= Base.asinh.(Y_std)) # input block warps too, when asinh=true
    # (`Base.` needed above: the `asinh::Bool` kwarg shadows the function in this scope.)

    vars_extend = isnothing(vars_extend) ? collect(1:size(Y, 1)) :
                  sort(unique(Int.(vars_extend)))
    issubset(vars_extend, 1:size(Y, 1)) || throw(ArgumentError(
        "vars_extend must be a subset of 1:$(size(Y, 1)), got $vars_extend"))
    isempty(vars_extend) && throw(ArgumentError(
        "vars_extend must be non-empty — an ExtendedData*Propagator always prepends at " *
        "least one raw variable; use extend_phase=false for a plain propagator"))
    Z_ext = vcat(view(Y_std, vars_extend, :), Z)
    std_ext = _slice_std(std, vars_extend)  # what gets stored/replayed at rollout time

    all_vars = _resolve_vars(Y, vars)
    Yt = asinh ? Y_std : Y                  # target reuses the exact same matrix
    tr = asinh ? _slice_std(std, all_vars) : nothing
    fit_kw = (; corr, vars_corr, Δt, noise, θ_init, kernel, δ, δ_max,
        optimizer, backend, iterations, g_tol, show_trace)

    if prop_mode isa JointMode
        delta = _build_data_propagator(
            DataDeltaPropagator, DeltaMode(), Z_ext, Yt, all_vars; fit_kw...)
        value = _build_data_propagator(
            DataValuePropagator, ValueMode(), Z_ext, Yt, all_vars; fit_kw...)
        joint = JointExtendedDataPropagator(
            ExtendedDataDeltaPropagator(delta, std_ext, vars_extend),
            ExtendedDataValuePropagator(value, std_ext, vars_extend))
        return isnothing(tr) ? joint : TransformedDataPropagator(joint, tr)
    end
    PropType = prop_mode isa DeltaMode ? DataDeltaPropagator : DataValuePropagator
    WrapType = prop_mode isa DeltaMode ? ExtendedDataDeltaPropagator :
               ExtendedDataValuePropagator
    raw = _build_data_propagator(PropType, prop_mode, Z_ext, Yt, all_vars; fit_kw...)
    wrapped = WrapType(raw, std_ext, vars_extend)
    return isnothing(tr) ? wrapped : TransformedDataPropagator(wrapped, tr)
end

"""
    JointExtendedDataPropagator(z, y; kwargs...)

Standalone convenience constructor. It is equivalent to `Propagator(z, y;
prop_mode=JointMode(), extend_phase=true, kwargs...)`. See [`Propagator`](@ref) for the
`extend_phase` mechanism.

Note: the `Propagator(emb::Embedding, y; ...)` method of the same name/family
(`JointExtendedDataPropagator(emb, y; ...)`, `propagation/fit.jl`) can return a plain
`JointDataPropagator` instead, when `emb`'s encoder reduced nothing. This bare `(z, y)`
method has no such downgrade: it has no `Embedding` in scope to check against, so it
always returns a genuinely extended propagator.
"""
function JointExtendedDataPropagator(z::_Input, y::_Target; kwargs...)
    Propagator(z, y; prop_mode = JointMode(), extend_phase = true, kwargs...)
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
        kernel::Kernel = Matern52Kernel(),
        δ::Real = 1.0e-9,
        δ_max::Real = 1.0e-3,
        optimizer = nothing,
        backend = nothing,
        iterations::Int = 1_000,
        g_tol::Union{Nothing, Real} = nothing,
        show_trace::Bool = false
) where {PropType}
    Z = _to_colmajor(z)
    P = size(Z, 1)
    all_vars = collect(1:P)
    Δt_vec = Δt isa Int ? [Δt] : sort(unique(collect(Int, Δt)))
    vars_indep, vars_corr_v, coupling = _resolve_corr(all_vars, corr, vars_corr)
    gps_i, gps_c = _build_phase_gp_vectors(
        mode, Z, vars_indep, vars_corr_v, coupling, Δt_vec;
        noise, θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace
    )
    return PropType(gps_i, gps_c, vars_indep, vars_corr_v, Δt_vec)
end

function PhaseDeltaPropagator(z::_Input; kwargs...)
    _phase_propagator(PhaseDeltaPropagator, DeltaMode(), z; kwargs...)
end
function PhaseValuePropagator(z::_Input; kwargs...)
    _phase_propagator(PhaseValuePropagator, ValueMode(), z; kwargs...)
end

function JointPhasePropagator(z::_Input; kwargs...)
    delta = PhaseDeltaPropagator(z; kwargs...)
    value = PhaseValuePropagator(z; kwargs...)
    return JointPhasePropagator(delta, value)
end

## Convenience dispatcher ##

## Shared GP kwarg bundler (avoids repetition across the three Propagator overloads) ##

function _gp_kw(;
        θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace)
    (; θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace)
end

"""
    Propagator(z, y; prop_mode=JointMode(), extend_phase=false, corr=nothing, vars_corr=nothing, …)
    Propagator(z;    prop_mode=JointMode(), corr=nothing, vars_corr=nothing, …)
    Propagator(emb;  prop_mode=JointMode(), extend_phase=false, …)

Fit a propagator.

- `prop_mode::`[`PropMode`](@ref): rollout rule ([`DeltaMode`](@ref) /
  [`ValueMode`](@ref) / [`JointMode`](@ref)).
- `corr`: output-coupling strategy. `false`/[`Independent`](@ref)`()` trains
  independent GPs; `true`/[`ResidualCopula`](@ref)`()` couples via [`ResidualCopulaGP`](@ref);
  [`ResidualPCA`](@ref)`()` via [`ResidualPCAGP`](@ref). Left at its default
  (`nothing`), resolves to `true` if `vars_corr` is given, else `false`. Coupling
  hyperparameters are fields of the spec (e.g. `ResidualPCA(pratio=…)`).
- `vars_corr`: restricts coupling to a subset (default `nothing` = all); the
  rest use independent GPs.
- `extend_phase::Bool=false`: train the GP(s) on `vcat(Y_std, z)` instead of
  just `z`. `Y_std` is `y` standardized by a `ZScoreTransform` fit fresh
  here, from `y` alone — self-contained, no `Embedding` needed. Returns an
  [`ExtendedDataDeltaPropagator`](@ref)/[`ExtendedDataValuePropagator`](@ref)/
  [`JointExtendedDataPropagator`](@ref) instead of the usual concrete type;
  the fitted transform travels with it (`.transform`), so rollout
  (`ExtendedDataDynamics`) can replay the same standardization.

  !!! note
      `Propagator(emb::Embedding, y; extend_phase=true, …)` behaves
      differently: `emb.encoder` knows which variables `emb.z` already
      carries raw, and only prepends the rest. If `emb`'s encoder reduced
      nothing, `extend_phase=true` is a no-op (`@warn`, plain propagator
      returned) — so the return type isn't guaranteed to be `Extended*`
      just because `extend_phase=true` was passed. This bare `(z, y)`
      method has no `Embedding` to consult, so it always prepends every row
      of `y`.
- `asinh::Bool=false`: fit the GP(s) against `asinh(zscore(y))` instead of
  raw `y` — unlike `log`/Box-Cox, defined for the zero/negative values
  `DeltaMode` increments can take (see `Decoder`'s `asinh` kwarg for the
  full rationale). Self-contained, and independent of any `asinh` used to
  fit `z`'s `Embedding` (see `Propagator(emb, y; ...)`, which uses that
  choice for the *input* side only). Returns a
  [`TransformedDataPropagator`](@ref) whose predictions are reported in
  native `y` units automatically. The z-scoring step is NaN-tolerant per
  row — see [`_fit_std`](@ref).

GP training: `noise::`[`NoiseModel`](@ref) (default
[`Heteroscedastic`](@ref)`()`), `θ_init`, `kernel`, `δ`, `δ_max`,
`optimizer`, `backend`, `iterations`, `g_tol`, `show_trace`.

!!! warning
    A `NaN`-contaminated training pair at a given lag (from `missing`/`NaN` in the input)
    is dropped before fitting that lag's GP, with a `@warn` naming the count.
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
        kernel::Kernel = Matern52Kernel(),
        δ::Real = 1.0e-9,
        δ_max::Real = 1.0e-3,
        optimizer = nothing,
        backend = nothing,
        iterations::Int = 1_000,
        g_tol::Union{Nothing, Real} = nothing,
        show_trace::Bool = false
)
    kw = (; vars,
        corr,
        vars_corr,
        asinh,
        Δt,
        noise,
        _gp_kw(; θ_init, kernel, δ, δ_max, optimizer,
            backend, iterations, g_tol, show_trace)...)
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
        kernel::Kernel = Matern52Kernel(),
        δ::Real = 1.0e-9,
        δ_max::Real = 1.0e-3,
        optimizer = nothing,
        backend = nothing,
        iterations::Int = 1_000,
        g_tol::Union{Nothing, Real} = nothing,
        show_trace::Bool = false
)
    kw = (; corr,
        vars_corr,
        Δt,
        noise,
        _gp_kw(; θ_init, kernel, δ, δ_max, optimizer,
            backend, iterations, g_tol, show_trace)...)
    if prop_mode isa DeltaMode
        return PhaseDeltaPropagator(z; kw...)
    elseif prop_mode isa ValueMode
        return PhaseValuePropagator(z; kw...)
    else
        return JointPhasePropagator(z; kw...)
    end
end

"""
    Propagator(emb::Embedding, y; prop_mode=JointMode(), extend_phase=nothing, corr=false,
               asinh=nothing, …)

Convenience wrapper. Fits a data propagator using the phase coordinates from
`emb` and training data `y`. Nothing about how `emb` was fit feeds into how
the returned propagator standardizes or transforms `y`. See
[`Propagator`](@ref)'s `z, y` method for what `extend_phase`/`asinh` do.

`extend_phase` here only prepends the variables `emb.encoder` reduced
(never the full `y`, unlike the bare `(z, y)` method) — an already-raw
variable in `emb.z` is never duplicated. `nothing` (default) and `true` extend;
`false` does not. If `emb`'s encoder reduced nothing, this returns a plain
propagator (with a `@warn` only for an explicit `true`), so the return type isn't
guaranteed to be `Extended*`.

`asinh::Union{Nothing,Bool}=nothing`, left unset, mirrors
`has_asinh(emb.encoder)` — the one default `emb` sets. Pass `true`/`false`
to override.

GP training: `noise::`[`NoiseModel`](@ref), `θ_init`, `kernel`, `δ`, `δ_max`,
`optimizer`, `backend`, `iterations`, `g_tol`, `show_trace`.
"""
function Propagator(
        emb::Embedding,
        y::_Target;
        prop_mode::PropMode = JointMode(),
        extend_phase::Union{Nothing, Bool} = nothing,
        vars::Union{Int, AbstractVector{Int}, Nothing} = nothing,
        corr::Union{Nothing, Bool, MultiOutput} = nothing,
        vars_corr::Union{Nothing, AbstractVector{Int}} = nothing,
        asinh::Union{Nothing, Bool} = nothing,
        Δt::Union{Int, AbstractVector{Int}} = 1,
        noise::NoiseModel = ImprovedMLHGP(),
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = Matern52Kernel(),
        δ::Real = 1.0e-9,
        δ_max::Real = 1.0e-3,
        optimizer = nothing,
        backend = nothing,
        iterations::Int = 1_000,
        g_tol::Union{Nothing, Real} = nothing,
        show_trace::Bool = false
)
    asinh_target = isnothing(asinh) ? has_asinh(emb.encoder) : asinh
    gp_kw = _gp_kw(;
        θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace)

    plain() = Propagator(emb.z, y;
        prop_mode, extend_phase = false, vars, corr, vars_corr,
        asinh = asinh_target, Δt, noise, gp_kw...)

    extend_phase === false && return plain()

    vars_extend = _reduced_vars(emb.encoder)
    if isempty(vars_extend)
        if extend_phase === true
            @warn "extend_phase=true has no effect for this Embedding: every input " *
                  "variable already appears unreduced in the phase representation `emb.z` " *
                  "— returning a plain (non-extended) propagator instead."
        end
        return plain()
    end
    return _extended_data_propagator(emb.z, y;
        prop_mode, vars, vars_extend, corr, vars_corr, asinh = asinh_target, Δt, noise, gp_kw...)
end

function Propagator(emb::Embedding; corr::Union{Nothing, Bool, MultiOutput} = nothing,
        vars_corr::Union{Nothing, AbstractVector{Int}} = nothing, kwargs...)
    Propagator(emb.z; corr, vars_corr, kwargs...)
end

function JointExtendedDataPropagator(emb::Embedding, y::_Target; kwargs...)
    return Propagator(emb, y; prop_mode = JointMode(), extend_phase = true, kwargs...)
end
