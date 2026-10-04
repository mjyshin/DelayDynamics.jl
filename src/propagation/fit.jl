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
                Z_in = Z[:, 1:(n - l)]
                Y_out = _lag_target(mode, Y, vars, l, n)
                Z_in_l, Y_out_l = _drop_nan_pairs(Z_in, Y_out, "lag $l")
                fit(GaussianProcess, ColVecs(Z_in_l),
                    ColVecs(Y_out_l); noise, multi, fit_kw...)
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
                Z_in = Z[:, 1:(n - l)]
                Z_out = _lag_target(mode, Z, vars, l, n)
                Z_in_l, Z_out_l = _drop_nan_pairs(Z_in, Z_out, "lag $l")
                fit(GaussianProcess, ColVecs(Z_in_l),
                    ColVecs(Z_out_l); noise, multi, fit_kw...)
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
        corr,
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
    vars_indep, vars_corr_v, coupling = _resolve_corr(all_vars, corr)
    gps_i, gps_c = _build_gp_vectors(
        mode, Z, Yt, vars_indep, vars_corr_v, coupling, Δt_vec;
        noise, θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace
    )
    return PropType(gps_i, gps_c, vars_indep, vars_corr_v, Δt_vec)
end

# The fitted data transform for a fit on raw targets `Y`: `transf` when it is inherited
# (from an `Embedding`), else the `transform` spec fitted on `Y`.
function _resolve_transf(Y::AbstractMatrix, transform, transf)
    transf === nothing || return transf
    return _fit_transf(Y, transform)
end

# Wrap a fully composed propagator so its public outputs are in raw `y` units
_wrap_transf(prop, ::NoStage) = prop
_wrap_transf(prop, tr::RowTransform) = TransformedDataPropagator(prop, tr)

# Shared delta/value implementation (explicit, not a runtime @eval, so it precompiles).
# Returns `(propagator, transf)`: the plain propagator, fit on `u = transf(y)`, and the
# fitted transform. Never wraps the result — it may still be composed further
# (JointDataPropagator, ExtendedData*), and only a public constructor decides whether to
# wrap the fully composed result in a TransformedDataPropagator.
function _data_propagator(
        ::Type{PropType}, mode::PropMode,
        z::_Input, y::_Target;
        prop::Union{Nothing, _Rows} = nothing,
        corr = nothing,
        transform = nothing,
        transf::Union{Nothing, NoStage, RowTransform} = nothing,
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
    Y_raw = _targets_to_colmajor(y)
    tr = _resolve_transf(Y_raw, transform, transf)
    Yt = _align_yz(Z, _forward(tr, Y_raw))
    all_vars = _resolve_vars(Yt, prop)
    propagator = _build_data_propagator(PropType, mode, Z, Yt, all_vars;
        corr, Δt, noise, θ_init, kernel, δ, δ_max,
        optimizer, backend, iterations, g_tol, show_trace)
    return propagator, tr
end

function DataDeltaPropagator(z::_Input, y::_Target; kwargs...)
    propagator, tr = _data_propagator(DataDeltaPropagator, DeltaMode(), z, y; kwargs...)
    return _wrap_transf(propagator, tr)
end
function DataValuePropagator(z::_Input, y::_Target; kwargs...)
    propagator, tr = _data_propagator(DataValuePropagator, ValueMode(), z, y; kwargs...)
    return _wrap_transf(propagator, tr)
end

# Resolves the data transform once and fits delta/value off the same `Yt`.
function JointDataPropagator(
        z::_Input, y::_Target;
        prop::Union{Nothing, _Rows} = nothing,
        corr = nothing,
        transform = nothing,
        transf::Union{Nothing, NoStage, RowTransform} = nothing,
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
    Y_raw = _targets_to_colmajor(y)
    tr = _resolve_transf(Y_raw, transform, transf)
    Yt = _align_yz(Z, _forward(tr, Y_raw))
    all_vars = _resolve_vars(Yt, prop)
    fit_kw = (; corr, Δt, noise, θ_init, kernel, δ, δ_max,
        optimizer, backend, iterations, g_tol, show_trace)
    delta = _build_data_propagator(
        DataDeltaPropagator, DeltaMode(), Z, Yt, all_vars; fit_kw...)
    value = _build_data_propagator(
        DataValuePropagator, ValueMode(), Z, Yt, all_vars; fit_kw...)
    joint = JointDataPropagator(delta, value)
    return _wrap_transf(joint, tr)
end

## Extended data propagator constructors ##
# `extend` trains the GP(s) on `vcat(U_std, Z)`. `U_std` is `u = transf(y)` standardized
# by a `ZScoreTransform` fit fresh here, on the propagator's own (aligned) `u` — never on
# anything belonging to an `Embedding`/`Encoder`. The fit travels inside the result
# (`.transform`, see `types.jl`), so rollout can replay it (see `_input_std`,
# `dynamics/step.jl`), on rollout buffers that already hold `u`.
function _extended_data_propagator(
        z::_Input, y::_Target;
        prop_mode::PropMode,
        prop::Union{Nothing, _Rows} = nothing,
        vars_extend::Union{Nothing, AbstractVector{Int}} = nothing,
        corr = nothing,
        transform = nothing,
        transf::Union{Nothing, NoStage, RowTransform} = nothing,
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
    Y_raw = _targets_to_colmajor(y)
    tr = _resolve_transf(Y_raw, transform, transf)
    Y = _align_yz(Z, _forward(tr, Y_raw))   # `u`, aligned with `Z`
    std, Y_std = _fit_std(Y)

    vars_extend = isnothing(vars_extend) ? collect(1:size(Y, 1)) :
                  sort(unique(Int.(vars_extend)))
    issubset(vars_extend, 1:size(Y, 1)) || throw(ArgumentError(
        "vars_extend must be a subset of 1:$(size(Y, 1)), got $vars_extend"))
    isempty(vars_extend) && throw(ArgumentError(
        "vars_extend must be non-empty — an ExtendedData*Propagator always prepends at " *
        "least one raw variable; use extend=false for a plain propagator"))
    Z_ext = vcat(view(Y_std, vars_extend, :), Z)
    std_ext = _slice_std(std, vars_extend)  # what gets stored/replayed at rollout time

    all_vars = _resolve_vars(Y, prop)
    Yt = Y
    fit_kw = (; corr, Δt, noise, θ_init, kernel, δ, δ_max,
        optimizer, backend, iterations, g_tol, show_trace)

    if prop_mode isa JointMode
        delta = _build_data_propagator(
            DataDeltaPropagator, DeltaMode(), Z_ext, Yt, all_vars; fit_kw...)
        value = _build_data_propagator(
            DataValuePropagator, ValueMode(), Z_ext, Yt, all_vars; fit_kw...)
        joint = JointExtendedDataPropagator(
            ExtendedDataDeltaPropagator(delta, std_ext, vars_extend),
            ExtendedDataValuePropagator(value, std_ext, vars_extend))
        return _wrap_transf(joint, tr)
    end
    PropType = prop_mode isa DeltaMode ? DataDeltaPropagator : DataValuePropagator
    WrapType = prop_mode isa DeltaMode ? ExtendedDataDeltaPropagator :
               ExtendedDataValuePropagator
    raw = _build_data_propagator(PropType, prop_mode, Z_ext, Yt, all_vars; fit_kw...)
    wrapped = WrapType(raw, std_ext, vars_extend)
    return _wrap_transf(wrapped, tr)
end

"""
    JointExtendedDataPropagator(z, y; kwargs...)

Standalone convenience constructor. It is equivalent to `Propagator(z, y;
prop_mode=JointMode(), extend=true, kwargs...)`. See [`Propagator`](@ref) for the
`extend` mechanism.

Note: the `Propagator(embedding::Embedding, y; ...)` method of the same name/family
(`JointExtendedDataPropagator(embedding, y; ...)`, `propagation/fit.jl`) can return a plain
`JointDataPropagator` instead, when `embedding`'s encoder reduced nothing. This bare `(z, y)`
method has no such downgrade: it has no `Embedding` in scope to check against, so it
always returns a genuinely extended propagator.
"""
function JointExtendedDataPropagator(z::_Input, y::_Target; kwargs...)
    Propagator(z, y; prop_mode = JointMode(), extend = true, kwargs...)
end

## Phase propagator constructors ##

function _phase_propagator(
        ::Type{PropType}, mode::PropMode,
        z::_Input;
        corr = nothing,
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
    vars_indep, vars_corr_v, coupling = _resolve_corr(all_vars, corr)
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
    Propagator(z, y; prop_mode=JointMode(), prop=nothing, corr=nothing, extend=false, …)
    Propagator(z;    prop_mode=JointMode(), corr=nothing, …)
    Propagator(embedding, y; prop_mode=JointMode(), prop=nothing, corr=nothing, extend=nothing, …)

Fit a propagator.

- `prop_mode::`[`PropMode`](@ref): rollout rule ([`DeltaMode`](@ref) /
  [`ValueMode`](@ref) / [`JointMode`](@ref)).
- `prop`: the rows of `y` to propagate (`Int` or vector). Default `nothing`, all rows.
- `corr`: which outputs to couple, and how. `nothing` (default) trains independent GPs. A
  [`MultiOutput`](@ref) spec ([`ResidualCopula`](@ref)`()`, [`ResidualPCA`](@ref)`()`)
  couples every output; rows (at least 2) couple those rows with `ResidualCopula()`;
  `rows => spec` couples those rows with `spec`. The other outputs use independent GPs.
- `extend`: train the GP(s) on `vcat(Y_std, z)` instead of just `z`. `false` (default)
  does not extend, `true` extends with every row of `y`, and rows extend with those rows.
  `Y_std` is `y` standardized by a `ZScoreTransform` fit here, from `y` alone. Returns an
  [`ExtendedDataDeltaPropagator`](@ref)/[`ExtendedDataValuePropagator`](@ref)/
  [`JointExtendedDataPropagator`](@ref); the fitted transform travels with it
  (`.transform`), so rollout (`ExtendedDataDynamics`) can replay the same standardization.
  See the `embedding` method below for its different default.
- `transform=nothing`: a per-variable data transform, fitted on `y` with the grammar and
  rules of [`Embedding`](@ref)'s `transform`. The GP(s) are fit on `u = f(y / s)`.
  Returns a [`TransformedDataPropagator`](@ref), which takes `y` and reports predictions
  in raw `y` units.

GP training: `noise::`[`NoiseModel`](@ref) (default
[`Heteroscedastic`](@ref)`()`), `θ_init`, `kernel`, `δ`, `δ_max`,
`optimizer`, `backend`, `iterations`, `g_tol`, `show_trace`.

## `Propagator(embedding::Embedding, y; ...)`

Fits a data propagator on `embedding.z`. It inherits `embedding`'s fitted `transform`
([`data_transform`](@ref)), so `y` is raw data, as for `Embedding`; passing a `transform`
here throws `ArgumentError`. `extend` defaults to `nothing` here:

| `extend` | Rows prepended |
|---|---|
| `nothing` (default) | the variables `embedding.encoder` reduced; none (plain propagator) if it reduced nothing |
| `true` | the same, but with a `@warn` if `embedding.encoder` reduced nothing |
| `false` | none |
| rows | exactly those rows (a `@warn` names any row already raw in `embedding.z`) |

`Propagator(embedding; ...)` fits a phase propagator on `embedding.z`.

!!! warning
    A `NaN`-contaminated training pair at a given lag (from `missing`/`NaN` in the input)
    is dropped before fitting that lag's GP, with a `@warn` naming the count.
"""
function Propagator(
        z::_Input,
        y::_Target;
        prop_mode::PropMode = JointMode(),
        prop::Union{Nothing, _Rows} = nothing,
        corr = nothing,
        extend::Union{Nothing, Bool, _Rows} = false,
        transform = nothing,
        transf::Union{Nothing, NoStage, RowTransform} = nothing,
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
    kw = (; prop,
        corr,
        transform,
        transf,
        Δt,
        noise,
        _gp_kw(; θ_init, kernel, δ, δ_max, optimizer,
            backend, iterations, g_tol, show_trace)...)
    if extend isa _Rows
        return _extended_data_propagator(
            z, y; prop_mode, vars_extend = _extend_rows(extend), kw...)
    end
    extend === true && return _extended_data_propagator(z, y; prop_mode, kw...)
    if prop_mode isa DeltaMode
        return DataDeltaPropagator(z, y; kw...)
    elseif prop_mode isa ValueMode
        return DataValuePropagator(z, y; kw...)
    else
        return JointDataPropagator(z, y; kw...)
    end
end

# Normalize explicit `extend` rows; an empty selection is `extend = false`
function _extend_rows(extend::_Rows)
    rows = extend isa Int ? [extend] : sort(unique(collect(Int, extend)))
    isempty(rows) && throw(ArgumentError(
        "extend = [] prepends nothing; use extend = false for a plain propagator"))
    return rows
end

function Propagator(
        z::_Input;
        prop_mode::PropMode = JointMode(),
        corr = nothing,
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

function Propagator(
        embedding::Embedding,
        y::_Target;
        prop_mode::PropMode = JointMode(),
        prop::Union{Nothing, _Rows} = nothing,
        corr = nothing,
        extend::Union{Nothing, Bool, _Rows} = nothing,
        transform = nothing,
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
    _check_inherited_transform(transform, "Propagator")
    gp_kw = _gp_kw(;
        θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace)
    kw = (; prop_mode, prop, corr, transf = data_transform(embedding), Δt, noise, gp_kw...)

    extend === false && return Propagator(embedding.z, y; extend = false, kw...)
    if extend isa _Rows
        rows = _extend_rows(extend)
        raw = setdiff(rows, _reduced_vars(embedding.encoder))
        isempty(raw) || @warn "extend rows $raw already appear unreduced in the phase " *
              "representation `embedding.z`; they are prepended again."
        return _extended_data_propagator(embedding.z, y; vars_extend = rows, kw...)
    end

    vars_extend = _reduced_vars(embedding.encoder)
    if isempty(vars_extend)
        if extend === true
            @warn "extend=true has no effect for this Embedding: every input " *
                  "variable already appears unreduced in the phase representation `embedding.z` " *
                  "— returning a plain (non-extended) propagator instead."
        end
        return Propagator(embedding.z, y; extend = false, kw...)
    end
    return _extended_data_propagator(embedding.z, y; vars_extend, kw...)
end

Propagator(embedding::Embedding; kwargs...) = Propagator(embedding.z; kwargs...)

function JointExtendedDataPropagator(embedding::Embedding, y::_Target; kwargs...)
    return Propagator(embedding, y; prop_mode = JointMode(), extend = true, kwargs...)
end
