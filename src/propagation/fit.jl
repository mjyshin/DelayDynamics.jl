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
        dt::Vector{Int};
        noise::NoiseModel,
        multi::MultiOutput,
        init_params::NamedTuple,
        kernel::Kernel,
        jitter::Real,
        max_jitter::Real,
        optimizer,
        autodiff,
        iterations::Int,
        g_tol::Union{Nothing, Real},
        show_trace::Bool
)
    n = size(Y, 2)
    fit_kw = (; init_params, kernel, jitter, max_jitter, iterations, g_tol, show_trace)
    isnothing(optimizer) || (fit_kw = merge(fit_kw, (; optimizer)))
    isnothing(autodiff) || (fit_kw = merge(fit_kw, (; autodiff)))
    return [begin
                Z_in = Z[:, 1:(n - l)]
                Y_out = _lag_target(mode, Y, vars, l, n)
                Z_in_l, Y_out_l = _drop_nan_pairs(Z_in, Y_out, "lag $l")
                fit(GaussianProcess, ColVecs(Z_in_l),
                    ColVecs(Y_out_l); noise, multi, fit_kw...)
            end
            for l in dt]
end

# Fit K MO GPs for phase propagators.
function _fit_phase_gps(
        mode::PropMode,
        Z::AbstractMatrix,
        vars::Vector{Int},
        dt::Vector{Int};
        noise::NoiseModel,
        multi::MultiOutput,
        init_params::NamedTuple,
        kernel::Kernel,
        jitter::Real,
        max_jitter::Real,
        optimizer,
        autodiff,
        iterations::Int,
        g_tol::Union{Nothing, Real},
        show_trace::Bool
)
    n = size(Z, 2)
    fit_kw = (; init_params, kernel, jitter, max_jitter, iterations, g_tol, show_trace)
    isnothing(optimizer) || (fit_kw = merge(fit_kw, (; optimizer)))
    isnothing(autodiff) || (fit_kw = merge(fit_kw, (; autodiff)))
    return [begin
                Z_in = Z[:, 1:(n - l)]
                Z_out = _lag_target(mode, Z, vars, l, n)
                Z_in_l, Z_out_l = _drop_nan_pairs(Z_in, Z_out, "lag $l")
                fit(GaussianProcess, ColVecs(Z_in_l),
                    ColVecs(Z_out_l); noise, multi, fit_kw...)
            end
            for l in dt]
end

function _build_gp_vectors(
        mode::PropMode,
        Z::AbstractMatrix, Y::AbstractMatrix,
        vars_independent::Vector{Int}, vars_correlated::Vector{Int}, coupling::MultiOutput,
        dt::Vector{Int};
        noise::NoiseModel, init_params, kernel, jitter, max_jitter,
        optimizer, autodiff, iterations, g_tol, show_trace
)
    gp_kw = (;
        noise, init_params, kernel, jitter, max_jitter,
        optimizer, autodiff, iterations, g_tol, show_trace)
    gps_independent = isempty(vars_independent) ? nothing :
                      _fit_data_gps(
        mode, Z, Y, vars_independent, dt; multi = Independent(), gp_kw...)
    gps_correlated = isempty(vars_correlated) ? nothing :
                     _fit_data_gps(
        mode, Z, Y, vars_correlated, dt; multi = coupling, gp_kw...)
    return gps_independent, gps_correlated
end

function _build_phase_gp_vectors(
        mode::PropMode, Z::AbstractMatrix,
        vars_independent::Vector{Int}, vars_correlated::Vector{Int}, coupling::MultiOutput,
        dt::Vector{Int};
        noise::NoiseModel, init_params, kernel, jitter, max_jitter,
        optimizer, autodiff, iterations, g_tol, show_trace
)
    gp_kw = (;
        noise, init_params, kernel, jitter, max_jitter,
        optimizer, autodiff, iterations, g_tol, show_trace)
    gps_independent = isempty(vars_independent) ? nothing :
                      _fit_phase_gps(
        mode, Z, vars_independent, dt; multi = Independent(), gp_kw...)
    gps_correlated = isempty(vars_correlated) ? nothing :
                     _fit_phase_gps(
        mode, Z, vars_correlated, dt; multi = coupling, gp_kw...)
    return gps_independent, gps_correlated
end

## Data propagator constructors ##

# Pure GP-fitting tail (resolves dt/correlate, runs the fit, no transform decisions), shared
# by every data-propagator constructor after it resolves `Yt`/`vars_propagated`.
function _build_data_propagator(
        ::Type{PropType}, mode::PropMode, Z::AbstractMatrix,
        Yt::AbstractMatrix, vars_propagated::Vector{Int};
        correlate,
        dt::Union{Int, AbstractVector{Int}},
        noise::NoiseModel,
        init_params::NamedTuple,
        kernel::Kernel,
        jitter::Real,
        max_jitter::Real,
        optimizer,
        autodiff,
        iterations::Int,
        g_tol::Union{Nothing, Real},
        show_trace::Bool
) where {PropType}
    dt_vec = dt isa Int ? [dt] : sort(unique(collect(Int, dt)))
    vars_independent, vars_correlated, coupling = _parse_correlate(
        vars_propagated, correlate, "data propagator rows")
    gps_independent, gps_correlated = _build_gp_vectors(
        mode, Z, Yt, vars_independent, vars_correlated, coupling, dt_vec;
        noise, init_params, kernel, jitter, max_jitter,
        optimizer, autodiff, iterations, g_tol, show_trace
    )
    return PropType(
        gps_independent, gps_correlated, vars_independent, vars_correlated, dt_vec)
end

# Wrap a fully composed propagator so its public outputs are in raw `y` units
_wrap_transf(prop, ::NoStage) = prop
_wrap_transf(prop, tr::RowTransform) = TransformedDataPropagator(prop, tr)

# Shared delta/value implementation (explicit, not a runtime @eval, so it precompiles).
# Returns `(propagator, tr)`: the plain propagator, fit on `u = tr(y)`, and the
# fitted transform. Never wraps the result — it may still be composed further
# (JointDataPropagator, ExtendedData*), and only a public constructor decides whether to
# wrap the fully composed result in a TransformedDataPropagator.
function _data_propagator(
        ::Type{PropType}, mode::PropMode,
        z::_Input, y::_Target;
        propagate::Union{Nothing, _Rows} = nothing,
        correlate = nothing,
        transform = nothing,
        bound = nothing,
        dt::Union{Int, AbstractVector{Int}} = 1,
        noise::NoiseModel = ImprovedMLHGP(),
        init_params::NamedTuple = NamedTuple(),
        kernel::Kernel = Matern52Kernel(),
        jitter::Real = 1.0e-9,
        max_jitter::Real = 1.0e-3,
        optimizer = nothing,
        autodiff = nothing,
        iterations::Int = 1_000,
        g_tol::Union{Nothing, Real} = nothing,
        show_trace::Bool = false
) where {PropType}
    Z = _to_colmajor(z)
    Y_raw = _targets_to_colmajor(y)
    tr = _fit_transf(Y_raw, transform; bound)
    Yt = _align_yz(Z, _forward(tr, Y_raw))
    vars_propagated = _parse_vars(propagate, axes(Yt, 1), "propagate", "the rows of y")
    propagator = _build_data_propagator(PropType, mode, Z, Yt, vars_propagated;
        correlate, dt, noise, init_params, kernel, jitter, max_jitter,
        optimizer, autodiff, iterations, g_tol, show_trace)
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
        propagate::Union{Nothing, _Rows} = nothing,
        correlate = nothing,
        transform = nothing,
        bound = nothing,
        dt::Union{Int, AbstractVector{Int}} = 1,
        noise::NoiseModel = ImprovedMLHGP(),
        init_params::NamedTuple = NamedTuple(),
        kernel::Kernel = Matern52Kernel(),
        jitter::Real = 1.0e-9,
        max_jitter::Real = 1.0e-3,
        optimizer = nothing,
        autodiff = nothing,
        iterations::Int = 1_000,
        g_tol::Union{Nothing, Real} = nothing,
        show_trace::Bool = false
)
    Z = _to_colmajor(z)
    Y_raw = _targets_to_colmajor(y)
    tr = _fit_transf(Y_raw, transform; bound)
    Yt = _align_yz(Z, _forward(tr, Y_raw))
    vars_propagated = _parse_vars(propagate, axes(Yt, 1), "propagate", "the rows of y")
    fit_kw = (; correlate, dt, noise, init_params, kernel, jitter, max_jitter,
        optimizer, autodiff, iterations, g_tol, show_trace)
    delta = _build_data_propagator(
        DataDeltaPropagator, DeltaMode(), Z, Yt, vars_propagated; fit_kw...)
    value = _build_data_propagator(
        DataValuePropagator, ValueMode(), Z, Yt, vars_propagated; fit_kw...)
    joint = JointDataPropagator(delta, value)
    return _wrap_transf(joint, tr)
end

## Extended data propagator constructors ##
# `extend_phase` trains the GP(s) on `vcat(U_std, Z)`. `U_std` is `u = tr(y)` standardized
# by a `ZScoreTransform` fit fresh here, on the propagator's own (aligned) `u` — never on
# anything belonging to an `Embedding`/`Encoder`. The fit travels inside the result
# (`.std_extend`, see `types.jl`), so rollout can replay it (see `_input_std`,
# `dynamics/step.jl`), on rollout buffers that already hold `u`.
function _extended_data_propagator(
        z::_Input, y::_Target;
        prop_mode::PropMode,
        propagate::Union{Nothing, _Rows} = nothing,
        vars_extended::Union{Nothing, AbstractVector{Int}} = nothing,
        correlate = nothing,
        transform = nothing,
        bound = nothing,
        dt::Union{Int, AbstractVector{Int}} = 1,
        noise::NoiseModel = ImprovedMLHGP(),
        init_params::NamedTuple = NamedTuple(),
        kernel::Kernel = Matern52Kernel(),
        jitter::Real = 1.0e-9,
        max_jitter::Real = 1.0e-3,
        optimizer = nothing,
        autodiff = nothing,
        iterations::Int = 1_000,
        g_tol::Union{Nothing, Real} = nothing,
        show_trace::Bool = false
)
    Z = _to_colmajor(z)
    Y_raw = _targets_to_colmajor(y)
    tr = _fit_transf(Y_raw, transform; bound)
    Y = _align_yz(Z, _forward(tr, Y_raw))   # `u`, aligned with `Z`
    std, Y_std = _fit_std(Y)

    vars_extended = _parse_vars(vars_extended, axes(Y, 1), "extend_phase", "the rows of y")
    isempty(vars_extended) && throw(ArgumentError(
        "vars_extended must be non-empty — an ExtendedData*Propagator always prepends at " *
        "least one raw variable; use extend_phase=false for a plain propagator"))
    Z_ext = vcat(view(Y_std, vars_extended, :), Z)
    std_extend = _slice_std(std, vars_extended)  # what gets stored/replayed at rollout time

    vars_propagated = _parse_vars(propagate, axes(Y, 1), "propagate", "the rows of y")
    Yt = Y
    fit_kw = (; correlate, dt, noise, init_params, kernel, jitter, max_jitter,
        optimizer, autodiff, iterations, g_tol, show_trace)

    if prop_mode isa JointMode
        delta = _build_data_propagator(
            DataDeltaPropagator, DeltaMode(), Z_ext, Yt, vars_propagated; fit_kw...)
        value = _build_data_propagator(
            DataValuePropagator, ValueMode(), Z_ext, Yt, vars_propagated; fit_kw...)
        joint = JointExtendedDataPropagator(
            ExtendedDataDeltaPropagator(delta, std_extend, vars_extended),
            ExtendedDataValuePropagator(value, std_extend, vars_extended))
        return _wrap_transf(joint, tr)
    end
    PropType = prop_mode isa DeltaMode ? DataDeltaPropagator : DataValuePropagator
    WrapType = prop_mode isa DeltaMode ? ExtendedDataDeltaPropagator :
               ExtendedDataValuePropagator
    raw = _build_data_propagator(PropType, prop_mode, Z_ext, Yt, vars_propagated; fit_kw...)
    wrapped = WrapType(raw, std_extend, vars_extended)
    return _wrap_transf(wrapped, tr)
end

"""
    JointExtendedDataPropagator(z, y; kwargs...)

Standalone convenience constructor. It is equivalent to `Propagator(z, y;
prop_mode=JointMode(), extend_phase=true, kwargs...)`. See [`Propagator`](@ref) for the
`extend_phase` mechanism.

Note: the `Propagator(embedding::Embedding, y; ...)` method of the same name/family
(`JointExtendedDataPropagator(embedding, y; ...)`, `propagation/fit.jl`) can return a plain
`JointDataPropagator` instead, when `embedding`'s encoder reduced nothing. This bare `(z, y)`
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
        vars_known::Vector{Int} = Int[],
        correlate = nothing,
        dt::Union{Int, AbstractVector{Int}} = 1,
        noise::NoiseModel = ImprovedMLHGP(),
        init_params::NamedTuple = NamedTuple(),
        kernel::Kernel = Matern52Kernel(),
        jitter::Real = 1.0e-9,
        max_jitter::Real = 1.0e-3,
        optimizer = nothing,
        autodiff = nothing,
        iterations::Int = 1_000,
        g_tol::Union{Nothing, Real} = nothing,
        show_trace::Bool = false
) where {PropType}
    Z = _to_colmajor(z)
    P = size(Z, 1)
    vars_out = setdiff(1:P, vars_known)
    dt_vec = dt isa Int ? [dt] : sort(unique(collect(Int, dt)))
    vars_independent, vars_correlated, coupling = _parse_correlate(
        vars_out, correlate, "phase propagator coordinates")
    gps_independent, gps_correlated = _build_phase_gp_vectors(
        mode, Z, vars_independent, vars_correlated, coupling, dt_vec;
        noise, init_params, kernel, jitter, max_jitter,
        optimizer, autodiff, iterations, g_tol, show_trace
    )
    return PropType(
        gps_independent, gps_correlated, vars_independent, vars_correlated, dt_vec)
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
        init_params, kernel, jitter, max_jitter, optimizer, autodiff, iterations, g_tol, show_trace)
    (; init_params, kernel, jitter, max_jitter,
        optimizer, autodiff, iterations, g_tol, show_trace)
end

"""
    Propagator(z, y; prop_mode=JointMode(), propagate=nothing, correlate=nothing, extend_phase=false, …)
    Propagator(z;    prop_mode=JointMode(), correlate=nothing, …)
    Propagator(embedding, y; prop_mode=JointMode(), propagate=nothing, correlate=nothing, extend_phase=nothing, …)

Fit a propagator.

- `prop_mode::`[`PropMode`](@ref): rollout rule ([`DeltaMode`](@ref) /
  [`ValueMode`](@ref) / [`JointMode`](@ref)).
- `propagate`: the rows of `y` to propagate (`Int` or vector). Default `nothing`, all rows.
- `correlate`: which outputs to couple, and how. `nothing` (default) trains independent GPs. A
  [`MultiOutput`](@ref) spec ([`ResidualCopula`](@ref)`()`, [`ResidualPCA`](@ref)`()`)
  couples every output; rows (at least 2) couple those rows with `ResidualCopula()`;
  `rows => spec` couples those rows with `spec`. The other outputs use independent GPs.
- `extend_phase`: train the GP(s) on `vcat(Y_std, z)` instead of just `z`. `false` (default)
  does not extend, `true` extends with every row of `y`, and rows extend with those rows.
  `Y_std` is `y` standardized by a `ZScoreTransform` fit here, from `y` alone. Returns an
  [`ExtendedDataDeltaPropagator`](@ref)/[`ExtendedDataValuePropagator`](@ref)/
  [`JointExtendedDataPropagator`](@ref); the fitted transform travels with it
  (`.std_extend`), so rollout (`ExtendedDataDynamics`) can replay the same standardization.
  See the `embedding` method below for its different default.
- `transform=nothing`: a per-variable data transform. A spec (as for [`Embedding`](@ref))
  is fitted on `y`; a fitted one, e.g. `emb.encoder.transform`, is reused as is, so a
  `Dynamics` built with `emb` accepts the result. The GP(s) are fit on `u = f(y / s)`.
  Returns a [`TransformedDataPropagator`](@ref), with predictions in raw `y` units.
- `bound=nothing`: per-variable data bounds, as for `Embedding`, fitted with `transform`.

GP training: `noise::`[`NoiseModel`](@ref) (default
[`Heteroscedastic`](@ref)`()`), `init_params`, `kernel`, `jitter`, `max_jitter`,
`optimizer`, `autodiff`, `iterations`, `g_tol`, `show_trace`.

## `Propagator(embedding::Embedding, y; ...)`

Fits a data propagator on `embedding.z`. It inherits `embedding`'s fitted `transform`
(`embedding.encoder.transform`), so `y` is raw data, as for `Embedding`; passing a `transform`
here throws `ArgumentError`. `extend_phase` defaults to `nothing` here:

| `extend_phase` | Rows prepended |
|---|---|
| `nothing` (default) | the variables `embedding.encoder` reduced, except [`Seasonal`](@ref) clock rows; none (plain propagator) if that leaves nothing |
| `true` | the same, but with a `@warn` if `embedding.encoder` reduced nothing |
| `false` | none |
| rows | exactly those rows (a `@warn` names any row already raw in `embedding.z`) |

Seasonal clock rows are left out of the default `propagate`; naming one in `propagate` or
`extend_phase` throws.

`Propagator(embedding; ...)` fits a phase propagator on `embedding.z`. It fits no GP for the
phase coordinates of [`Seasonal`](@ref) clock rows: they are known, and its predictions
cover the other coordinates only.

!!! warning
    A `NaN`-contaminated training pair at a given lag (from `missing`/`NaN` in the input)
    is dropped before fitting that lag's GP, with a `@warn` naming the count.
"""
function Propagator(
        z::_Input,
        y::_Target;
        prop_mode::PropMode = JointMode(),
        propagate::Union{Nothing, _Rows} = nothing,
        correlate = nothing,
        extend_phase::Union{Nothing, Bool, _Rows} = false,
        transform = nothing,
        bound = nothing,
        dt::Union{Int, AbstractVector{Int}} = 1,
        noise::NoiseModel = ImprovedMLHGP(),
        init_params::NamedTuple = NamedTuple(),
        kernel::Kernel = Matern52Kernel(),
        jitter::Real = 1.0e-9,
        max_jitter::Real = 1.0e-3,
        optimizer = nothing,
        autodiff = nothing,
        iterations::Int = 1_000,
        g_tol::Union{Nothing, Real} = nothing,
        show_trace::Bool = false
)
    kw = (; propagate,
        correlate,
        transform,
        bound,
        dt,
        noise,
        _gp_kw(; init_params, kernel, jitter, max_jitter, optimizer,
            autodiff, iterations, g_tol, show_trace)...)
    if extend_phase isa _Rows
        return _extended_data_propagator(
            z, y; prop_mode, vars_extended = _parse_extend_phase(extend_phase), kw...)
    end
    extend_phase === true && return _extended_data_propagator(z, y; prop_mode, kw...)
    if prop_mode isa DeltaMode
        return DataDeltaPropagator(z, y; kw...)
    elseif prop_mode isa ValueMode
        return DataValuePropagator(z, y; kw...)
    else
        return JointDataPropagator(z, y; kw...)
    end
end

# Normalize explicit `extend_phase` rows; an empty selection is `extend_phase = false`
function _parse_extend_phase(extend_phase::_Rows)
    vars_extended = extend_phase isa Int ? [extend_phase] :
                    sort(unique(collect(Int, extend_phase)))
    isempty(vars_extended) && throw(ArgumentError(
        "extend_phase = [] prepends nothing; use extend_phase = false for a plain propagator"))
    return vars_extended
end

function Propagator(
        z::_Input;
        prop_mode::PropMode = JointMode(),
        correlate = nothing,
        dt::Union{Int, AbstractVector{Int}} = 1,
        noise::NoiseModel = ImprovedMLHGP(),
        init_params::NamedTuple = NamedTuple(),
        kernel::Kernel = Matern52Kernel(),
        jitter::Real = 1.0e-9,
        max_jitter::Real = 1.0e-3,
        optimizer = nothing,
        autodiff = nothing,
        iterations::Int = 1_000,
        g_tol::Union{Nothing, Real} = nothing,
        show_trace::Bool = false
)
    kw = (; correlate,
        dt,
        noise,
        _gp_kw(; init_params, kernel, jitter, max_jitter, optimizer,
            autodiff, iterations, g_tol, show_trace)...)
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
        propagate::Union{Nothing, _Rows} = nothing,
        correlate = nothing,
        extend_phase::Union{Nothing, Bool, _Rows} = nothing,
        transform = nothing,
        dt::Union{Int, AbstractVector{Int}} = 1,
        noise::NoiseModel = ImprovedMLHGP(),
        init_params::NamedTuple = NamedTuple(),
        kernel::Kernel = Matern52Kernel(),
        jitter::Real = 1.0e-9,
        max_jitter::Real = 1.0e-3,
        optimizer = nothing,
        autodiff = nothing,
        iterations::Int = 1_000,
        g_tol::Union{Nothing, Real} = nothing,
        show_trace::Bool = false
)
    _check_inherited_transform(transform, "Propagator")
    gp_kw = _gp_kw(;
        init_params, kernel, jitter, max_jitter, optimizer, autodiff, iterations, g_tol, show_trace)
    enc = embedding.encoder
    vars_seasonal = _vars_seasonal(enc)
    propagate = _rows_without_seasonal(propagate, vars_seasonal, indim(enc), "propagate")
    kw = (; prop_mode, propagate, correlate,
        transform = embedding.encoder.transform, dt, noise,
        gp_kw...)

    extend_phase === false && return Propagator(embedding.z, y; extend_phase = false, kw...)
    if extend_phase isa _Rows
        vars_extended = _parse_extend_phase(extend_phase)
        _rows_without_seasonal(vars_extended, vars_seasonal, indim(enc), "extend_phase")
        raw = setdiff(vars_extended, _vars_reduced(embedding.encoder))
        isempty(raw) ||
            @warn "extend_phase rows $raw already appear unreduced in the phase " *
                  "representation `embedding.z`; they are prepended again."
        return _extended_data_propagator(embedding.z, y; vars_extended, kw...)
    end

    vars_extended = setdiff(_vars_reduced(enc), vars_seasonal)
    if isempty(vars_extended)
        if extend_phase === true
            @warn "extend_phase=true has no effect for this Embedding: every input " *
                  "variable already appears unreduced in the phase representation `embedding.z` " *
                  "— returning a plain (non-extended) propagator instead."
        end
        return Propagator(embedding.z, y; extend_phase = false, kw...)
    end
    return _extended_data_propagator(embedding.z, y; vars_extended, kw...)
end

function Propagator(embedding::Embedding; prop_mode::PropMode = JointMode(), kwargs...)
    vars_known = _clock_phase_coords(embedding.encoder)
    prop_mode isa DeltaMode &&
        return PhaseDeltaPropagator(embedding.z; vars_known, kwargs...)
    prop_mode isa ValueMode &&
        return PhaseValuePropagator(embedding.z; vars_known, kwargs...)
    return JointPhasePropagator(embedding.z; vars_known, kwargs...)
end

function JointExtendedDataPropagator(embedding::Embedding, y::_Target; kwargs...)
    return Propagator(embedding, y; prop_mode = JointMode(), extend_phase = true, kwargs...)
end
