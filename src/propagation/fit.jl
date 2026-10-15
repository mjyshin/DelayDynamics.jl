## Propagator training constructors ##

## Shared GP fitting helpers ##

# Build the target for one lag `l` under a rollout mode.
_lag_target(::DeltaMode, A, vars, l, n) = A[vars, (1 + l):n] .- A[vars, 1:(n - l)]
_lag_target(::ValueMode, A, vars, l, n) = A[vars, (1 + l):n]

# Fit one GP per lag in `dt`, from the input columns `Zin` to rows `vars` of `A` (the data
# for a data propagator, the phase point for a phase propagator)
function _fit_lag_gps(
        mode::PropMode, Zin::AbstractMatrix, A::AbstractMatrix, vars::Vector{Int},
        dt::Vector{Int}; multi::MultiOutput, noise::NoiseModel, init_params::NamedTuple,
        kernel::Kernel, jitter::Real, max_jitter::Real, optimizer, autodiff,
        iterations::Int, g_tol::Union{Nothing, Real}, show_trace::Bool
)
    n = size(A, 2)
    fit_kw = (; init_params, kernel, jitter, max_jitter, iterations, g_tol, show_trace)
    isnothing(optimizer) || (fit_kw = merge(fit_kw, (; optimizer)))
    isnothing(autodiff) || (fit_kw = merge(fit_kw, (; autodiff)))
    return [begin
                Z_in, A_out = _drop_nan_pairs(
                    Zin[:, 1:(n - l)], _lag_target(mode, A, vars, l, n), "lag $l")
                fit(GaussianProcess, ColVecs(Z_in),
                    ColVecs(A_out); noise, multi, fit_kw...)
            end
            for l in dt]
end

function _fit_predictor(
        mode::PropMode, Zin, A, vars::Vector{Int}; correlate, dt::Vector{Int},
        what::String, gp_kw...)
    vars_independent, vars_correlated, coupling = _parse_correlate(vars, correlate, what)
    gps_independent = isempty(vars_independent) ? nothing :
                      _fit_lag_gps(mode, Zin, A, vars_independent, dt;
        multi = Independent(), gp_kw...)
    gps_correlated = isempty(vars_correlated) ? nothing :
                     _fit_lag_gps(
        mode, Zin, A, vars_correlated, dt; multi = coupling, gp_kw...)
    return Predictor(gps_independent, gps_correlated, vars_independent, vars_correlated)
end

# A `Propagator` for `DeltaMode`/`ValueMode`, a `JointPropagator` for `JointMode`
function _fit_propagator(
        prop_mode::PropMode, output, input, Zin, A, vars::Vector{Int};
        correlate, dt::Union{Int, AbstractVector{Int}}, gp_kw...)
    dt_vec = dt isa Int ? [dt] : sort(unique(collect(Int, dt)))
    what = output isa DataOutput ? "data propagator rows" : "phase propagator coordinates"
    fit_mode(mode) = Propagator(mode, output, input,
        _fit_predictor(mode, Zin, A, vars; correlate, dt = dt_vec, what, gp_kw...), dt_vec)
    prop_mode isa JointMode &&
        return JointPropagator(fit_mode(DeltaMode()), fit_mode(ValueMode()))
    return fit_mode(prop_mode)
end

# Wrap a fitted propagator so its public outputs are in raw `y` units
_wrap_transf(prop, ::NoStage) = prop
_wrap_transf(prop, tr::RowTransform) = TransformedPropagator(prop, tr)

# The input of a data propagator: `z`, or `z` below the standardized rows `vars_extended`
_data_input(Z, U, ::Nothing) = PhaseInput(), Z
function _data_input(Z, U, vars_extended::Vector{Int})
    std_extend, U_std = _fit_std(U[vars_extended, :])
    return ExtendedInput(vars_extended, std_extend), vcat(U_std, Z)
end

# Normalize explicit `extend_phase` rows; an empty selection is `extend_phase = false`
function _parse_extend_phase(extend_phase::_Rows)
    vars_extended = extend_phase isa Int ? [extend_phase] :
                    sort(unique(collect(Int, extend_phase)))
    isempty(vars_extended) && throw(ArgumentError(
        "extend_phase = [] prepends nothing; use extend_phase = false for a plain propagator"))
    return vars_extended
end

## Shared GP kwarg bundler (avoids repetition across the Propagator methods) ##

function _gp_kw(;
        init_params, kernel, jitter, max_jitter, optimizer, autodiff, iterations, g_tol, show_trace)
    (; init_params, kernel, jitter, max_jitter,
        optimizer, autodiff, iterations, g_tol, show_trace)
end

## Public constructors ##

"""
    Propagator(z, y; prop_mode=JointMode(), propagate=nothing, correlate=nothing, extend_phase=false, …)
    Propagator(z;    prop_mode=JointMode(), correlate=nothing, …)
    Propagator(embedding, y; prop_mode=JointMode(), propagate=nothing, correlate=nothing, extend_phase=nothing, …)

Fit a propagator.

- `prop_mode::`[`PropMode`](@ref): rollout rule ([`DeltaMode`](@ref) /
  [`ValueMode`](@ref) give a [`Propagator`](@ref); [`JointMode`](@ref) gives a
  [`JointPropagator`](@ref)).
- `propagate`: the rows of `y` to propagate (`Int` or vector). Default `nothing`, all rows.
- `correlate`: which outputs to couple, and how. `nothing` (default) trains independent GPs. A
  [`MultiOutput`](@ref) spec ([`ResidualCopula`](@ref)`()`, [`ResidualPCA`](@ref)`()`)
  couples every output; rows (at least 2) couple those rows with `ResidualCopula()`;
  `rows => spec` couples those rows with `spec`. The other outputs use independent GPs.
- `extend_phase`: train the GP(s) on `vcat(Y_std, z)` instead of just `z`. `false` (default)
  does not extend, `true` extends with every row of `y`, and rows extend with those rows.
  `Y_std` is `y` standardized by a `ZScoreTransform` fit here, from `y` alone; it travels in
  the propagator's [`ExtendedInput`](@ref), so a rollout replays the same standardization.
  See the `embedding` method below for its different default.
- `transform=nothing`: a per-variable data transform. A spec (as for [`Embedding`](@ref))
  is fitted on `y`; a fitted one, e.g. `emb.encoder.transform`, is reused as is, so a
  `Dynamics` built with `emb` accepts the result. The GP(s) are fit on `u = f(y / s)`.
  Returns a [`TransformedPropagator`](@ref), with predictions in raw `y` units.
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
    isnothing(extend_phase) && throw(ArgumentError(
        "extend_phase = nothing (the reduced variables) needs an Embedding; " *
        "pass true, false, or rows to Propagator(z, y)"))
    Z = _to_colmajor(z)
    Y_raw = _targets_to_colmajor(y)
    tr = _fit_transf(Y_raw, transform; bound)
    U = _align_yz(Z, _forward(tr, Y_raw))   # `u`, aligned with `Z`
    vars_propagated = _parse_vars(propagate, axes(U, 1), "propagate", "the rows of y")
    vars_extended = extend_phase === false ? nothing :
                    extend_phase === true ? collect(axes(U, 1)) :
                    _parse_vars(
        _parse_extend_phase(extend_phase), axes(U, 1), "extend_phase",
        "the rows of y")
    input, Zin = _data_input(Z, U, vars_extended)
    prop = _fit_propagator(prop_mode, DataOutput(), input, Zin, U, vars_propagated;
        correlate, dt,
        noise,
        _gp_kw(; init_params, kernel, jitter, max_jitter, optimizer,
            autodiff, iterations, g_tol, show_trace)...)
    return _wrap_transf(prop, tr)
end

function Propagator(z::_Input; prop_mode::PropMode = JointMode(), kwargs...)
    _phase_propagator(z; prop_mode, vars_known = Int[], kwargs...)
end

function _phase_propagator(
        z::_Input;
        prop_mode::PropMode,
        vars_known::Vector{Int},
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
    Z = _to_colmajor(z)
    vars = setdiff(1:size(Z, 1), vars_known)
    return _fit_propagator(prop_mode, PhaseOutput(), PhaseInput(), Z, Z, vars;
        correlate, dt,
        noise,
        _gp_kw(; init_params, kernel, jitter, max_jitter, optimizer,
            autodiff, iterations, g_tol, show_trace)...)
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
        return Propagator(embedding.z, y; extend_phase = vars_extended, kw...)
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
    return Propagator(embedding.z, y; extend_phase = vars_extended, kw...)
end

function Propagator(embedding::Embedding; prop_mode::PropMode = JointMode(), kwargs...)
    _phase_propagator(embedding.z; prop_mode,
        vars_known = _clock_phase_coords(embedding.encoder), kwargs...)
end
