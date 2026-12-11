## Propagator training constructors ##

## Shared GP fitting helpers ##

# Build the target for one lag `l` under a rollout mode.
_lag_target(::DeltaMode, A, idxs, l, n) = A[idxs, (1 + l):n] .- A[idxs, 1:(n - l)]
_lag_target(::ValueMode, A, idxs, l, n) = A[idxs, (1 + l):n]

# Fit one GP per lag in `dt`, from the input columns `Zin` to rows `idxs` of `A` (the data
# for a data propagator, the phase point for a phase propagator)
function _fit_lag_gps(
        mode::AbstractPropMode, Zin::AbstractMatrix, A::AbstractMatrix, idxs::Vector{Int},
        dt::Vector{Int}; multi::AbstractMultiOutput, noise::AbstractNoiseModel, init_params::NamedTuple,
        kernel::Kernel, jitter::Real, max_jitter::Real, optimizer, autodiff,
        iterations::Int, g_tol::Union{Nothing, Real}, show_trace::Bool
)
    n = size(A, 2)
    fit_kw = (; init_params, kernel, jitter, max_jitter, iterations, g_tol, show_trace)
    isnothing(optimizer) || (fit_kw = merge(fit_kw, (; optimizer)))
    isnothing(autodiff) || (fit_kw = merge(fit_kw, (; autodiff)))
    return [begin
                Z_in, A_out = _drop_nan_pairs(
                    Zin[:, 1:(n - l)], _lag_target(mode, A, idxs, l, n), "lag $l")
                HeteroscedasticGPs._fit_gp(ColVecs(Z_in), ColVecs(A_out); noise, multi,
                    fit_kw...)
            end
            for l in dt]
end

function _fit_predictor(
        mode::AbstractPropMode, Zin, A, idxs::Vector{Int}; correlate, dt::Vector{Int},
        what::String, gp_kw...)
    idxs_independent, idxs_correlated, coupling = _parse_correlate(idxs, correlate, what)
    gps_independent = isempty(idxs_independent) ? nothing :
                      _fit_lag_gps(mode, Zin, A, idxs_independent, dt;
        multi = Independent(), gp_kw...)
    gps_correlated = isempty(idxs_correlated) ? nothing :
                     _fit_lag_gps(
        mode, Zin, A, idxs_correlated, dt; multi = coupling, gp_kw...)
    return Predictor(gps_independent, gps_correlated, idxs_independent, idxs_correlated)
end

# A `Propagator` for `DeltaMode`/`ValueMode`, a `JointPropagator` for `JointMode`
function _fit_propagator(
        mode::AbstractPropMode, output, input, Zin, A, idxs::Vector{Int};
        correlate, dt::Union{Int, AbstractVector{Int}}, gp_kw...)
    dt_vec = dt isa Int ? [dt] : sort(unique(collect(Int, dt)))
    what = output isa DataOutput ? "data propagator rows" : "phase propagator coordinates"
    fit_mode(m) = Propagator(m, output, input,
        _fit_predictor(m, Zin, A, idxs; correlate, dt = dt_vec, what, gp_kw...), dt_vec)
    mode isa JointMode &&
        return JointPropagator(fit_mode(DeltaMode()), fit_mode(ValueMode()))
    return fit_mode(mode)
end

# Wrap a fitted propagator so its public outputs are in raw `y` units
_wrap_transf(prop, ::NoStage) = prop
_wrap_transf(prop, tr::RowTransform) = TransformedPropagator(prop, tr)

# The propagator input: `z`, or `z` below the standardized transformed data rows
# `idxs_extended` (fit in `tr`)
_extended_input(Z, U, ::Nothing, tr) = PhaseInput(), Z
function _extended_input(Z, U, idxs_extended::Vector{Int}, tr)
    std_extend, U_std = _fit_std(U[idxs_extended, :])
    return ExtendedInput(idxs_extended, std_extend, tr), vcat(U_std, Z)
end

## Shared GP kwarg bundler (avoids repetition across the Propagator methods) ##

function _gp_kw(;
        init_params, kernel, jitter, max_jitter, optimizer, autodiff, iterations, g_tol, show_trace)
    (; init_params, kernel, jitter, max_jitter,
        optimizer, autodiff, iterations, g_tol, show_trace)
end

## Public constructors ##

"""
    Propagator(z, y; space=DataSpace(), mode=JointMode(), predict=nothing,
               correlate=nothing, extend_phase=false, transform=nothing, bound=nothing, dt=1, …)
    Propagator(z; mode=JointMode(), correlate=nothing, dt=1, …)
    Propagator(embedding, y; space=DataSpace(), extend_phase=nothing, …)
    Propagator(embedding; …)

Fit a propagator on the phase points `z` (or `embedding.z`) and the data `y`.

- `space::`[`AbstractPropSpace`](@ref): [`DataSpace`](@ref)`()` forecasts rows of `y`;
  [`PhaseSpace`](@ref)`()` forecasts the phase coordinates. `Propagator(z)` and
  `Propagator(embedding)` are phase propagators without extended input.
- `mode::`[`AbstractPropMode`](@ref): rollout rule ([`DeltaMode`](@ref) /
  [`ValueMode`](@ref) give a [`Propagator`](@ref); [`JointMode`](@ref) gives a
  [`JointPropagator`](@ref)).
- `predict`: the rows of `y` a data propagator forecasts (`Int` or vector). Default
  `nothing`, all rows.
- `correlate`: which outputs to couple, and how. `nothing` (default) trains independent GPs. A
  [`AbstractMultiOutput`](@ref) spec ([`ResidualCopula`](@ref)`()`, [`ResidualPCA`](@ref)`()`)
  couples every output; rows (at least 2) couple those rows with `ResidualCopula()`;
  `rows => spec` couples those rows with `spec`. The other outputs use independent GPs.
- `extend_phase`: train the GP(s) on `vcat(U_std, z)` instead of just `z`, where `U_std` is
  the transformed data rows standardized by a `ZScoreTransform` fit here; it travels in the
  propagator's [`ExtendedInput`](@ref), so a rollout replays it. With `(z, y)`, `true`
  extends with every row of `y` and `false` (default) with none. See the `embedding`
  method below for the rows and defaults there.
- `transform=nothing`: a per-variable data transform. A spec (as for [`Embedding`](@ref))
  is fitted on `y`; a fitted one, e.g. `emb.encoder.transform`, is reused as is, so a
  `Dynamics` built with `emb` accepts the result. The GP(s) are fit on `u = f(y / s)`. A
  data propagator returns a [`TransformedPropagator`](@ref), with predictions in raw `y`
  units.
- `bound=nothing`: per-variable data bounds, as for `Embedding`, fitted with `transform`.

GP training: `noise::`[`AbstractNoiseModel`](@ref) (default
[`ImprovedMLHGP`](@ref)`()`), `init_params`, `kernel`, `jitter`, `max_jitter`,
`optimizer`, `autodiff`, `iterations`, `g_tol`, `show_trace`.

## `Propagator(embedding, y; ...)`

Fits on `embedding.z`, inheriting `embedding`'s fitted `transform`
(`embedding.encoder.transform`), so `y` is raw data, as for `Embedding`; passing a `transform`
here throws `ArgumentError`. `y` is the data that made `embedding` (its first samples, used
by the first delay window, are dropped), or its last `length(embedding.z)` samples. A `y` of
another length throws `DimensionMismatch`. `extend_phase` extends with the variables
`embedding.encoder` reduced, except [`Seasonal`](@ref) clock rows:

| `extend_phase` | `DataSpace()` | `PhaseSpace()` |
|---|---|---|
| `nothing` (default) | the reduced variables; none if there are none | none |
| `true` | the reduced variables (a `@warn` if there are none) | the reduced variables (a `@warn` if there are none) |
| `false` | none | none |

Seasonal clock rows are left out of the default `predict`, and a phase propagator fits no
GP for their phase coordinates: they are known.

!!! warning
    A `NaN`-contaminated training pair at a given lag (from `missing`/`NaN` in the input)
    is dropped before fitting that lag's GP, with a `@warn` naming the count.
"""
function Propagator(
        z::_Input,
        y::_Target;
        space::AbstractPropSpace = DataSpace(),
        extend_phase::Union{Nothing, Bool} = false,
        kwargs...
)
    isnothing(extend_phase) && throw(ArgumentError(
        "extend_phase = nothing (the reduced variables) needs an Embedding; " *
        "pass true or false to Propagator(z, y)"))
    rows = extend_phase ? collect(axes(_targets_to_colmajor(y), 1)) : nothing
    return _fit_from_data(space, z, y; idxs_extended = rows, kwargs...)
end

function Propagator(z::_Input; mode::AbstractPropMode = JointMode(), kwargs...)
    _fit_from_data(PhaseSpace(), z, nothing; mode, idxs_extended = nothing, kwargs...)
end

function Propagator(
        embedding::Embedding, y::_Target;
        space::AbstractPropSpace = DataSpace(),
        extend_phase::Union{Nothing, Bool} = nothing,
        predict::Union{Nothing, _Rows} = nothing,
        transform = nothing,
        kwargs...
)
    _check_inherited_transform(transform, "Propagator")
    enc = embedding.encoder
    idxs_seasonal = _idxs_seasonal(enc)
    if space isa DataSpace
        predict = _rows_without_seasonal(predict, idxs_seasonal, indim(enc), "predict")
    end
    idxs_reduced = setdiff(_idxs_reduced(enc), idxs_seasonal)
    extend = something(extend_phase, space isa DataSpace)
    if extend && isempty(idxs_reduced)
        extend_phase === true &&
            @warn "extend_phase=true has no effect for this Embedding: every input " *
                  "variable already appears unreduced in the phase representation " *
                  "`embedding.z`; returning a plain (non-extended) propagator instead."
        extend = false
    end
    return _fit_from_data(space, embedding.z, _trim_to_embedding(y, embedding);
        idxs_extended = extend ? idxs_reduced : nothing, predict,
        idxs_known = _clock_phase_coords(enc), transform = enc.transform, kwargs...)
end

function Propagator(embedding::Embedding; mode::AbstractPropMode = JointMode(), kwargs...)
    _fit_from_data(PhaseSpace(), embedding.z, nothing; mode, idxs_extended = nothing,
        idxs_known = _clock_phase_coords(embedding.encoder), kwargs...)
end

# Fit in `space` from phase points `z`, data `y` (or `nothing` for a phase propagator
# without extended input), and the extended rows `idxs_extended` (or `nothing`)
function _fit_from_data(
        space::AbstractPropSpace, z::_Input, y;
        idxs_extended::Union{Nothing, Vector{Int}},
        idxs_known::Vector{Int} = Int[],
        mode::AbstractPropMode = JointMode(),
        predict::Union{Nothing, _Rows} = nothing,
        correlate = nothing,
        transform = nothing,
        bound = nothing,
        dt::Union{Int, AbstractVector{Int}} = 1,
        noise::AbstractNoiseModel = ImprovedMLHGP(),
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
    space isa PhaseSpace && !isnothing(predict) &&
        throw(ArgumentError(
            "`predict` selects the rows of `y` a data propagator forecasts; a PhaseSpace " *
            "propagator forecasts every phase coordinate, and its `Decoder` predicts the rows of `y`"))
    Z = _to_colmajor(z)
    gp_kw = (; noise,
        _gp_kw(; init_params, kernel, jitter, max_jitter, optimizer,
            autodiff, iterations, g_tol, show_trace)...)
    if y === nothing
        idxs = setdiff(1:size(Z, 1), idxs_known)
        return _fit_propagator(mode, PhaseOutput(), PhaseInput(), Z, Z, idxs;
            correlate, dt, gp_kw...)
    end
    Y_raw = _targets_to_colmajor(y)
    tr = _fit_transf(Y_raw, transform; bound)
    U = _align_yz(Z, _forward(tr, Y_raw))   # `u`, aligned with `Z`
    isnothing(idxs_extended) ||
        _parse_idxs(idxs_extended, axes(U, 1), "extend_phase", "the rows of y")
    input, Zin = _extended_input(Z, U, idxs_extended, tr)
    if space isa PhaseSpace
        idxs = setdiff(1:size(Z, 1), idxs_known)
        return _fit_propagator(mode, PhaseOutput(), input, Zin, Z, idxs;
            correlate, dt, gp_kw...)
    end
    idxs_predicted = _parse_idxs(predict, axes(U, 1), "predict", "the rows of y")
    prop = _fit_propagator(mode, DataOutput(), input, Zin, U, idxs_predicted;
        correlate, dt, gp_kw...)
    return _wrap_transf(prop, tr)
end
