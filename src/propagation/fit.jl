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

# A `ModePropagator` for `DeltaMode`/`ValueMode`, a `JointPropagator` for `JointMode`
function _fit_propagator(
        mode::AbstractPropMode, output, input, Zin, A, idxs::Vector{Int};
        correlate, dt::Union{Int, AbstractVector{Int}}, gp_kw...)
    dt_vec = dt isa Int ? [dt] : sort(unique(collect(Int, dt)))
    what = output isa DataOutput ? "data propagator rows" : "phase propagator coordinates"
    fit_mode(m) = ModePropagator(m, output, input,
        _fit_predictor(m, Zin, A, idxs; correlate, dt = dt_vec, what, gp_kw...), dt_vec)
    mode isa JointMode &&
        return JointPropagator(fit_mode(DeltaMode()), fit_mode(ValueMode()))
    return fit_mode(mode)
end

# The propagator input: `z`, or `z` below the standardized transformed data rows
# `idxs_extended`
_extended_input(Z, U, ::Nothing) = PhaseInput(), Z
function _extended_input(Z, U, idxs_extended::Vector{Int})
    std_extend, U_std = _fit_std(U[idxs_extended, :])
    return ExtendedInput(idxs_extended, std_extend), vcat(U_std, Z)
end

## Shared GP kwarg bundler (avoids repetition across the Propagator methods) ##

function _gp_kw(;
        init_params, kernel, jitter, max_jitter, optimizer, autodiff, iterations, g_tol, show_trace)
    (; init_params, kernel, jitter, max_jitter,
        optimizer, autodiff, iterations, g_tol, show_trace)
end

## Description and train ##

"""
    Propagator(; space=DataSpace(), mode=JointMode(), aggregator=Mixture(), dt=1,
               extend_phase=nothing, predict=nothing, correlate=nothing,
               noise=ImprovedMLHGP(), …) -> Propagator
    train(prop::Propagator, emb::Embedding, y) -> Propagator
    train(prop::Propagator, emb::Embedding) -> Propagator

A propagator description: the settings of the transition map. It holds no data.
[`train`](@ref) fits it on the phase points `emb.z` of a trained [`Embedding`](@ref) and the
raw data `y` (the data `emb` was trained on, or its last `length(emb.z)` samples), and
returns a trained `Propagator` with the same settings. `train(prop, emb)` fits a phase
propagator that reads no data. `train` never changes `prop`.

- `space::`[`AbstractPropSpace`](@ref): [`DataSpace`](@ref)`()` forecasts rows of `y`;
  [`PhaseSpace`](@ref)`()` forecasts the phase coordinates.
- `mode::`[`AbstractPropMode`](@ref): the rollout rule: [`DeltaMode`](@ref),
  [`ValueMode`](@ref), or [`JointMode`](@ref) (both, the default).
- `aggregator::`[`AbstractAggregator`](@ref): how a forecast combines the per-lag
  predictions: [`Mixture`](@ref) (the default), [`MomentMatching`](@ref) or
  [`Wasserstein`](@ref). It is not used by `train`, so
  `ConstructionBase.setproperties(prop; aggregator = …)` changes it on a trained
  propagator without a refit.
- `dt`: the forecast lags (`Int` or vector of `Int`s): one set of GPs per lag.
- `extend_phase`: train the GP(s) on `vcat(U_std, z)` instead of just `z`, where `U_std`
  is the transformed data rows that `emb`'s encoder reduced (not the [`Seasonal`](@ref)
  clock rows), standardized by a `ZScoreTransform` fit at `train`:

  | `extend_phase` | `DataSpace()` | `PhaseSpace()` |
  |---|---|---|
  | `nothing` (default) | the reduced variables; none if there are none | none |
  | `true` | the reduced variables (a `@warn` if there are none) | the reduced variables (a `@warn` if there are none) |
  | `false` | none | none |

- `predict`: the rows of `y` a data propagator forecasts (`Int` or vector). Default
  `nothing`: all rows except the Seasonal clock rows. A PhaseSpace propagator takes none.
- `correlate`: which outputs to couple, and how. `nothing` (default) trains independent GPs. A
  [`AbstractMultiOutput`](@ref) spec ([`ResidualCopula`](@ref)`()`, [`ResidualPCA`](@ref)`()`)
  couples every output; rows (at least 2) couple those rows with `ResidualCopula()`;
  `rows => spec` couples those rows with `spec`. The other outputs use independent GPs.

GP training: `noise::`[`AbstractNoiseModel`](@ref) (default [`ImprovedMLHGP`](@ref)`()`),
`init_params`, `kernel`, `jitter`, `max_jitter`, `optimizer`, `autodiff`, `iterations`,
`g_tol`, `show_trace`.

The GPs are fit in the transformed units `u = f(y / s)` of `emb`'s `transform`, and a
trained data propagator predicts in those units: its `y` history is in `u` too. A rollout of
the whole model ([`Dynamics`](@ref)) takes and returns raw `y`. A phase propagator fits no
GP for the Seasonal clock coordinates: they are known.

!!! warning
    A `NaN`-contaminated training pair at a given lag (from `missing`/`NaN` in the input)
    is dropped before fitting that lag's GP, with a `@warn` naming the count.
"""
function Propagator(;
        space::AbstractPropSpace = DataSpace(),
        mode::AbstractPropMode = JointMode(),
        aggregator::AbstractAggregator = Mixture(),
        dt::Union{Int, AbstractVector{Int}} = 1,
        extend_phase::Union{Nothing, Bool} = nothing,
        predict::Union{Nothing, _Rows} = nothing,
        correlate = nothing,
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
    return Propagator(
        space, mode, aggregator, dt, extend_phase, predict, correlate, noise, init_params,
        kernel, jitter, max_jitter, optimizer, autodiff, iterations, g_tol, show_trace,
        nothing)
end

function train(prop::Propagator, emb::Embedding, y::_Target)
    _check_trained(emb, "train(prop, emb, y)")
    _check_y_length(emb, y)
    return _with_core(prop, _fit_core(prop, emb, y))
end

function train(prop::Propagator, emb::Embedding)
    _check_trained(emb, "train(prop, emb)")
    prop.space isa PhaseSpace || throw(ArgumentError(
        "a DataSpace propagator forecasts rows of y: use train(prop, emb, y)"))
    prop.extend_phase === true && throw(ArgumentError(
        "extend_phase = true extends the input with rows of y: use train(prop, emb, y)"))
    return _with_core(prop, _fit_core(prop, emb, nothing))
end

# The training settings `_fit_from_data` takes
function _settings_kw(prop::Propagator)
    return (; prop.mode, prop.predict, prop.correlate, prop.dt, prop.noise,
        prop.init_params, prop.kernel, prop.jitter, prop.max_jitter, prop.optimizer,
        prop.autodiff, prop.iterations, prop.g_tol, prop.show_trace)
end

# Fit the core of `prop` on `emb.z` and the raw data `y` (`nothing`: no data rows)
function _fit_core(prop::Propagator, emb::Embedding, y)
    enc = emb.encoder
    idxs_seasonal = _idxs_seasonal(enc)
    predict = prop.space isa DataSpace ?
              _rows_without_seasonal(prop.predict, idxs_seasonal, indim(enc), "predict") :
              prop.predict
    idxs_reduced = setdiff(_idxs_reduced(enc), idxs_seasonal)
    extend = y !== nothing && something(prop.extend_phase, prop.space isa DataSpace)
    if extend && isempty(idxs_reduced)
        prop.extend_phase === true &&
            @warn "extend_phase=true has no effect for this Embedding: every input " *
                  "variable already appears unreduced in the phase representation " *
                  "`embedding.z`; returning a plain (non-extended) propagator instead."
        extend = false
    end
    return _fit_from_data(prop.space, emb.z, y;
        merge(_settings_kw(prop), (; predict))...,
        idxs_extended = extend ? idxs_reduced : nothing,
        idxs_known = _clock_phase_coords(enc), transform = enc.transform)
end

## Deprecated data constructors ##

"""
    Propagator(z, y; space=DataSpace(), extend_phase=false, …)
    Propagator(z; …)
    Propagator(embedding, y; …)
    Propagator(embedding; …)

Deprecated: build a description and train it, `train(Propagator(; …), emb, y)` or
`train(Propagator(; space = PhaseSpace(), …), emb)`. The `(z, y)` forms fit on the phase
points `z` directly; with `(z, y)`, `extend_phase = true` extends with every row of `y`.
They take no `transform` or `bound`: those are `Embedding` settings. Unlike 0.1, a trained
data propagator predicts in the transformed units of the embedding.
"""
function Propagator(
        z::_Input,
        y::_Target;
        extend_phase::Union{Nothing, Bool} = false,
        transform = nothing,
        bound = nothing,
        kwargs...
)
    Base.depwarn(
        "`Propagator(z, y; …)` is deprecated: use " *
        "`train(Propagator(; …), emb, y)` with a trained Embedding `emb`.",
        :Propagator)
    _check_no_transform(transform, bound, "Propagator(z, y)")
    isnothing(extend_phase) && throw(ArgumentError(
        "extend_phase = nothing (the reduced variables) needs an Embedding; " *
        "pass true or false to Propagator(z, y)"))
    spec = Propagator(; extend_phase, kwargs...)
    rows = extend_phase ? collect(axes(_targets_to_colmajor(y), 1)) : nothing
    core = _fit_from_data(spec.space, z, y; _settings_kw(spec)..., idxs_extended = rows)
    return _with_core(spec, core)
end

function Propagator(z::_Input; kwargs...)
    Base.depwarn(
        "`Propagator(z; …)` is deprecated: use " *
        "`train(Propagator(; space = PhaseSpace(), …), emb)` with a trained " *
        "Embedding `emb`.",
        :Propagator)
    spec = Propagator(; space = PhaseSpace(), kwargs...)
    core = _fit_from_data(PhaseSpace(), z, nothing; _settings_kw(spec)...,
        idxs_extended = nothing)
    return _with_core(spec, core)
end

function Propagator(embedding::Embedding, y::_Target; transform = nothing, kwargs...)
    Base.depwarn(
        "`Propagator(emb, y; …)` is deprecated: use " *
        "`train(Propagator(; …), emb, y)`. Unlike 0.1, a trained data propagator " *
        "predicts in the transformed units of the embedding.",
        :Propagator)
    _check_trained(embedding, "Propagator")
    _check_inherited_transform(transform, "Propagator")
    return train(Propagator(; kwargs...), embedding, y)
end

function Propagator(embedding::Embedding; kwargs...)
    Base.depwarn(
        "`Propagator(emb; …)` is deprecated: use " *
        "`train(Propagator(; space = PhaseSpace(), …), emb)`.",
        :Propagator)
    _check_trained(embedding, "Propagator")
    return train(Propagator(; space = PhaseSpace(), kwargs...), embedding)
end

# Fit in `space` from phase points `z`, data `y` (or `nothing` for a phase propagator
# without extended input), and the extended rows `idxs_extended` (or `nothing`). The
# settings come from a `Propagator` description (`_settings_kw`).
function _fit_from_data(
        space::AbstractPropSpace, z::_Input, y;
        idxs_extended::Union{Nothing, Vector{Int}},
        idxs_known::Vector{Int} = Int[],
        transform::Union{NoStage, RowTransform} = _NO,
        mode, predict, correlate, dt, noise, init_params, kernel, jitter, max_jitter,
        optimizer, autodiff, iterations, g_tol, show_trace
)
    Z = _to_colmajor(z)   # the `Propagator` description checked `predict` against `space`
    gp_kw = (; noise,
        _gp_kw(; init_params, kernel, jitter, max_jitter, optimizer,
            autodiff, iterations, g_tol, show_trace)...)
    if y === nothing
        idxs = setdiff(1:size(Z, 1), idxs_known)
        return _fit_propagator(mode, PhaseOutput(), PhaseInput(), Z, Z, idxs;
            correlate, dt, gp_kw...)
    end
    Y_raw = _targets_to_colmajor(y)
    U = _align_yz(Z, _forward(_fit_transf(Y_raw, transform), Y_raw))   # the embedding's `u`
    isnothing(idxs_extended) ||
        _parse_idxs(idxs_extended, axes(U, 1), "extend_phase", "the rows of y")
    input, Zin = _extended_input(Z, U, idxs_extended)
    if space isa PhaseSpace
        idxs = setdiff(1:size(Z, 1), idxs_known)
        return _fit_propagator(mode, PhaseOutput(), input, Zin, Z, idxs;
            correlate, dt, gp_kw...)
    end
    idxs_predicted = _parse_idxs(predict, axes(U, 1), "predict", "the rows of y")
    return _fit_propagator(mode, DataOutput(), input, Zin, U, idxs_predicted;
        correlate, dt, gp_kw...)
end
