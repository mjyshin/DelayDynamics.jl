## Propagation space ##

"""
    AbstractPropSpace

Supertype of the space tags passed as `space=…` to [`Propagator`](@ref) and
[`Dynamics`](@ref): [`DataSpace`](@ref) (the default) and [`PhaseSpace`](@ref).
"""
abstract type AbstractPropSpace end

"""
    DataSpace()

A propagator in data space forecasts rows of the data `y`; each rollout step re-encodes the
new data window into the next phase point.
"""
struct DataSpace <: AbstractPropSpace end

"""
    PhaseSpace()

A propagator in phase space forecasts the phase coordinates `z`; in a [`Dynamics`](@ref), a
[`Decoder`](@ref) maps them to the data rows.
"""
struct PhaseSpace <: AbstractPropSpace end

## AbstractPropMode ##

"""
    AbstractPropMode

Singleton-trait supertype. It selects the *rollout rule* of a [`Propagator`](@ref),
passed as `mode=…` to the [`Propagator`](@ref) constructors. Concrete subtypes:

- [`DeltaMode`](@ref): `y' = y + f(z)` — the propagator GPs model increments.
- [`ValueMode`](@ref): `y' = f(z)`     — the propagator GPs model raw values.
- [`JointMode`](@ref): fits both a delta and a value propagator (the default).
"""
abstract type AbstractPropMode end

"""
    DeltaMode

Rollout rule `y' = y + f(z)` (`z' = z + f(z)` for a phase propagator): the propagator
GPs model increments. Pass as `mode=DeltaMode()` to the [`Propagator`](@ref)
constructors.
"""
struct DeltaMode <: AbstractPropMode end

"""
    ValueMode

Rollout rule `y' = f(z)` (`z' = f(z)` for a phase propagator): the propagator GPs model
raw values. Pass as `mode=ValueMode()` to the [`Propagator`](@ref) constructors.
"""
struct ValueMode <: AbstractPropMode end

"""
    JointMode

Fits both a delta and a value propagator (the default `mode` for the
[`Propagator`](@ref) constructors).
"""
struct JointMode <: AbstractPropMode end

## Propagator components ##

"""
    DataOutput

Output kind of a propagator that forecasts rows of the data `y`.
"""
struct DataOutput end

"""
    PhaseOutput

Output kind of a propagator that forecasts phase coordinates `z`.
"""
struct PhaseOutput end

"""
    PhaseInput

Input of a propagator that reads the phase point `z` at each lag.
"""
struct PhaseInput end

"""
    ExtendedInput{T, Tr}

Input of a propagator that reads `vcat(std_extend(u[idxs_extended]), z)` at each lag:
the transformed data rows `idxs_extended`, standardized by the propagator's own fitted
`std_extend`, above the phase point `z`. `transform` is the data transform `u = f(y / s)`
those rows were fit in (`NoStage()` if none).
"""
struct ExtendedInput{T <: AbstractFloat, Tr <: Union{NoStage, RowTransform{T}}}
    idxs_extended::Vector{Int}
    std_extend::ZScoreTransform{T, Vector{T}}
    transform::Tr

    function ExtendedInput(
            idxs_extended::AbstractVector{Int}, std_extend::ZScoreTransform{T, Vector{T}},
            transform::Tr = _NO
    ) where {T, Tr <: Union{NoStage, RowTransform{T}}}
        isempty(idxs_extended) && throw(ArgumentError(
            "idxs_extended must be non-empty; use extend_phase=false for a plain propagator"))
        issorted(idxs_extended) && allunique(idxs_extended) && all(idxs_extended .> 0) ||
            throw(ArgumentError("idxs_extended must be sorted, unique, positive indices"))
        length(idxs_extended) == length(std_extend.mean) || throw(DimensionMismatch(
            "idxs_extended has length $(length(idxs_extended)) but std_extend is fit to " *
            "$(length(std_extend.mean)) rows"))
        return new{T, Tr}(Vector{Int}(idxs_extended), std_extend, transform)
    end
end

function Base.:(==)(a::ExtendedInput, b::ExtendedInput)
    a.idxs_extended == b.idxs_extended && a.std_extend.mean == b.std_extend.mean &&
        a.std_extend.scale == b.std_extend.scale && a.transform == b.transform
end

function Base.hash(a::ExtendedInput, h::UInt)
    hash(a.transform,
        hash(a.std_extend.scale, hash(a.std_extend.mean, hash(a.idxs_extended, h))))
end

_n_extended(::PhaseInput) = 0
_n_extended(input::ExtendedInput) = length(input.idxs_extended)

"""
    Predictor{GI, GC}

Per-lag multi-output GPs that map an input column to the output rows `idxs_predicted`.
`gps_independent[k]` predicts rows `idxs_independent` at lag `k`, and `gps_correlated[k]`
rows `idxs_correlated`; either is `nothing` when it has no rows. `pos_independent` and
`pos_correlated` are their positions in `idxs_predicted`.
"""
struct Predictor{
    GI <: Union{Nothing, Vector{<:AbstractPredictiveGP}},
    GC <: Union{Nothing, Vector{<:AbstractPredictiveGP}}
}
    gps_independent::GI
    gps_correlated::GC
    idxs_independent::Vector{Int}
    idxs_correlated::Vector{Int}
    idxs_predicted::Vector{Int}
    pos_independent::Vector{Int}
    pos_correlated::Vector{Int}

    function Predictor(
            gps_independent::GI, gps_correlated::GC,
            idxs_independent::AbstractVector{Int}, idxs_correlated::AbstractVector{Int}
    ) where {GI, GC}
        (isnothing(gps_independent) && isnothing(gps_correlated)) && throw(ArgumentError(
            "at least one of gps_independent, gps_correlated must be non-nothing"))
        isnothing(gps_independent) == isempty(idxs_independent) || throw(ArgumentError(
            "gps_independent must be nothing exactly when idxs_independent is empty"))
        isnothing(gps_correlated) == isempty(idxs_correlated) || throw(ArgumentError(
            "gps_correlated must be nothing exactly when idxs_correlated is empty"))
        isnothing(gps_independent) || isnothing(gps_correlated) ||
            length(gps_independent) == length(gps_correlated) ||
            throw(DimensionMismatch(
                "gps_independent and gps_correlated must have one GP per lag each"))
        all(v -> issorted(v) && allunique(v), (idxs_independent, idxs_correlated)) ||
            throw(ArgumentError("idxs_independent and idxs_correlated must be sorted and unique"))
        isempty(intersect(idxs_independent, idxs_correlated)) ||
            throw(ArgumentError("idxs_independent and idxs_correlated must be disjoint"))
        _check_gp_outdim(gps_independent, idxs_independent, "idxs_independent")
        _check_gp_outdim(gps_correlated, idxs_correlated, "idxs_correlated")
        idxs = sort(union(idxs_independent, idxs_correlated))
        all(idxs .> 0) || throw(ArgumentError("output rows must be positive indices"))
        return new{GI, GC}(gps_independent, gps_correlated,
            Vector{Int}(idxs_independent), Vector{Int}(idxs_correlated), idxs,
            _positions_in(idxs, idxs_independent), _positions_in(idxs, idxs_correlated))
    end
end

_check_gp_outdim(::Nothing, idxs, name) = nothing
function _check_gp_outdim(gps, idxs, name)
    all(gp -> HeteroscedasticGPs.outdim(gp) == length(idxs), gps) ||
        throw(DimensionMismatch(
            "$name has length $(length(idxs)), but a GP predicts a different number of outputs"))
    return nothing
end

# Positions of `xs` in the sorted vector `sorted`
_positions_in(sorted, xs) = Int[searchsortedfirst(sorted, x) for x in xs]

_first_gp(pr::Predictor) = first(something(pr.gps_independent, pr.gps_correlated))
Base.length(pr::Predictor) = length(something(pr.gps_independent, pr.gps_correlated))
Base.eltype(pr::Predictor) = eltype(_first_gp(pr))

## Propagators ##

"""
    AbstractPropagator{T}

Supertype of every propagator: the public [`Propagator`](@ref) and its fitted cores
([`ModePropagator`](@ref), [`JointPropagator`](@ref), [`TransformedPropagator`](@ref)).
`T` is the element type, or `Nothing` for a `Propagator` description.
"""
abstract type AbstractPropagator{T} end

"""
    ModePropagator{T, M, O, I, Pr} <: AbstractPropagator{T}

Internal. Forecast `dt[k]` steps ahead from the input column at each lag `k`, with the
rollout rule `M` ([`DeltaMode`](@ref) or [`ValueMode`](@ref)). `O` is the output kind
([`DataOutput`](@ref) or [`PhaseOutput`](@ref)), `I` the input ([`PhaseInput`](@ref) or
[`ExtendedInput`](@ref)), and `predictor` the per-lag GPs ([`Predictor`](@ref)). It is the
fitted core of a [`Propagator`](@ref), or one part of a [`JointPropagator`](@ref).
"""
struct ModePropagator{
    T, M <: Union{DeltaMode, ValueMode}, O <: Union{DataOutput, PhaseOutput},
    I <: Union{PhaseInput, ExtendedInput{T}}, Pr <: Predictor
} <: AbstractPropagator{T}
    mode::M
    output::O
    input::I
    predictor::Pr
    dt::Vector{Int}

    function ModePropagator(
            mode::M, output::O, input::I, predictor::Pr,
            dt::AbstractVector{Int}
    ) where {M, O, I, Pr}
        T = eltype(predictor)
        _check_dt(dt)
        length(dt) == length(predictor) || throw(DimensionMismatch(
            "dt has $(length(dt)) lags but the predictor has $(length(predictor))"))
        input isa ExtendedInput && eltype(input.std_extend.mean) !== T &&
            throw(ArgumentError(
                "the extended input and the GPs must share one element type"))
        return new{T, M, O, I, Pr}(mode, output, input, predictor, Vector{Int}(dt))
    end
end

"""
    JointPropagator{T, D, V} <: AbstractPropagator{T}

Internal. A [`DeltaMode`](@ref) and a [`ValueMode`](@ref) [`ModePropagator`](@ref) over the same input
and output rows, whose per-lag forecasts are combined together. `dt` is the union of the
two parts' lags; `lags_delta`/`lags_value` are the positions of each part's lags in `dt`.
"""
struct JointPropagator{
    T, D <: ModePropagator{T, DeltaMode}, V <: ModePropagator{T, ValueMode}
} <: AbstractPropagator{T}
    delta::D
    value::V
    dt::Vector{Int}
    lags_delta::Vector{Int}
    lags_value::Vector{Int}

    function JointPropagator(delta::D,
            value::V) where {
            T, D <: ModePropagator{T, DeltaMode}, V <: ModePropagator{T, ValueMode}}
        delta.output == value.output ||
            throw(ArgumentError("the delta and value parts must have the same output kind"))
        delta.input == value.input ||
            throw(ArgumentError("the delta and value parts must read the same input"))
        delta.predictor.idxs_predicted == value.predictor.idxs_predicted ||
            throw(ArgumentError(
                "the delta and value parts must forecast the same rows, got " *
                "$(delta.predictor.idxs_predicted) and $(value.predictor.idxs_predicted)"))
        indim(delta) == indim(value) ||
            throw(DimensionMismatch("the delta and value parts must have one input size"))
        dt = sort(union(delta.dt, value.dt))
        return new{T, D, V}(
            delta, value, dt, _positions_in(dt, delta.dt), _positions_in(dt, value.dt))
    end
end

"""
    TransformedPropagator{T, P, Tr} <: AbstractPropagator{T}

A data propagator fit on transformed data `u = f(y / s)` (`Propagator(...; transform=…)`,
or `Propagator(embedding, y)` for an `embedding` with a `transform`). `propagator` works in
`u`; `transform` is the fitted [`RowTransform`](@ref), so the public methods take a raw `y`
history and report predictions in raw `y` units. A `Dynamics` rolls out the unwrapped
`propagator`.
"""
struct TransformedPropagator{
    T, P <: AbstractPropagator{T}, Tr <: RowTransform{T}
} <: AbstractPropagator{T}
    propagator::P
    transform::Tr

    function TransformedPropagator(propagator::P,
            transform::Tr) where {
            T, P <: AbstractPropagator{T}, Tr <: RowTransform{T}}
        _output(propagator) isa DataOutput ||
            throw(ArgumentError("only a data propagator takes a transform"))
        return new{T, P, Tr}(propagator, transform)
    end
end

function _check_dt(dt::AbstractVector{Int})
    isempty(dt) && throw(ArgumentError("dt must have at least one lag"))
    issorted(dt) && allunique(dt) || throw(ArgumentError("dt must be sorted and unique"))
    all(dt .> 0) || throw(ArgumentError("dt must be positive"))
    return nothing
end

"""
    Propagator{T, S, M, C} <: AbstractPropagator{T}

The transition map of a delay model: its settings and, once trained, its fitted `core`.
Build a description with `Propagator(; …)` and fit it with
[`train`](@ref): `train(prop, emb, y)`, or `train(prop, emb)` for a phase propagator that
reads no data. `train` never changes `prop`.

The first type parameter is the element type `T` of a trained propagator, and `Nothing`
for a description. `S` is the space ([`DataSpace`](@ref) or [`PhaseSpace`](@ref)), `M` the
mode, `A` the aggregator, and `C` the type of `core` (`Nothing` for a description).

# Fields
- `space`, `mode`, `aggregator`, `dt`, `extend_phase`, `predict`, `correlate`, `noise`, `init_params`,
  `kernel`, `jitter`, `max_jitter`, `optimizer`, `autodiff`, `iterations`, `g_tol`,
  `show_trace`: the settings (see `Propagator(; …)`).
- `core`: the fitted GPs, or `nothing` before `train`. Internal.

The settings of a trained propagator are the recipe `train` used. Changing them (for
example with `ConstructionBase.setproperties`) does not refit `core`; call `train` again.
The one exception is `aggregator`: it only combines the fitted per-lag forecasts, so
`setproperties(prop; aggregator = MomentMatching())` gives a valid trained propagator.
"""
struct Propagator{T, S <: AbstractPropSpace, M <: AbstractPropMode,
    A <: AbstractAggregator, C} <: AbstractPropagator{T}
    space::S
    mode::M
    aggregator::A
    dt::Vector{Int}
    extend_phase::Union{Nothing, Bool}
    predict::Union{Nothing, Int, Vector{Int}}
    correlate::Any
    noise::AbstractNoiseModel
    init_params::NamedTuple
    kernel::Kernel
    jitter::Real
    max_jitter::Real
    optimizer::Any
    autodiff::Any
    iterations::Int
    g_tol::Union{Nothing, Real}
    show_trace::Bool
    core::C

    function Propagator(space::S, mode::M, aggregator::A,
            dt::Union{Int, AbstractVector{Int}},
            extend_phase::Union{Nothing, Bool}, predict::Union{Nothing, _Rows}, correlate,
            noise::AbstractNoiseModel, init_params::NamedTuple, kernel::Kernel, jitter::Real,
            max_jitter::Real, optimizer, autodiff, iterations::Int,
            g_tol::Union{Nothing, Real}, show_trace::Bool,
            core::C
    ) where {S <: AbstractPropSpace, M <: AbstractPropMode, A <: AbstractAggregator, C}
        dt = _dt_vector(dt)
        _check_dt(dt)
        space isa PhaseSpace && !isnothing(predict) &&
            throw(ArgumentError(
                "`predict` selects the rows of `y` a data propagator forecasts; a PhaseSpace " *
                "propagator forecasts every phase coordinate, and its `Decoder` predicts the rows of `y`"))
        isnothing(core) || _check_core(space, mode, dt, core)
        T = core === nothing ? Nothing : eltype(core)
        return new{T, S, M, A, C}(
            space, mode, aggregator, dt, extend_phase, _rows_vector(predict),
            _own(correlate), noise,
            init_params, kernel, jitter, max_jitter, optimizer, autodiff, iterations, g_tol,
            show_trace, core)
    end
end

# A `predict` setting: `nothing`, an `Int`, or a new `Vector{Int}` (a range or the caller's
# vector is copied, so a later change to it leaves the setting as is)
_rows_vector(rows::Union{Nothing, Int}) = rows
_rows_vector(rows::AbstractVector{Int}) = collect(Int, rows)

# `dt` as the sorted, unique lags
_dt_vector(dt::Int) = [dt]
_dt_vector(dt::AbstractVector{Int}) = sort(unique(dt))

# The settings of `prop` with the fitted `core` (`nothing` gives the description)
function _with_core(prop::Propagator, core)
    return Propagator(
        prop.space, prop.mode, prop.aggregator, prop.dt, prop.extend_phase, prop.predict,
        prop.correlate, prop.noise, prop.init_params, prop.kernel, prop.jitter,
        prop.max_jitter, prop.optimizer, prop.autodiff, prop.iterations, prop.g_tol,
        prop.show_trace, core)
end

# The rollout rule of a fitted core
_mode_of(p::ModePropagator) = p.mode
_mode_of(::JointPropagator) = JointMode()
_mode_of(p::TransformedPropagator) = _mode_of(p.propagator)

function _check_core(space::AbstractPropSpace, mode::AbstractPropMode, dt::Vector{Int}, core)
    core isa Union{ModePropagator, JointPropagator, TransformedPropagator} ||
        throw(ArgumentError("core must be a fitted propagator, got $(typeof(core))"))
    out = space isa DataSpace ? DataOutput : PhaseOutput
    _output(core) isa out || throw(ArgumentError("core does not forecast in $space"))
    _mode_of(core) == mode ||
        throw(ArgumentError("core was fit with $(_mode_of(core)), not $mode"))
    _dt(core) == dt || throw(ArgumentError("core has lags $(_dt(core)), not dt = $dt"))
    return nothing
end

_istrained(prop::Propagator) = !isnothing(prop.core)
_istrained(::AbstractPropagator) = true
_train_hint(::Propagator) = "train(prop, emb, y)"

# The fitted core, or an error for a description
_trained_core(prop::Propagator, what::String) = _check_trained(prop, what).core

# The size accessors of a description name themselves in the error
Base.size(prop::Propagator{Nothing}) = _check_trained(prop, "size")
MultivariateStats.indim(prop::Propagator{Nothing}) = _check_trained(prop, "indim")
MultivariateStats.outdim(prop::Propagator{Nothing}) = _check_trained(prop, "outdim")
idxs_predicted(prop::Propagator{Nothing}) = _check_trained(prop, "idxs_predicted")
idxs_extended(prop::Propagator{Nothing}) = _check_trained(prop, "idxs_extended")

## Propagator interface ##

_untransformed(p::AbstractPropagator) = p
_untransformed(p::TransformedPropagator) = p.propagator
_untransformed(p::Propagator) = _untransformed(_trained_core(p, "the rollout"))

_core(p::ModePropagator) = p
_core(p::JointPropagator) = p.delta
_core(p::TransformedPropagator) = _core(p.propagator)
_core(p::Propagator) = _core(_trained_core(p, "this Propagator method"))

_output(p::AbstractPropagator) = _core(p).output
_input(p::AbstractPropagator) = _core(p).input
_dt(p::Union{ModePropagator, JointPropagator}) = p.dt
_dt(p::TransformedPropagator) = _dt(p.propagator)
_dt(p::Propagator) = _dt(_trained_core(p, "this Propagator method"))

"""
    idxs_predicted(model) -> Vector{Int}

The output indices that `model` predicts: rows of `y` for a data propagator, a
[`Decoder`](@ref) or a [`Dynamics`](@ref), and phase coordinates for a phase propagator.
"""
idxs_predicted(p::AbstractPropagator) = _core(p).predictor.idxs_predicted

"""
    idxs_extended(prop) -> Union{Nothing, Vector{Int}}

The data rows prepended to `prop`'s input (`extend_phase`), or `nothing`.
"""
idxs_extended(p::AbstractPropagator) = idxs_extended(_input(p))
idxs_extended(::PhaseInput) = nothing
idxs_extended(input::ExtendedInput) = input.idxs_extended

Base.eltype(::AbstractPropagator{T}) where {T} = T
function MultivariateStats.indim(p::AbstractPropagator)
    HeteroscedasticGPs.indim(_first_gp(_core(p).predictor))
end
MultivariateStats.outdim(p::AbstractPropagator) = length(idxs_predicted(p))
Base.size(p::AbstractPropagator) = (indim(p), outdim(p), length(_dt(p)))
Base.size(p::AbstractPropagator, i::Int) = size(p)[i]

"""
    _apply_input_transform!(out, input::ExtendedInput, src)

Standardize `src` by `input.std_extend`, in place into `out`. Replays how an extended
input block was built at training time, on rollout buffers that hold transformed data `u`.
"""
function _apply_input_transform!(out::AbstractMatrix, input::ExtendedInput, src::AbstractMatrix)
    return apply!(out, input.std_extend, src)
end
function _apply_input_transform!(out::AbstractVector, input::ExtendedInput, src::AbstractVector)
    return apply_step!(out, input.std_extend, src)
end

## Finite propagators ##

"""
    FinitePropagator{T, P, A}

A propagator pinned at the input history `Z` (`indim × K`, one column per lag), the
analogue of AbstractGPs' `FiniteGP`. Created by calling a propagator: `prop(Z)`.
`aggregator` is the default of the `aggregator` keyword of `rand`/`mean`/`var`: the
propagator's own.

!!! warning
    A NaN lag in `Z` (from missing data) is dropped from `mean`/`var`/`rand`'s
    combination of the `K` per-lag predictions, not treated as an error; the result
    itself comes out NaN once every lag is NaN (see [`_finite_mean`](@ref)). `var` does
    not read `y`, so under `DeltaMode` it can retain a lag that `mean(fp, y)` drops, when
    the gap is in `y` rather than `Z`; use [`mean_and_var`](@ref) for a mutually
    consistent pair.
"""
struct FinitePropagator{T, P <: AbstractPropagator{T}, A <: AbstractAggregator}
    propagator::P
    Z::Matrix{T}
    aggregator::A

    function FinitePropagator(prop::P, Z::AbstractMatrix{<:Real},
            aggregator::A = Mixture()) where {
            T, P <: AbstractPropagator{T}, A <: AbstractAggregator}
        size(Z) == (indim(prop), length(_dt(prop))) || throw(DimensionMismatch(
            "Z has size $(size(Z)) but the propagator expects " *
            "($(indim(prop)), $(length(_dt(prop))))"))
        return new{T, P, A}(prop, Matrix{T}(Z), aggregator)
    end
end

Base.eltype(::FinitePropagator{T}) where {T} = T
Base.size(fp::FinitePropagator) = size(fp.propagator)
Base.size(fp::FinitePropagator, i::Int) = size(fp)[i]
MultivariateStats.indim(fp::FinitePropagator) = indim(fp.propagator)
MultivariateStats.outdim(fp::FinitePropagator) = outdim(fp.propagator)

## Callable: propagator → finite type ##

function (prop::AbstractPropagator)(z::_Input)
    Z = _to_colmajor(z)
    size(Z, 1) == indim(prop) || throw(DimensionMismatch(
        "z is $(size(Z, 1))-dimensional but the propagator expects $(indim(prop))"))
    size(Z, 2) == length(_dt(prop)) || throw(DimensionMismatch(
        "z has $(size(Z, 2)) columns but the propagator has $(length(_dt(prop))) lags"))
    return FinitePropagator(prop, Z)
end

# `z` is an already-encoded point: a missing-data gap already arrives as `NaN`
function (prop::AbstractPropagator{T})(z::AbstractVector{<:Real}) where {T}
    length(z) == indim(prop) || throw(DimensionMismatch(
        "z has length $(length(z)) but the propagator expects $(indim(prop))"))
    return FinitePropagator(prop, repeat(convert(Vector{T}, z), 1, length(_dt(prop))))
end

# A trained `Propagator` pins its core, with its aggregator as the default
function (prop::Propagator)(z::_Input)
    fp = _trained_core(prop, "calling a Propagator")(z)
    return FinitePropagator(fp.propagator, fp.Z, prop.aggregator)
end
function (prop::Propagator)(z::AbstractVector{<:Real})
    fp = _trained_core(prop, "calling a Propagator")(z)
    return FinitePropagator(fp.propagator, fp.Z, prop.aggregator)
end
