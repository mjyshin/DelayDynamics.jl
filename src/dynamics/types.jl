## Dynamics ##

"""
    AbstractDynamics{F}

Supertype of [`Dynamics`](@ref).
"""
abstract type AbstractDynamics{F <: AbstractFloat} end

"""
    Dynamics{F, E, P, D, R} <: AbstractDynamics{F}
    Dynamics(embedding, propagator)            # data space
    Dynamics(embedding, propagator, decoder)   # phase space

A forecast model: an [`Embedding`](@ref), a propagator, and, in phase space, a
[`Decoder`](@ref) (`decoder` is `nothing` in data space).

- Data space: a data propagator forecasts rows of `y`, and each step re-encodes the new
  data window into the next phase point.
- Phase space: a phase propagator advances the phase coordinates, and the decoder maps
  them to (a subset of) the data rows. Each step is either *filtered* (decoded, then
  re-encoded, before it is committed) or not, chosen by `filter_phase` at
  [`DynamicalSystem`](@ref)/[`DiscreteProblem`](@ref) construction, since it sets the
  state shape (a `Y_buf` window or a `y_last` vector):

      z(t) --[phase propagator]--> z'(t+1) --[decoder]--> y(t+1) --[encoder]--> z(t+1)

The embedding owns the one fitted `transform` (see [`Embedding`](@ref)); the constructor
checks that the propagator, or the decoder, was fit with it. `embedding`, `propagator` and
`decoder` are stored as given, in raw units. The rollout runs in transformed units `u`,
through `rollout_encoder` (the encoder without its transform) and the unwrapped propagator
and decoder: raw data enter at `DynamicalSystem`/`DiscreteProblem` (`y0`, `yt`) and leave
at solutions and `current_state`.
"""
struct Dynamics{
    F, E <: Embedding{F}, P <: Propagator{F},
    D <: Union{Nothing, AbstractDecoder{F}}, R <: Encoder{F}
} <: AbstractDynamics{F}
    embedding::E
    propagator::P
    decoder::D
    rollout_encoder::R

    function Dynamics(embedding::E,
            propagator::P,
            decoder::D) where {
            F, E <: Embedding{F}, P <: Propagator{F},
            D <: Union{Nothing, AbstractDecoder{F}}}
        _check_parts(embedding, propagator, decoder)
        rollout_encoder = _untransformed(embedding.encoder)
        return new{F, E, P, D, typeof(rollout_encoder)}(
            embedding, propagator, decoder, rollout_encoder)
    end
end

function Dynamics(embedding::Embedding, propagator::AbstractPropagator)
    Dynamics(embedding, propagator, nothing)
end
# Reached when the parts' element types differ: an untrained part, or mixed precision
function Dynamics(embedding::Embedding, propagator::AbstractPropagator,
        decoder::Union{Nothing, AbstractDecoder})
    _check_trained(embedding, "Dynamics")
    propagator isa Propagator || throw(ArgumentError(
        "Dynamics takes a trained `Propagator`, got $(nameof(typeof(propagator)))"))
    _check_trained(propagator, "Dynamics")
    isnothing(decoder) || _check_trained(decoder, "Dynamics")
    throw(ArgumentError("the embedding, propagator and decoder must share one element " *
                        "type, got $(eltype(embedding)), $(eltype(propagator))" *
                        (isnothing(decoder) ? "" : " and $(eltype(decoder))")))
end

const _DataDynamics{F} = Dynamics{F, <:Any, <:Any, Nothing}
const _PhaseDynamics{F} = Dynamics{F, <:Any, <:Any, <:AbstractDecoder}

# The aggregator of the rollout: the propagator's
_aggregator(dyn::Dynamics) = dyn.propagator.aggregator

# `dyn` with the propagator aggregator `agg`; the fitted parts are shared, not refit
function _with_aggregator(dyn::Dynamics, agg::AbstractAggregator)
    Dynamics(dyn.embedding, setproperties(dyn.propagator; aggregator = agg), dyn.decoder)
end

# The one fitted transform, owned by the embedding
_transform(dyn::Dynamics) = dyn.embedding.encoder.transform

# The rows of `y` the step samples; the other rows come from `yt`
idxs_predicted(dyn::_DataDynamics) = idxs_predicted(dyn.propagator)
idxs_predicted(dyn::_PhaseDynamics) = idxs_predicted(dyn.decoder)

Base.eltype(::AbstractDynamics{F}) where {F} = F
function Base.size(dyn::Dynamics)
    enc = dyn.embedding.encoder
    n_out = dyn.decoder === nothing ? outdim(dyn.propagator) :
            length(idxs_predicted(dyn.decoder))
    return (indim(enc), outdim(enc), n_out, length(_dt(dyn.propagator)))
end
Base.size(dyn::Dynamics, i::Int) = size(dyn)[i]

function _check_parts(embedding::Embedding, propagator, ::Nothing)
    _check_trained(embedding, "Dynamics")
    _output(propagator) isa DataOutput || throw(ArgumentError(
        "a phase propagator needs a decoder: use Dynamics(embedding, propagator, decoder)"))
    all(idxs_predicted(propagator) .≤ indim(embedding.encoder)) || throw(ArgumentError(
        "the propagator's rows $(idxs_predicted(propagator)) exceed " *
        "indim(embedding.encoder) = $(indim(embedding.encoder))"))
    _check_not_seasonal(embedding, idxs_predicted(propagator), "propagated rows")
    _check_input(embedding, _input(propagator), indim(propagator))
    _check_shared_transf(embedding, propagator, "propagator")
    return nothing
end

function _check_parts(embedding::Embedding, propagator, decoder::AbstractDecoder)
    _check_trained(embedding, "Dynamics")
    enc = embedding.encoder
    _output(propagator) isa PhaseOutput || throw(ArgumentError(
        "a data propagator takes no decoder: use Dynamics(embedding, propagator)"))
    _check_input(embedding, _input(propagator), indim(propagator))
    all(idxs_predicted(decoder) .≤ indim(enc)) || throw(ArgumentError(
        "the decoder's rows $(idxs_predicted(decoder)) exceed indim(embedding.encoder) = $(indim(enc))"))
    _check_not_seasonal(embedding, idxs_predicted(decoder), "decoded rows")
    clock = intersect(idxs_predicted(propagator), _clock_phase_coords(enc))
    isempty(clock) || throw(ArgumentError(
        "the phase propagator models the Seasonal clock coordinate(s) $clock of the " *
        "embedding; train it on the embedding, `train(Propagator(; space = PhaseSpace()), emb)`, which leaves them out"))
    _check_shared_transf(embedding, decoder, "decoder")
    return nothing
end

# The propagator reads the extended rows (if any) above the embedding's phase point
function _check_input(embedding::Embedding, input, n_in::Int)
    enc = embedding.encoder
    rows_extended = something(idxs_extended(input), Int[])
    n_in == length(rows_extended) + outdim(enc) || throw(DimensionMismatch(
        "the propagator reads $n_in input rows, but the embedding gives " *
        "$(length(rows_extended)) extended rows + $(outdim(enc)) phase coordinates"))
    all(rows_extended .≤ indim(enc)) || throw(ArgumentError(
        "the extended rows $rows_extended exceed indim(embedding.encoder) = $(indim(enc))"))
    _check_not_seasonal(embedding, rows_extended, "extended rows")
    input isa ExtendedInput && input.transform != enc.transform &&
        throw(ArgumentError(
            "the propagator's extended input was fit in a different `transform` than the " *
            "embedding's; train it on the embedding, `train(Propagator(; …), emb, y)`"))
    return nothing
end

# The fitted transform a component carries (`NoStage()` if none)
_transform_of(p::TransformedPropagator) = p.transform
_transform_of(p::Propagator) = _transform_of(p.core)
_transform_of(d::TransformedDecoder) = d.transform
_transform_of(::Any) = _NO

# The embedding and `part` (the propagator or decoder) must share one fitted transform:
# the rollout feeds `part`'s output straight back into the encoder.
function _check_shared_transf(embedding::Embedding, part, name::String)
    embedding.encoder.transform == _transform_of(part) || throw(ArgumentError(
        "the embedding and the $name were fit with different `transform`s. Train the " *
        "$name on the embedding (`train($(name == "decoder" ? "dec" : "prop"), emb, y)`), " *
        "so it inherits the embedding's transform."))
    return nothing
end

## Part keywords ##

# The keywords `Dynamics(embedding, propagator[, decoder])` checks across parts
const _MODEL_KEYS = (:transform, :bound, :space, :predict)
const _GP_KEYS = (
    :noise, :init_params, :kernel, :jitter, :max_jitter, :optimizer, :autodiff,
    :iterations, :g_tol, :show_trace)
const _EMBEDDING_KEYS = (:reduce_delay, :reduce_phase)
const _PROPAGATOR_KEYS = (:mode, :aggregator, :correlate, :extend_phase, :dt, _GP_KEYS...)
const _DECODER_KEYS = (:correlate, _GP_KEYS...)

function _check_part_keys(kw::NamedTuple, allowed, box::Symbol, part::String)
    model = intersect(keys(kw), _MODEL_KEYS)
    isempty(model) || throw(ArgumentError(
        "`$box` does not take $(join(model, ", ")): these keywords describe the whole model, " *
        "so set them on `Dynamics` itself"))
    bad = setdiff(keys(kw), allowed)
    isempty(bad) || throw(ArgumentError(
        "`$box` does not take $(join(bad, ", ")); the `$part` keywords it takes are: " *
        "$(join(allowed, ", "))"))
    return nothing
end

# Parse the row and `correlate` values the parts will parse, before any GP fit
function _check_part_values(space::AbstractPropSpace, emb::Embedding, predict, propagator,
        decoder)
    enc = emb.encoder
    rows = _rows_without_seasonal(predict, _idxs_seasonal(enc), indim(enc), "predict")
    rows = _parse_idxs(rows, collect(1:indim(enc)), "predict", "the rows of y")
    correlate_prop = get(propagator, :correlate, nothing)
    if space isa DataSpace
        _parse_correlate(rows, correlate_prop, "data propagator rows")
    else
        coords = setdiff(1:outdim(enc), _clock_phase_coords(enc))
        _parse_correlate(coords, correlate_prop, "phase propagator coordinates")
        _parse_correlate(rows, get(decoder, :correlate, nothing), "decoder rows")
    end
    return nothing
end

## From-data constructor ##

"""
    Dynamics(y, d, τ=1; transform=nothing, bound=nothing, space=DataSpace(), predict=nothing,
             embedding=(;), propagator=(;), decoder=(;))

Fit an [`Embedding`](@ref) of `y`, then the parts `space` needs, and compose them: a data
propagator in [`DataSpace`](@ref), or a phase propagator and a [`Decoder`](@ref) in
[`PhaseSpace`](@ref).

The top-level keywords describe the whole model, and `Dynamics(embedding, propagator[,
decoder])` checks them across the parts: `transform` and `bound` (as for `Embedding`; the
parts inherit them, so `y` is raw data and the dynamics returns raw data), `space`, and
`predict`, the rows of `y` the model forecasts (default: all but [`Seasonal`](@ref) clocks).
The data propagator or the decoder predicts them; `yt` gives the other rows. Each
`NamedTuple` holds the other keywords of one part's constructor:

- `embedding`: [`Embedding`](@ref)`(d; τ, …)` — `reduce_delay`, `reduce_phase`.
- `propagator`: [`Propagator`](@ref)`(; …)` — `mode`, `aggregator`, `dt`, `extend_phase`, `correlate`
  and the GP settings.
- `decoder`: [`Decoder`](@ref)`(; …)` — `correlate` and the GP settings;
  `PhaseSpace` only.

Every key, and every row and `correlate` value, is checked before any GP fit. To share GP
settings, splat one `NamedTuple` into both:

```julia
gp = (; iterations = 200)
Dynamics(y, 3; space = PhaseSpace(), predict = 1:2, propagator = (; gp..., dt = 7), decoder = gp)
```
"""
function Dynamics(
        y::_Target,
        d::_Delay,
        τ::_Delay = 1;
        transform = nothing,
        bound = nothing,
        space::AbstractPropSpace = DataSpace(),
        predict::Union{Nothing, _Rows} = nothing,
        embedding::NamedTuple = (;),
        propagator::NamedTuple = (;),
        decoder::NamedTuple = (;)
)
    _check_part_keys(embedding, _EMBEDDING_KEYS, :embedding, "Embedding")
    _check_part_keys(propagator, _PROPAGATOR_KEYS, :propagator, "Propagator")
    _check_part_keys(decoder, _DECODER_KEYS, :decoder, "Decoder")
    space isa DataSpace && !isempty(decoder) &&
        throw(ArgumentError(
            "`decoder` applies to `space = PhaseSpace()`; a DataSpace() Dynamics has no decoder"))
    # The descriptions run their eager checks before the slow embedding fit
    emb_spec = Embedding(d; τ, transform, bound, embedding...)
    if space isa DataSpace
        prop_spec = Propagator(; space, predict, propagator...)
        dec_spec = nothing
    else
        prop_spec = Propagator(; space, propagator...)
        dec_spec = Decoder(; predict, decoder...)
    end
    emb = train(emb_spec, y)
    _check_part_values(space, emb, predict, propagator, decoder)
    prop = train(prop_spec, emb, y)
    return isnothing(dec_spec) ? Dynamics(emb, prop) :
           Dynamics(emb, prop, train(dec_spec, emb, y))
end
