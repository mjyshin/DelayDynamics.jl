## DelayMap ##

"""
    DelayMap{F, E, P, D}
    DelayMap(embedding, propagator)            # data space, or phase space with `Decoder()`
    DelayMap(embedding, propagator, decoder)   # phase space

A forecast model: an [`Embedding`](@ref), a [`Propagator`](@ref), and, in phase space, a
[`Decoder`](@ref) (`decoder` is `nothing` in data space). A description with a
`PhaseSpace()` propagator and no decoder gets `Decoder()`. Build it from descriptions and
train it in one call, `train(DelayMap(Embedding(d), Propagator(; …)), y)`, or from parts
trained on one embedding. All parts are descriptions, or all are trained.

- Data space: the propagator forecasts rows of `y`, and each step re-encodes the new data
  window into the next phase point.
- Phase space: the propagator advances the phase coordinates, and the decoder maps them to
  (a subset of) the data rows. Each step is either *filtered* (decoded, then re-encoded,
  before it is committed) or not, chosen by `filter_phase` at
  [`DynamicalSystem`](@ref)/[`DiscreteProblem`](@ref) construction, since it sets the
  state shape (a `Y_buf` window or a `y_last` vector):

      z(t) --[propagator]--> z'(t+1) --[decoder]--> y(t+1) --[encoder]--> z(t+1)

The embedding owns the one fitted `transform` (see [`Embedding`](@ref)). Parts trained
apart must be trained on this embedding (`train(prop, emb, y)`, `train(dec, emb, y)`):
they work in its transformed units `u`, and so does the rollout. `DelayMap` does not check
that. Raw data enter at `DynamicalSystem`/`DiscreteProblem` (`y0`, `yt`) and leave at
solutions and `current_state`.
"""
struct DelayMap{
    F, E <: Embedding{F}, P <: Propagator{F}, D <: Union{Nothing, AbstractDecoder{F}}}
    embedding::E
    propagator::P
    decoder::D

    function DelayMap(embedding::E,
            propagator::P,
            decoder::D) where {
            F, E <: Embedding{F}, P <: Propagator{F},
            D <: Union{Nothing, AbstractDecoder{F}}}
        F === Nothing ? _check_description(propagator, decoder) :
        _check_parts(embedding, propagator, decoder)
        return new{F, E, P, D}(embedding, propagator, decoder)
    end
end

function DelayMap(embedding::Embedding, propagator::AbstractPropagator)
    DelayMap(embedding, propagator, _default_decoder(propagator))
end
_default_decoder(::AbstractPropagator) = nothing
_default_decoder(p::Propagator{Nothing}) = p.space isa PhaseSpace ? Decoder() : nothing
# Reached when the parts' element types differ: descriptions mixed with trained parts, or
# mixed precision
function DelayMap(embedding::Embedding, propagator::AbstractPropagator,
        decoder::Union{Nothing, AbstractDecoder})
    propagator isa Propagator || throw(ArgumentError(
        "DelayMap takes a `Propagator`, got $(nameof(typeof(propagator)))"))
    parts = isnothing(decoder) ? (embedding, propagator) : (embedding, propagator, decoder)
    n_trained = count(_istrained, parts)
    0 < n_trained < length(parts) && throw(ArgumentError(
        "DelayMap takes descriptions only or trained parts only: use " *
        "train(DelayMap(embedding, propagator[, decoder]), y) to train them together"))
    throw(ArgumentError("the embedding, propagator and decoder must share one element " *
                        "type, got $(eltype(embedding)), $(eltype(propagator))" *
                        (isnothing(decoder) ? "" : " and $(eltype(decoder))")))
end

# The checks a description allows before any data: the space and the decoder agree
function _check_description(propagator::Propagator, ::Nothing)
    propagator.space isa DataSpace || throw(ArgumentError(
        "a PhaseSpace() propagator needs a decoder: use DelayMap(embedding, propagator, decoder)"))
    return nothing
end
function _check_description(propagator::Propagator, ::AbstractDecoder)
    propagator.space isa PhaseSpace || throw(ArgumentError(
        "a DataSpace() propagator takes no decoder: use DelayMap(embedding, propagator)"))
    return nothing
end

"""
    train(rule::DelayMap, y) -> DelayMap

Train every part of `rule` on `y` (`dims × time`): the embedding first, then the
propagator and the decoder on it. Every row and `correlate` setting is checked against the
trained embedding before any GP fit. On a trained `DelayMap`, `train` refits every part from its
settings and returns a new map.
"""
function train(rule::DelayMap, y::_Target)
    emb = train(rule.embedding, y)
    _check_part_values(emb, rule.propagator, rule.decoder)
    prop = train(rule.propagator, emb, y)
    return isnothing(rule.decoder) ? DelayMap(emb, prop) :
           DelayMap(emb, prop, train(rule.decoder, emb, y))
end

_istrained(::DelayMap{Nothing}) = false
_istrained(::DelayMap) = true
_train_hint(::DelayMap) = "train(rule, y)"

const _DataMap{F} = DelayMap{F, <:Any, <:Any, Nothing}
const _PhaseMap{F} = DelayMap{F, <:Any, <:Any, <:AbstractDecoder}

# The aggregator of the rollout: the propagator's
_aggregator(dyn::DelayMap) = dyn.propagator.aggregator

# `dyn` with the propagator aggregator `agg`; the fitted parts are shared, not refit
function _with_aggregator(dyn::DelayMap, agg::AbstractAggregator)
    DelayMap(dyn.embedding, setproperties(dyn.propagator; aggregator = agg), dyn.decoder)
end

# The one fitted transform, owned by the embedding
_transform(dyn::DelayMap) = dyn.embedding.encoder.transform

# The rows of `y` the step samples; the other rows come from `yt`
idxs_predicted(dyn::_DataMap) = idxs_predicted(dyn.propagator)
idxs_predicted(dyn::_PhaseMap) = idxs_predicted(dyn.decoder)

Base.eltype(::DelayMap{F}) where {F} = F
function Base.size(dyn::DelayMap)
    enc = dyn.embedding.encoder
    n_out = dyn.decoder === nothing ? outdim(dyn.propagator) :
            length(idxs_predicted(dyn.decoder))
    return (indim(enc), outdim(enc), n_out, length(_dt(dyn.propagator)))
end
Base.size(dyn::DelayMap, i::Int) = size(dyn)[i]

function _check_parts(embedding::Embedding, propagator, ::Nothing)
    _check_trained(embedding, "DelayMap")
    _output(propagator) isa DataOutput || throw(ArgumentError(
        "a trained phase propagator needs a trained decoder: use " *
        "DelayMap(embedding, propagator, train(Decoder(), embedding, y))"))
    all(idxs_predicted(propagator) .≤ indim(embedding.encoder)) || throw(ArgumentError(
        "the propagator's rows $(idxs_predicted(propagator)) exceed " *
        "indim(embedding.encoder) = $(indim(embedding.encoder))"))
    _check_not_seasonal(embedding, idxs_predicted(propagator), "propagated rows")
    _check_input(embedding, _input(propagator), indim(propagator))
    return nothing
end

function _check_parts(embedding::Embedding, propagator, decoder::AbstractDecoder)
    _check_trained(embedding, "DelayMap")
    enc = embedding.encoder
    _output(propagator) isa PhaseOutput || throw(ArgumentError(
        "a data propagator takes no decoder: use DelayMap(embedding, propagator)"))
    _check_input(embedding, _input(propagator), indim(propagator))
    all(idxs_predicted(decoder) .≤ indim(enc)) || throw(ArgumentError(
        "the decoder's rows $(idxs_predicted(decoder)) exceed indim(embedding.encoder) = $(indim(enc))"))
    _check_not_seasonal(embedding, idxs_predicted(decoder), "decoded rows")
    clock = intersect(idxs_predicted(propagator), _clock_phase_coords(enc))
    isempty(clock) || throw(ArgumentError(
        "the phase propagator models the Seasonal clock coordinate(s) $clock of the " *
        "embedding; train it on the embedding, `train(Propagator(; space = PhaseSpace()), emb)`, which leaves them out"))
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
    return nothing
end

## Cross-part checks ##

# Parse the row and `correlate` settings of the parts against the trained embedding, before
# any GP fit (the propagator's fit would otherwise come before a decoder error)
function _check_part_values(emb::Embedding, prop::Propagator, ::Nothing)
    _parse_correlate(_predict_rows(emb, prop.predict), prop.correlate, "data propagator rows")
    return nothing
end
function _check_part_values(emb::Embedding, prop::Propagator, dec::AbstractDecoder)
    enc = emb.encoder
    coords = setdiff(1:outdim(enc), _clock_phase_coords(enc))
    _parse_correlate(coords, prop.correlate, "phase propagator coordinates")
    _parse_correlate(_predict_rows(emb, dec.predict), dec.correlate, "decoder rows")
    return nothing
end
