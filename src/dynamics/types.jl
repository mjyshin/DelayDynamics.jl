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
    F, E <: Embedding{F}, P <: AbstractPropagator{F},
    D <: Union{Nothing, AbstractDecoder{F}}, R <: Encoder{F}
} <: AbstractDynamics{F}
    embedding::E
    propagator::P
    decoder::D
    rollout_encoder::R

    function Dynamics(embedding::E,
            propagator::P,
            decoder::D) where {
            F, E <: Embedding{F}, P <: AbstractPropagator{F},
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

const _DataDynamics{F} = Dynamics{F, <:Any, <:Any, Nothing}
const _PhaseDynamics{F} = Dynamics{F, <:Any, <:Any, <:AbstractDecoder}

# The one fitted transform, owned by the embedding
_transform(dyn::Dynamics) = dyn.embedding.encoder.transform

Base.eltype(::AbstractDynamics{F}) where {F} = F
function Base.size(dyn::Dynamics)
    enc = dyn.embedding.encoder
    n_out = dyn.decoder === nothing ? outdim(dyn.propagator) :
            length(vars_decoded(dyn.decoder))
    return (indim(enc), outdim(enc), n_out, length(_dt(dyn.propagator)))
end
Base.size(dyn::Dynamics, i::Int) = size(dyn)[i]

function _check_parts(embedding::Embedding, propagator, ::Nothing)
    _output(propagator) isa DataOutput || throw(ArgumentError(
        "a phase propagator needs a decoder: use Dynamics(embedding, propagator, decoder)"))
    all(vars_propagated(propagator) .≤ indim(embedding.encoder)) || throw(ArgumentError(
        "the propagator's rows $(vars_propagated(propagator)) exceed " *
        "indim(embedding.encoder) = $(indim(embedding.encoder))"))
    _check_not_seasonal(embedding, vars_propagated(propagator), "propagated rows")
    _check_input(embedding, _input(propagator), indim(propagator))
    _check_shared_transf(embedding, propagator, "propagator")
    return nothing
end

function _check_parts(embedding::Embedding, propagator, decoder::AbstractDecoder)
    enc = embedding.encoder
    _output(propagator) isa PhaseOutput || throw(ArgumentError(
        "a data propagator takes no decoder: use Dynamics(embedding, propagator)"))
    _check_input(embedding, _input(propagator), indim(propagator))
    all(vars_decoded(decoder) .≤ indim(enc)) || throw(ArgumentError(
        "decoder vars_decoded exceed indim(embedding.encoder) = $(indim(enc))"))
    _check_not_seasonal(embedding, vars_decoded(decoder), "decoded rows")
    clock = intersect(vars_propagated(propagator), _clock_phase_coords(enc))
    isempty(clock) || throw(ArgumentError(
        "the phase propagator models the Seasonal clock coordinate(s) $clock of the " *
        "embedding; refit with `Propagator(emb)`, which leaves them out"))
    _check_shared_transf(embedding, decoder, "decoder")
    return nothing
end

# The propagator reads the extended rows (if any) above the embedding's phase point
function _check_input(embedding::Embedding, input, n_in::Int)
    enc = embedding.encoder
    rows_extended = something(vars_extended(input), Int[])
    n_in == length(rows_extended) + outdim(enc) || throw(DimensionMismatch(
        "the propagator reads $n_in input rows, but the embedding gives " *
        "$(length(rows_extended)) extended rows + $(outdim(enc)) phase coordinates"))
    all(rows_extended .≤ indim(enc)) || throw(ArgumentError(
        "the extended rows $rows_extended exceed indim(embedding.encoder) = $(indim(enc))"))
    _check_not_seasonal(embedding, rows_extended, "extended rows")
    input isa ExtendedInput && input.transform != enc.transform &&
        throw(ArgumentError(
            "the propagator's extended input was fit in a different `transform` than the " *
            "embedding's; fit it with `Propagator(embedding, y; …)`"))
    return nothing
end

# The fitted transform a component carries (`NoStage()` if none)
_transform_of(p::TransformedPropagator) = p.transform
_transform_of(d::TransformedDecoder) = d.transform
_transform_of(::Any) = _NO

# The embedding and `part` (the propagator or decoder) must share one fitted transform:
# the rollout feeds `part`'s output straight back into the encoder.
function _check_shared_transf(embedding::Embedding, part, name::String)
    embedding.encoder.transform == _transform_of(part) || throw(ArgumentError(
        "the embedding and the $name were fit with different `transform`s. Build the " *
        "$name from the embedding (`$(name == "decoder" ? "Decoder" : "Propagator")" *
        "(embedding, y)`), so it inherits the embedding's transform."))
    return nothing
end

## Part keywords ##

# The keywords every part must share, set on `Dynamics` itself
const _SHARED_KEYS = (:transform, :bound, :space)
const _GP_KEYS = (
    :noise, :init_params, :kernel, :jitter, :max_jitter, :optimizer, :autodiff,
    :iterations, :g_tol, :show_trace)
const _EMBEDDING_KEYS = (:reduce_delay, :reduce_phase)
const _PROPAGATOR_KEYS = (:mode, :propagate, :correlate, :extend_phase, :dt, _GP_KEYS...)
const _DECODER_KEYS = (:decode, :correlate, _GP_KEYS...)

function _check_part_keys(kw::NamedTuple, allowed, box::Symbol, part::String)
    shared = intersect(keys(kw), _SHARED_KEYS)
    isempty(shared) || throw(ArgumentError(
        "`$box` does not take $(join(shared, ", ")): every part must share these keywords, so " *
        "set them on `Dynamics` itself"))
    bad = setdiff(keys(kw), allowed)
    isempty(bad) || throw(ArgumentError(
        "`$box` does not take $(join(bad, ", ")); the `$part` keywords it takes are: " *
        "$(join(allowed, ", "))"))
    return nothing
end

## From-data constructor ##

"""
    Dynamics(y, d, τ=1; transform=nothing, bound=nothing, space=DataSpace(),
             embedding=(;), propagator=(;), decoder=(;))

Fit an [`Embedding`](@ref) of `y`, then the parts `space` needs, and compose them: a data
propagator in [`DataSpace`](@ref), or a phase propagator and a [`Decoder`](@ref) in
[`PhaseSpace`](@ref).

The top-level keywords are the ones every part must share, which
`Dynamics(embedding, propagator[, decoder])` checks: `transform` and `bound` (as for
`Embedding`; the parts inherit them, so `y` is raw data and the dynamics returns raw data)
and `space`. Each `NamedTuple` holds the other keywords of one part's constructor:

- `embedding`: [`Embedding`](@ref)`(y, d, τ; …)` — `reduce_delay`, `reduce_phase`.
- `propagator`: [`Propagator`](@ref)`(embedding, y; …)` — `mode`, `dt`, `propagate`,
  `extend_phase`, `correlate` and the GP settings.
- `decoder`: [`Decoder`](@ref)`(embedding, y; …)` — `decode`, `correlate` and the GP
  settings; `PhaseSpace` only.

Every key is checked before any fit. To share GP settings, splat one `NamedTuple` into both:

```julia
gp = (; iterations = 200)
Dynamics(y, 3; space = PhaseSpace(), propagator = (; gp..., dt = 7), decoder = gp)
```
"""
function Dynamics(
        y::_Target,
        d::_Delay,
        τ::_Delay = 1;
        transform = nothing,
        bound = nothing,
        space::AbstractPropSpace = DataSpace(),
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
    emb = Embedding(y, d, τ; transform, bound, embedding...)
    return _fit_dynamics(space, emb, y, propagator, decoder)
end

function _fit_dynamics(::DataSpace, emb::Embedding, y, propagator, decoder)
    return Dynamics(emb, Propagator(emb, y; space = DataSpace(), propagator...))
end

function _fit_dynamics(::PhaseSpace, emb::Embedding, y, propagator, decoder)
    prop = Propagator(emb, y; space = PhaseSpace(), propagator...)
    return Dynamics(emb, prop, Decoder(emb, y; decoder...))
end
