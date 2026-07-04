## Propagation-space spec ##

"""
    PropSpace

Singleton-trait supertype selecting which space the from-data [`Dynamics`](@ref)
constructor builds in: [`DataSpace`](@ref) (default) or [`PhaseSpace`](@ref).
"""
abstract type PropSpace end
struct DataSpace <: PropSpace end
struct PhaseSpace <: PropSpace end

## Data dynamics ##

abstract type Dynamics{F <: AbstractFloat, P, K} end
abstract type AbstractDataDynamics{F, Di, P, Do, K} <: Dynamics{F, P, K} end

Base.size(::AbstractDataDynamics{F, Di, P, Do, K}) where {F, Di, P, Do, K} = (Di, P, Do, K)
Base.size(dynamics::Dynamics, i::Int) = size(dynamics)[i]
Base.eltype(::Dynamics{F}) where {F} = F

"""
    DataDynamics{F, Di, P, Do, K}

Data dynamics where the propagator consumes only the phase coordinates produced
by the encoder. `Di = indim(encoder)`, `P = outdim(encoder)`, `Do` = output vars
of the propagator, `K` = number of time-step lags.

Accepts either a [`DataPropagator`](@ref) or a [`JointDataPropagator`](@ref).
"""
struct DataDynamics{F <: AbstractFloat, Di, P, Do, K} <:
       AbstractDataDynamics{F, Di, P, Do, K}
    propagator::AbstractDataPropagator{F, P, Do, K}
    encoder::Encoder{F}

    function DataDynamics(
            propagator::AbstractDataPropagator{F, P, Do, K},
            encoder::Encoder{F}
    ) where {F, P, Do, K}
        Di = indim(encoder)
        outdim(encoder) == P || throw(
            DimensionMismatch(
            "encoder outdim $(outdim(encoder)) must equal propagator phase dim P=$P"
        )
        )
        Di ≥ Do ||
            throw(ArgumentError("indim(encoder)=$Di must be ≥ propagator output Do=$Do"))
        all(propagator.vars .≤ Di) ||
            throw(ArgumentError("propagator vars exceed indim(encoder)=$Di"))
        return new{F, Di, P, Do, K}(propagator, encoder)
    end
end

"""
    ExtendedDataDynamics{F, Di, P, Do, K}

Data dynamics where the propagator's input is the *concatenation* of standardized raw data
and the phase coordinates (size `Di + P`). The standardized-data half is built by the
*propagator's own* fitted transform (see `_apply_input_transform!`/`_input_std` on the
`ExtendedData*Propagator`), not by `encoder` — `encoder` here is used only for its normal
job, producing the phase (`Z`) half. When the propagator was also fit with `asinh=true`,
that half is `asinh`-warped too (`_input_asinh`), from the same fit used to warp the
regression target. Use `Propagator(z, y; extend_phase=true)` (or the `Propagator(emb, y;
extend_phase=true)` convenience wrapper) to build the compatible propagator.
"""
struct ExtendedDataDynamics{F <: AbstractFloat, Di, P, Do, K} <:
       AbstractDataDynamics{F, Di, P, Do, K}
    propagator::AbstractDataPropagator{F, Pe, Do, K} where {Pe}
    encoder::Encoder{F}

    function ExtendedDataDynamics(
            propagator::AbstractDataPropagator{F, Pe, Do, K},
            encoder::Encoder{F}
    ) where {F, Pe, Do, K}
        Di = indim(encoder)
        P = outdim(encoder)
        Pe == Di + P || throw(
            DimensionMismatch(
            "propagator phase dim Pe=$Pe must equal indim + outdim = $(Di + P)"
        )
        )
        Do ≤ Di ||
            throw(ArgumentError("propagator output Do=$Do must be ≤ indim(encoder)=$Di"))
        all(propagator.vars .≤ Di) ||
            throw(ArgumentError("propagator vars exceed indim(encoder)=$Di"))
        return new{F, Di, P, Do, K}(propagator, encoder)
    end
end

## Phase dynamics ##

"""
    PhaseDynamics{F, P, D, K}

Phase-space dynamics: a phase propagator that advances the phase coordinates,
plus a decoder that maps phase back to (a subset of) the data variables.
"""
struct PhaseDynamics{F <: AbstractFloat, P, D, K} <: Dynamics{F, P, K}
    propagator::AbstractPhasePropagator{F, P, K}
    decoder::AbstractDecoder{F, P, D}

    function PhaseDynamics(
            propagator::AbstractPhasePropagator{F, P, K},
            decoder::AbstractDecoder{F, P, D}
    ) where {F, P, D, K}
        return new{F, P, D, K}(propagator, decoder)
    end
end

Base.size(::PhaseDynamics{F, P, D, K}) where {F, P, D, K} = (P, D, K)

## Dynamics constructors ##

"""
    Dynamics(propagator, encoder::Encoder) -> DataDynamics or ExtendedDataDynamics
    Dynamics(propagator, decoder::Decoder) -> PhaseDynamics

Dispatch to [`DataDynamics`](@ref) / [`ExtendedDataDynamics`](@ref) (when
`encoder` is supplied) or [`PhaseDynamics`](@ref) (when `decoder` is supplied).

Pass an [`ExtendedDataPropagator`](@ref) or [`JointExtendedDataPropagator`](@ref)
as `propagator` to obtain `ExtendedDataDynamics`; any other
`AbstractDataPropagator` gives `DataDynamics`.
"""
function Dynamics(propagator::JointExtendedDataPropagator, encoder::Encoder)
    ExtendedDataDynamics(propagator, encoder)
end
function Dynamics(propagator::ExtendedDataDeltaPropagator, encoder::Encoder)
    ExtendedDataDynamics(propagator, encoder)
end
function Dynamics(propagator::ExtendedDataValuePropagator, encoder::Encoder)
    ExtendedDataDynamics(propagator, encoder)
end

# `TransformedDataPropagator` (from `Propagator(...; asinh=true)`) is generic over its
# inner propagator, so it can't be dispatched on like the three concrete Extended* types
# above — check the wrapped propagator instead.
function Dynamics(propagator::TransformedDataPropagator, encoder::Encoder)
    propagator.prop isa Union{
        JointExtendedDataPropagator, ExtendedDataDeltaPropagator, ExtendedDataValuePropagator
    } && return ExtendedDataDynamics(propagator, encoder)
    return DataDynamics(propagator, encoder)
end

function Dynamics(propagator::AbstractDataPropagator, encoder::Encoder)
    DataDynamics(propagator, encoder)
end
function Dynamics(propagator::AbstractPhasePropagator, decoder::AbstractDecoder)
    PhaseDynamics(propagator, decoder)
end

Dynamics(p::JointExtendedDataPropagator, emb::Embedding) = Dynamics(p, emb.encoder)
Dynamics(p::ExtendedDataDeltaPropagator, emb::Embedding) = Dynamics(p, emb.encoder)
Dynamics(p::ExtendedDataValuePropagator, emb::Embedding) = Dynamics(p, emb.encoder)
Dynamics(p::AbstractDataPropagator, emb::Embedding) = Dynamics(p, emb.encoder)

# Type-promotion: DataDynamics(Extended*, enc) → ExtendedDataDynamics
DataDynamics(p::JointExtendedDataPropagator, enc::Encoder) = ExtendedDataDynamics(p, enc)
DataDynamics(p::ExtendedDataDeltaPropagator, enc::Encoder) = ExtendedDataDynamics(p, enc)
DataDynamics(p::ExtendedDataValuePropagator, enc::Encoder) = ExtendedDataDynamics(p, enc)

## From-data convenience constructors ##

"""
    DataDynamics(y, d, τ=1; reducer_phase=PCAReducer(), prop_mode=JointMode(), extend_phase=false,
                 asinh=nothing, kwargs_embedding=NamedTuple(), kwargs_propagator=NamedTuple())

One-shot constructor: fits an `Embedding`, trains a data `Propagator`, and
composes them into a [`DataDynamics`](@ref) (or [`ExtendedDataDynamics`](@ref)
when `extend_phase=true`).

`reducer_phase` is injected into `kwargs_embedding` as a default; `prop_mode` and
`extend_phase` are injected into `kwargs_propagator`. `asinh`, left at its default
(`nothing`), is *not* forced into either group — `Propagator(emb, y; ...)`'s own default
already mirrors `has_asinh(emb.encoder)`, so an `emb` fit with `asinh=true` (whether via
this function's `asinh=true` below or via `kwargs_embedding=(; asinh=true)` directly)
gets a `Propagator` trained/sampled with `asinh` too, with nothing else to set. Passing
`asinh=true`/`false` here explicitly seeds both `kwargs_embedding` and `kwargs_propagator`
with that concrete value as a convenience default; any key already present in the
respective kwargs group still takes precedence, e.g. `DataDynamics(y, d; asinh=true,
kwargs_propagator=(; asinh=false))` decouples them, turning it on only for the embedding.
"""
function DataDynamics(
        y::_Input,
        d::Int,
        τ::Int = 1;
        reducer_phase::Union{Nothing, Reducer} = PCAReducer(),
        prop_mode::PropMode = JointMode(),
        extend_phase::Bool = false,
        asinh::Union{Nothing, Bool} = nothing,
        kwargs_embedding::NamedTuple = NamedTuple(),
        kwargs_propagator::NamedTuple = NamedTuple()
)
    asinh_kw = isnothing(asinh) ? NamedTuple() : (; asinh)
    emb_kw = merge((reducer_phase = reducer_phase,), asinh_kw, kwargs_embedding)
    emb = Embedding(y, d, τ; emb_kw...)
    prop_kw = merge((prop_mode = prop_mode, extend_phase = extend_phase), asinh_kw, kwargs_propagator)
    prop = Propagator(emb, y; prop_kw...)
    return Dynamics(prop, emb.encoder)
end

"""
    PhaseDynamics(y, d, τ=1; reducer_phase=PCAReducer(), prop_mode=JointMode(), asinh=false,
                  kwargs_embedding=NamedTuple(), kwargs_propagator=NamedTuple(),
                  kwargs_decoder=NamedTuple())

One-shot constructor: fits an `Embedding`, trains a phase `Propagator` and a
`Decoder`, and composes them into a [`PhaseDynamics`](@ref).

`reducer_phase` is injected into `kwargs_embedding`; `prop_mode` is injected into
`kwargs_propagator`. `asinh` is injected as a default into `kwargs_embedding` and
`kwargs_decoder` (the phase `Propagator` here has no `y` target, so `asinh` has nothing
to do there — see [`DataDynamics`](@ref)'s docstring for the "why" of this convenience).
Any key already present in the respective group takes precedence.
"""
function PhaseDynamics(
        y::_Input,
        d::Int,
        τ::Int = 1;
        reducer_phase::Union{Nothing, Reducer} = PCAReducer(),
        prop_mode::PropMode = JointMode(),
        asinh::Bool = false,
        kwargs_embedding::NamedTuple = NamedTuple(),
        kwargs_propagator::NamedTuple = NamedTuple(),
        kwargs_decoder::NamedTuple = NamedTuple()
)
    emb_kw = merge((reducer_phase = reducer_phase, asinh = asinh), kwargs_embedding)
    emb = Embedding(y, d, τ; emb_kw...)
    prop_kw = merge((prop_mode = prop_mode,), kwargs_propagator)
    prop = Propagator(emb; prop_kw...)
    dec_kw = merge((asinh = asinh,), kwargs_decoder)
    dec = Decoder(emb, y; dec_kw...)
    return PhaseDynamics(prop, dec)
end

"""
    Dynamics(y, d, τ=1; prop_space=DataSpace(), reducer_phase=PCAReducer(), prop_mode=JointMode(),
             extend_phase=false, asinh=nothing, kwargs_embedding=NamedTuple(),
             kwargs_propagator=NamedTuple(), kwargs_decoder=NamedTuple())

Unified from-data constructor. `prop_space=DataSpace()` (default) calls
[`DataDynamics`](@ref); `prop_space=PhaseSpace()` calls [`PhaseDynamics`](@ref) (which
has no `Propagator`-side `asinh` mirroring to preserve, so `nothing` there just means
`false`, i.e. `PhaseDynamics`'s own default).
`extend_phase` and `kwargs_decoder` are silently unused for the non-applicable space.
"""
function Dynamics(
        y::_Input,
        d::Int,
        τ::Int = 1;
        prop_space::PropSpace = DataSpace(),
        reducer_phase::Union{Nothing, Reducer} = PCAReducer(),
        prop_mode::PropMode = JointMode(),
        extend_phase::Bool = false,
        asinh::Union{Nothing, Bool} = nothing,
        kwargs_embedding::NamedTuple = NamedTuple(),
        kwargs_propagator::NamedTuple = NamedTuple(),
        kwargs_decoder::NamedTuple = NamedTuple()
)
    if prop_space isa DataSpace
        return DataDynamics(y, d, τ; reducer_phase, prop_mode, extend_phase,
            asinh, kwargs_embedding, kwargs_propagator)
    else
        return PhaseDynamics(
            y, d, τ; reducer_phase, prop_mode, asinh = isnothing(asinh) ? false : asinh,
            kwargs_embedding, kwargs_propagator, kwargs_decoder
        )
    end
end
