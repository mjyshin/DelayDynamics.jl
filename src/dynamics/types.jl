## Propagation-space spec ##

"""
    PropSpace

Trait supertype selecting which space the from-data [`Dynamics`](@ref) constructor
builds in: [`DataSpace`](@ref) (default) or [`PhaseSpace`](@ref). A spec carries the
keywords for the parts only its space has.
"""
abstract type PropSpace end

"""
    DataSpace(; propagate=nothing, extend_phase=nothing)

Build [`DataDynamics`](@ref)/[`ExtendedDataDynamics`](@ref) from the from-data
[`Dynamics`](@ref) constructor. Both keywords pass to the data [`Propagator`](@ref):

- `propagate`: the rows of `y` to forecast. Default `nothing`, all rows.
- `extend_phase`: the rows of `y` prepended to the propagator input, with the values of
  `Propagator(emb, y; extend_phase)`. Default `nothing`, the variables the encoder reduced.
"""
struct DataSpace <: PropSpace
    propagate::Union{Nothing, Vector{Int}}
    extend_phase::Union{Nothing, Bool, Vector{Int}}
end
function DataSpace(; propagate::Union{Nothing, _Rows} = nothing,
        extend_phase::Union{Nothing, Bool, _Rows} = nothing)
    DataSpace(_collect_vars(propagate), _collect_vars(extend_phase))
end

"""
    PhaseSpace(; decode=nothing, correlate_dec=nothing)

Build [`PhaseDynamics`](@ref) from the from-data [`Dynamics`](@ref) constructor. Both
keywords pass to the [`Decoder`](@ref):

- `decode`: the rows of `y` to forecast (decode). Default `nothing`, all rows.
- `correlate_dec`: which decoder outputs to couple, with the values of
  `Decoder(emb, y; correlate)`. Default `nothing`, independent GPs.
"""
struct PhaseSpace{C} <: PropSpace
    decode::Union{Nothing, Vector{Int}}
    correlate_dec::C
end
function PhaseSpace(; decode::Union{Nothing, _Rows} = nothing, correlate_dec = nothing)
    PhaseSpace(_collect_vars(decode), correlate_dec)
end

# Store a row selection as `Vector{Int}`; pass `nothing` and `Bool` through
_collect_vars(x) = x
_collect_vars(x::_Rows) = x isa Int ? [x] : collect(Int, x)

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
of the propagator, `K` = number of time-step lags. Carries the full
[`Embedding`](@ref) (not just its encoder) so new ambient data can always be
encoded into a phase point.

Accepts either an [`AbstractDataPropagator`](@ref) or a [`JointDataPropagator`](@ref).

Its constructor checks that the embedding and the propagator (or decoder) share one fitted
`transform` (see [`Embedding`](@ref)), and keeps it in `transform`. `embedding`,
`propagator` and `decoder` are stored as given, in raw units. The rollout runs in
transformed units `u`, through `rollout_encoder` (the encoder without its transform) and
the unwrapped propagator and decoder: raw data enter at `DynamicalSystem`/`DiscreteProblem`
(`y0`, `yt`) and leave at solutions and `current_state`.
"""
struct DataDynamics{F <: AbstractFloat, Di, P, Do, K} <:
       AbstractDataDynamics{F, Di, P, Do, K}
    embedding::Embedding{F, Di, P}
    propagator::AbstractDataPropagator{F, P, Do, K}
    transform::Union{NoStage, RowTransform{F}}
    rollout_encoder::Encoder{F}

    function DataDynamics(
            embedding::Embedding{F, Di, P},
            propagator::AbstractDataPropagator{F, P, Do, K}
    ) where {F, Di, P, Do, K}
        Di ≥ Do ||
            throw(ArgumentError("indim(embedding.encoder)=$Di must be ≥ propagator output Do=$Do"))
        all(propagator.vars_propagated .≤ Di) ||
            throw(ArgumentError("propagator vars_propagated exceed indim(embedding.encoder)=$Di"))
        _check_not_seasonal(embedding, propagator.vars_propagated, "propagated rows")
        tr = _shared_transf(embedding, propagator, "propagator")
        return new{F, Di, P, Do, K}(
            embedding, propagator, tr, _untransformed(embedding.encoder))
    end
end

"""
    ExtendedDataDynamics{F, Di, P, Do, K}

Data dynamics where the propagator's input is the concatenation of
standardized raw data and the phase coordinates: size `Pe =
length(vars_extended) + P`. `vars_extended` is always non-empty — the subset of
`1:Di` original variables the propagator was fit to prepend (see
[`_vars_extended`](@ref)).

The propagator's own fitted z-score builds the standardized-data half
(`_apply_input_transform!`/`_input_std`) from the transformed data `u`; the embedding's
encoder only produces the phase (`Z`) half.

Build a compatible propagator with `Propagator(z, y; extend_phase=true)` or
the `Propagator(emb, y; extend_phase=true)` wrapper — the latter can return
a plain propagator instead, if `emb`'s encoder reduced nothing, in which
case `Dynamics(emb, propagator)` builds a `DataDynamics`, not this type.
"""
struct ExtendedDataDynamics{F <: AbstractFloat, Di, P, Do, K} <:
       AbstractDataDynamics{F, Di, P, Do, K}
    embedding::Embedding{F, Di, P}
    propagator::AbstractDataPropagator{F, Pe, Do, K} where {Pe}
    transform::Union{NoStage, RowTransform{F}}
    rollout_encoder::Encoder{F}

    function ExtendedDataDynamics(
            embedding::Embedding{F, Di, P},
            propagator::AbstractDataPropagator{F, Pe, Do, K}
    ) where {F, Di, P, Pe, Do, K}
        vars_extended = _vars_extended(propagator)
        isnothing(vars_extended) && throw(ArgumentError(
            "ExtendedDataDynamics requires an ExtendedData*Propagator/" *
            "JointExtendedDataPropagator (optionally TransformedDataPropagator-wrapped); " *
            "got $(typeof(propagator))"
        ))
        Pe == length(vars_extended) + P || throw(
            DimensionMismatch(
            "propagator phase dim Pe=$Pe must equal length(vars_extended) + outdim = " *
            "$(length(vars_extended) + P)"
        )
        )
        all(vars_extended .≤ Di) ||
            throw(ArgumentError("propagator vars_extended exceed indim(embedding.encoder)=$Di"))
        Do ≤ Di ||
            throw(ArgumentError("propagator output Do=$Do must be ≤ indim(embedding.encoder)=$Di"))
        all(propagator.vars_propagated .≤ Di) ||
            throw(ArgumentError("propagator vars_propagated exceed indim(embedding.encoder)=$Di"))
        _check_not_seasonal(embedding, propagator.vars_propagated, "propagated rows")
        _check_not_seasonal(embedding, vars_extended, "extended rows")
        tr = _shared_transf(embedding, propagator, "propagator")
        return new{F, Di, P, Do, K}(
            embedding, propagator, tr, _untransformed(embedding.encoder))
    end
end

## Phase dynamics ##

"""
    PhaseDynamics{F, Di, P, D, K}

Phase-space dynamics: a phase propagator that advances the phase
coordinates, plus a decoder that maps phase back to (a subset of) the data
variables. Also carries the full [`Embedding`](@ref), so new ambient data
can always be encoded into a phase point.

Each step can optionally be *filtered*: decoded, then re-encoded, before
being committed, instead of just keeping the propagator's raw output:

    z(t) --[phase propagator]--> z'(t+1) --[decoder]--> y(t+1) --[encoder]--> z(t+1)

Choose between filtered and the plain decoupled recursion (`z'(t+1)`
committed directly, decoding only a side-computation to report `y`) per-
[`DynamicalSystem`](@ref)/[`DiscreteProblem`](@ref) with `filter_phase` —
see their docstrings. The choice is fixed when per-trajectory state is
built (it needs a different shape: a `Y_buf` window vs. a `y_last` vector).
`filter_phase` can only be supplied that early, at `DiscreteProblem`/
`DynamicalSystem` construction; `aggregator` doesn't touch that shape, so it
can still be supplied later, at `solve(prob, aggregator)` or
`DynamicalSystem(prob; aggregator=...)`.
"""
struct PhaseDynamics{F <: AbstractFloat, Di, P, D, K} <: Dynamics{F, P, K}
    embedding::Embedding{F, Di, P}
    propagator::AbstractPhasePropagator{F, P, K}
    decoder::AbstractDecoder{F, P, D}
    transform::Union{NoStage, RowTransform{F}}
    rollout_encoder::Encoder{F}

    function PhaseDynamics(
            embedding::Embedding{F, Di, P},
            propagator::AbstractPhasePropagator{F, P, K},
            decoder::AbstractDecoder{F, P, D}
    ) where {F, Di, P, D, K}
        all(decoder.vars_decoded .≤ Di) ||
            throw(ArgumentError("decoder vars_decoded exceed indim(embedding.encoder)=$Di"))
        _check_not_seasonal(embedding, decoder.vars_decoded, "decoded rows")
        clock = intersect(_phase_vars_out(propagator), _clock_phase_coords(embedding.encoder))
        isempty(clock) || throw(ArgumentError(
            "the phase propagator models the Seasonal clock coordinate(s) $clock of the " *
            "embedding; refit with `Propagator(emb)`, which leaves them out"))
        tr = _shared_transf(embedding, decoder, "decoder")
        return new{F, Di, P, D, K}(
            embedding, propagator, decoder, tr, _untransformed(embedding.encoder))
    end
end

Base.size(::PhaseDynamics{F, Di, P, D, K}) where {F, Di, P, D, K} = (Di, P, D, K)

"""
    _NonExtendedDynamics{F, Di, P, Do, K}

Private dispatch union of [`DataDynamics`](@ref) and [`PhaseDynamics`](@ref):
the two `Dynamics` subtypes whose `build_initial_state` builds a plain,
non-extended `(Y_buf, Z_buf)` `ComponentArray` directly from the embedding's
encoder. [`ExtendedDataDynamics`](@ref) needs a separate method instead,
since it also concatenates the propagator's own standardized-input half
into `Z_buf`.
"""
const _NonExtendedDynamics{F, Di, P, Do, K} = Union{
    DataDynamics{F, Di, P, Do, K}, PhaseDynamics{F, Di, P, Do, K}}

# The fitted transform a component carries (`NoStage()` if none)
_transform_of(emb::Embedding) = emb.encoder.transform
_transform_of(p::Union{TransformedDataPropagator, TransformedDecoder}) = p.transform
_transform_of(::Any) = _NO

# The one fitted transform that `embedding` and `part` (the propagator or decoder) share.
# They must agree: the rollout feeds `part`'s output straight back into the encoder.
function _shared_transf(embedding::Embedding, part, name::String)
    tr = _transform_of(embedding)
    tr == _transform_of(part) || throw(ArgumentError(
        "the embedding and the $name were fit with different `transform`s. Build the " *
        "$name from the embedding (`$(name == "decoder" ? "Decoder" : "Propagator")" *
        "(embedding, y)`), so it inherits the embedding's transform."))
    return tr
end

## Dynamics constructors ##

"""
    Dynamics(embedding::Embedding, propagator) -> DataDynamics or ExtendedDataDynamics
    Dynamics(embedding::Embedding, propagator, decoder::AbstractDecoder) -> PhaseDynamics

Dispatch to [`DataDynamics`](@ref)/[`ExtendedDataDynamics`](@ref) (2-arg form, data
propagator) or [`PhaseDynamics`](@ref) (3-arg form, phase propagator + decoder).
`embedding` comes first in every form. Every `Dynamics` type is built *from* an
[`Embedding`](@ref). This mirrors how `Propagator`/`Decoder` are themselves already
fit from one (`Propagator(emb; ...)`, `Decoder(emb, y; ...)`).

Pass an [`ExtendedDataDeltaPropagator`](@ref), [`ExtendedDataValuePropagator`](@ref), or
[`JointExtendedDataPropagator`](@ref) as `propagator` to get `ExtendedDataDynamics`. Any
other `AbstractDataPropagator` gives `DataDynamics`.
"""
function Dynamics(embedding::Embedding, propagator::JointExtendedDataPropagator)
    ExtendedDataDynamics(embedding, propagator)
end
function Dynamics(embedding::Embedding, propagator::ExtendedDataDeltaPropagator)
    ExtendedDataDynamics(embedding, propagator)
end
function Dynamics(embedding::Embedding, propagator::ExtendedDataValuePropagator)
    ExtendedDataDynamics(embedding, propagator)
end

# `TransformedDataPropagator` (from a `transform`) is generic over its
# inner propagator. We cannot dispatch on it like the three concrete Extended* types
# above. Check the wrapped propagator instead.
function Dynamics(embedding::Embedding, propagator::TransformedDataPropagator)
    propagator.propagator isa Union{
        JointExtendedDataPropagator, ExtendedDataDeltaPropagator, ExtendedDataValuePropagator
    } && return ExtendedDataDynamics(embedding, propagator)
    return DataDynamics(embedding, propagator)
end

function Dynamics(embedding::Embedding, propagator::AbstractDataPropagator)
    DataDynamics(embedding, propagator)
end
function Dynamics(
        embedding::Embedding, propagator::AbstractPhasePropagator, decoder::AbstractDecoder
)
    PhaseDynamics(embedding, propagator, decoder)
end

# Type-promotion: DataDynamics(emb, Extended*) → ExtendedDataDynamics
DataDynamics(emb::Embedding, p::JointExtendedDataPropagator) = ExtendedDataDynamics(emb, p)
DataDynamics(emb::Embedding, p::ExtendedDataDeltaPropagator) = ExtendedDataDynamics(emb, p)
DataDynamics(emb::Embedding, p::ExtendedDataValuePropagator) = ExtendedDataDynamics(emb, p)

## From-data constructor ##

"""
    Dynamics(y, d, τ=1; prop_space=DataSpace(), kwargs...)

Fit an [`Embedding`](@ref), then the parts `prop_space` needs, and compose them:

```julia
Dynamics(y, d, τ = 1; prop_space = DataSpace(), reduce_delay = PCAReducer(),
         reduce_phase = nothing, transform = nothing, bound = nothing,
         prop_mode = JointMode(), correlate_prop = nothing, dt = 1,
         noise = ImprovedMLHGP(), init_params = NamedTuple(), kernel = Matern52Kernel(),
         jitter = 1e-9, max_jitter = 1e-3, optimizer = nothing, autodiff = nothing,
         iterations = 1_000, g_tol = nothing, show_trace = false)
```

- `prop_space::`[`PropSpace`](@ref): [`DataSpace`](@ref) gives a data propagator
  ([`DataDynamics`](@ref)/[`ExtendedDataDynamics`](@ref)); [`PhaseSpace`](@ref) gives a
  phase propagator and a decoder ([`PhaseDynamics`](@ref)).
- `d`, `τ`, `reduce_delay`, `reduce_phase`, `transform`, `bound` → `Embedding`.
  The other parts inherit `transform`, so `y` is raw data and the dynamics returns raw data.
- `prop_mode`, `dt` → the [`Propagator`](@ref).
- `correlate_prop`: which propagator outputs to couple, as `Propagator`'s `correlate`.
  The outputs are data rows under `DataSpace` and phase coordinates under `PhaseSpace`.
- `noise`, `init_params`, `kernel`, `jitter`, `max_jitter`, `optimizer`, `autodiff`, `iterations`,
  `g_tol`, `show_trace` → every GP fit (the propagator, and the decoder).

## Keywords in `prop_space`

The rows of `y` to forecast are `DataSpace(; propagate)` or `PhaseSpace(; decode)`. A
data propagator forecasts those rows. A phase propagator forecasts every phase
coordinate, and the decoder maps them to those rows. `DataSpace(; extend_phase)` and
`PhaseSpace(; correlate_dec)` configure the part only that space has. To give the
propagator and the decoder different GP settings, fit the parts separately and use
`Dynamics(emb, propagator, decoder)`.
"""
function Dynamics(
        y::_Target,
        d::_Delay,
        τ::_Delay = 1;
        prop_space::PropSpace = DataSpace(),
        reduce_delay = PCAReducer(),
        reduce_phase = nothing,
        transform = nothing,
        bound = nothing,
        prop_mode::PropMode = JointMode(),
        correlate_prop = nothing,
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
    emb = Embedding(y, d, τ; transform, bound, reduce_delay, reduce_phase)
    gp_kw = (; noise, init_params, kernel, jitter, max_jitter,
        optimizer, autodiff, iterations, g_tol,
        show_trace)
    return _fit_dynamics(prop_space, emb, y; prop_mode, correlate_prop, dt, gp_kw...)
end

function _fit_dynamics(sp::DataSpace, emb::Embedding, y; prop_mode, correlate_prop, kw...)
    propagator = Propagator(emb, y; prop_mode, propagate = sp.propagate,
        extend_phase = sp.extend_phase, correlate = correlate_prop, kw...)
    return Dynamics(emb, propagator)
end

function _fit_dynamics(
        sp::PhaseSpace, emb::Embedding, y; prop_mode, correlate_prop, dt, kw...)
    propagator = Propagator(emb; prop_mode, correlate = correlate_prop, dt, kw...)
    decoder = Decoder(emb, y; decode = sp.decode, correlate = sp.correlate_dec, kw...)
    return Dynamics(emb, propagator, decoder)
end
