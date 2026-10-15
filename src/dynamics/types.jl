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

Build a data-space [`Dynamics`](@ref) from the from-data `Dynamics` constructor. Both keywords pass to the data [`Propagator`](@ref):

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

Build a phase-space [`Dynamics`](@ref) from the from-data `Dynamics` constructor. Both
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
            length(_vars_decoded(dyn.decoder))
    return (indim(enc), outdim(enc), n_out, length(_dt(dyn.propagator)))
end
Base.size(dyn::Dynamics, i::Int) = size(dyn)[i]

function _check_parts(embedding::Embedding, propagator, ::Nothing)
    enc = embedding.encoder
    _output(propagator) isa DataOutput || throw(ArgumentError(
        "a phase propagator needs a decoder: use Dynamics(embedding, propagator, decoder)"))
    vars_extended = something(_vars_extended(propagator), Int[])
    rows = union(_vars_propagated(propagator), vars_extended)
    all(rows .≤ indim(enc)) || throw(ArgumentError(
        "the propagator's rows $rows exceed indim(embedding.encoder) = $(indim(enc))"))
    indim(propagator) == length(vars_extended) + outdim(enc) || throw(DimensionMismatch(
        "the propagator reads $(indim(propagator)) input rows, but the embedding gives " *
        "$(length(vars_extended)) extended rows + $(outdim(enc)) phase coordinates"))
    _check_not_seasonal(embedding, _vars_propagated(propagator), "propagated rows")
    _check_not_seasonal(embedding, vars_extended, "extended rows")
    _check_shared_transf(embedding, propagator, "propagator")
    return nothing
end

function _check_parts(embedding::Embedding, propagator, decoder::AbstractDecoder)
    enc = embedding.encoder
    _output(propagator) isa PhaseOutput || throw(ArgumentError(
        "a data propagator takes no decoder: use Dynamics(embedding, propagator)"))
    _input(propagator) isa PhaseInput || throw(ArgumentError(
        "a phase propagator with extend_phase is not supported in a Dynamics yet"))
    indim(propagator) == outdim(enc) || throw(DimensionMismatch(
        "the propagator reads $(indim(propagator)) phase coordinates, but the embedding " *
        "gives $(outdim(enc))"))
    all(_vars_decoded(decoder) .≤ indim(enc)) || throw(ArgumentError(
        "decoder vars_decoded exceed indim(embedding.encoder) = $(indim(enc))"))
    _check_not_seasonal(embedding, _vars_decoded(decoder), "decoded rows")
    clock = intersect(_vars_propagated(propagator), _clock_phase_coords(enc))
    isempty(clock) || throw(ArgumentError(
        "the phase propagator models the Seasonal clock coordinate(s) $clock of the " *
        "embedding; refit with `Propagator(emb)`, which leaves them out"))
    _check_shared_transf(embedding, decoder, "decoder")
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

- `prop_space::`[`PropSpace`](@ref): [`DataSpace`](@ref) gives a data propagator;
  [`PhaseSpace`](@ref) gives a phase propagator and a decoder.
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
