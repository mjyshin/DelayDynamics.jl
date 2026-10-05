## Propagation-space spec ##

"""
    PropSpace

Trait supertype selecting which space the from-data [`Dynamics`](@ref) constructor
builds in: [`DataSpace`](@ref) (default) or [`PhaseSpace`](@ref).
"""
abstract type PropSpace end

"""
    DataSpace(; extend=nothing)

Selects `DataDynamics`/`ExtendedDataDynamics` construction from the unified
[`Dynamics`](@ref) from-data constructor.

`extend` requests [`ExtendedDataDynamics`](@ref): the propagator trains on
`vcat(standardized y, z)` instead of just `z`. It takes the values of
[`Propagator`](@ref)`(emb, y; extend)`: `nothing` (default), `true`, `false`, or rows. It
has no meaning under [`PhaseSpace`](@ref), so it lives here, not on `Dynamics(...)`.
"""
struct DataSpace <: PropSpace
    extend::Union{Nothing, Bool, Vector{Int}}
end
function DataSpace(; extend::Union{Nothing, Bool, _Rows} = nothing)
    DataSpace(extend isa _Rows ? (extend isa Int ? [extend] : collect(Int, extend)) :
              extend)
end

"""
    PhaseSpace(; corr=nothing)

Selects `PhaseDynamics` construction from the unified [`Dynamics`](@ref) from-data
constructor.

`corr` here couples the **phase propagator's** outputs (phase coordinates), with the
values of [`Propagator`](@ref)'s `corr`. The top-level `corr` on
`Dynamics`/`PhaseDynamics` couples the **decoder's** outputs (data rows) instead. The two
are separate GP fits in spaces of different size, so they take separate values.
"""
struct PhaseSpace{C} <: PropSpace
    corr::C
end
PhaseSpace(; corr = nothing) = PhaseSpace(corr)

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

Every `Dynamics` runs in transformed units `u` (see [`Embedding`](@ref)'s `transform`).
Its constructor checks that the embedding and the propagator (or decoder) share one fitted
transform, stores both without it, and keeps it in `transform`.
Raw data enter at `DynamicalSystem`/`DiscreteProblem` (`y0`, `yt`) and leave at solutions
and `current_state`.

!!! warning
    `dyn.embedding`, `dyn.propagator` and `dyn.decoder` work in `u`, not raw units. Call
    `predict`, or build a new `Dynamics`, with the original `Embedding`.
"""
struct DataDynamics{F <: AbstractFloat, Di, P, Do, K} <:
       AbstractDataDynamics{F, Di, P, Do, K}
    embedding::Embedding{F, Di, P}
    propagator::AbstractDataPropagator{F, P, Do, K}
    transform::Union{NoStage, RowTransform{F}}

    function DataDynamics(
            embedding::Embedding{F, Di, P},
            propagator::AbstractDataPropagator{F, P, Do, K}
    ) where {F, Di, P, Do, K}
        Di ≥ Do ||
            throw(ArgumentError("indim(embedding.encoder)=$Di must be ≥ propagator output Do=$Do"))
        all(propagator.vars_prop .≤ Di) ||
            throw(ArgumentError("propagator vars_prop exceed indim(embedding.encoder)=$Di"))
        tr = _shared_transf(embedding, propagator, "propagator")
        return new{F, Di, P, Do, K}(
            _untransformed(embedding), _untransformed(propagator), tr)
    end
end

"""
    ExtendedDataDynamics{F, Di, P, Do, K}

Data dynamics where the propagator's input is the concatenation of
standardized raw data and the phase coordinates: size `Pe =
length(vars_extend) + P`. `vars_extend` is always non-empty — the subset of
`1:Di` original variables the propagator was fit to prepend (see
[`_vars_extend`](@ref)).

The propagator's own fitted z-score builds the standardized-data half
(`_apply_input_transform!`/`_input_std`) from the transformed data `u`; the embedding's
encoder only produces the phase (`Z`) half.

Build a compatible propagator with `Propagator(z, y; extend=true)` or
the `Propagator(emb, y; extend=true)` wrapper — the latter can return
a plain propagator instead, if `emb`'s encoder reduced nothing, in which
case `Dynamics(emb, propagator)` builds a `DataDynamics`, not this type.
"""
struct ExtendedDataDynamics{F <: AbstractFloat, Di, P, Do, K} <:
       AbstractDataDynamics{F, Di, P, Do, K}
    embedding::Embedding{F, Di, P}
    propagator::AbstractDataPropagator{F, Pe, Do, K} where {Pe}
    transform::Union{NoStage, RowTransform{F}}

    function ExtendedDataDynamics(
            embedding::Embedding{F, Di, P},
            propagator::AbstractDataPropagator{F, Pe, Do, K}
    ) where {F, Di, P, Pe, Do, K}
        vars_extend = _vars_extend(propagator)
        isnothing(vars_extend) && throw(ArgumentError(
            "ExtendedDataDynamics requires an ExtendedData*Propagator/" *
            "JointExtendedDataPropagator (optionally TransformedDataPropagator-wrapped); " *
            "got $(typeof(propagator))"
        ))
        Pe == length(vars_extend) + P || throw(
            DimensionMismatch(
            "propagator phase dim Pe=$Pe must equal length(vars_extend) + outdim = " *
            "$(length(vars_extend) + P)"
        )
        )
        all(vars_extend .≤ Di) ||
            throw(ArgumentError("propagator vars_extend exceed indim(embedding.encoder)=$Di"))
        Do ≤ Di ||
            throw(ArgumentError("propagator output Do=$Do must be ≤ indim(embedding.encoder)=$Di"))
        all(propagator.vars_prop .≤ Di) ||
            throw(ArgumentError("propagator vars_prop exceed indim(embedding.encoder)=$Di"))
        tr = _shared_transf(embedding, propagator, "propagator")
        return new{F, Di, P, Do, K}(
            _untransformed(embedding), _untransformed(propagator), tr)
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

    function PhaseDynamics(
            embedding::Embedding{F, Di, P},
            propagator::AbstractPhasePropagator{F, P, K},
            decoder::AbstractDecoder{F, P, D}
    ) where {F, Di, P, D, K}
        all(decoder.vars_decode .≤ Di) ||
            throw(ArgumentError("decoder vars_decode exceed indim(embedding.encoder)=$Di"))
        tr = _shared_transf(embedding, decoder, "decoder")
        return new{F, Di, P, D, K}(
            _untransformed(embedding), propagator, _untransformed(decoder), tr)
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

_untransformed(emb::Embedding) = Embedding(_untransformed(emb.encoder), emb.z)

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

## From-data convenience constructors ##

"""
    DataDynamics(y, d, τ=1; delay=1:dimension(y), reduce_delay=PCAReducer(),
                 reduce_phase=nothing, prop_mode=JointMode(), prop=nothing, corr=nothing,
                 extend=nothing, transform=nothing, bound=nothing, Δt=1, noise=ImprovedMLHGP(), θ_init=NamedTuple(),
                 kernel=Matern52Kernel(), δ=1e-9, δ_max=1e-3, optimizer=nothing, backend=nothing,
                 iterations=1_000, g_tol=nothing, show_trace=false)

One-shot constructor: fits an [`Embedding`](@ref), trains a data [`Propagator`](@ref),
and composes them into an [`ExtendedDataDynamics`](@ref), or a [`DataDynamics`](@ref) if
`extend=false` or the encoder reduced nothing. See [`Propagator`](@ref) for the `extend`
values.

Every keyword passes through directly to the call it feeds:
- `delay`, `reduce_delay`, `reduce_phase` →
  `Embedding(y, d, τ; ...)` — see [`_fit_embedding`](@ref) for their semantics.
- `prop_mode`, `prop`, `corr`, `extend`, `Δt`, `noise`, `θ_init`,
  `kernel`, `δ`, `δ_max`, `optimizer`, `backend`, `iterations`, `g_tol`, `show_trace` →
  `Propagator(emb, y; ...)`.

`transform`, `bound` → `Embedding(y, d, τ; ...)`; the propagator inherits them, so
`y` is raw data and the dynamics returns raw data.
"""
function DataDynamics(
        y::_Target,
        d::Union{Int, AbstractVector{Int}},
        τ::Union{Int, AbstractVector{Int}} = 1;
        delay::Union{Nothing, Int, AbstractVector{Int}} = 1:dimension(y),
        reduce_delay = PCAReducer(),
        reduce_phase = nothing,
        prop_mode::PropMode = JointMode(),
        prop::Union{Nothing, _Rows} = nothing,
        corr = nothing,
        extend::Union{Nothing, Bool, _Rows} = nothing,
        transform = nothing,
        bound = nothing,
        Δt::Union{Int, AbstractVector{Int}} = 1,
        noise::NoiseModel = ImprovedMLHGP(),
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = Matern52Kernel(),
        δ::Real = 1.0e-9,
        δ_max::Real = 1.0e-3,
        optimizer = nothing,
        backend = nothing,
        iterations::Int = 1_000,
        g_tol::Union{Nothing, Real} = nothing,
        show_trace::Bool = false
)
    emb = Embedding(
        y, d, τ; delay, transform, bound, reduce_delay, reduce_phase)
    propagator = Propagator(emb, y; prop_mode, prop, corr, extend,
        Δt, noise, θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace)
    return Dynamics(emb, propagator)
end

"""
    PhaseDynamics(y, d, τ=1; delay=1:dimension(y), reduce_delay=PCAReducer(),
                  reduce_phase=nothing, prop_mode=JointMode(),
                  prop_space=PhaseSpace(), decode=nothing, corr=nothing, transform=nothing, bound=nothing, Δt=1, noise=ImprovedMLHGP(), θ_init=NamedTuple(),
                  kernel=Matern52Kernel(), δ=1e-9, δ_max=1e-3, optimizer=nothing, backend=nothing,
                  iterations=1_000, g_tol=nothing, show_trace=false)

One-shot constructor: fits an [`Embedding`](@ref), trains a phase [`Propagator`](@ref)
and a [`Decoder`](@ref), and composes them into a [`PhaseDynamics`](@ref).

- `delay`, `reduce_delay`, `reduce_phase` →
  `Embedding(y, d, τ; ...)` — see [`_fit_embedding`](@ref) and
  [`DataDynamics`](@ref) for their semantics.
- `prop_mode` → `Propagator(emb; ...)` (the phase propagator; it has no `y` target).
- `decode` → `Decoder(emb, y; decode, ...)`: the data rows the decoder reads out. The
  phase `Propagator` always propagates the complete phase vector.
- `corr` couples the **decoder's** outputs (data rows). Pass
  `prop_space=PhaseSpace(; corr)` to couple the phase propagator's outputs instead — see
  [`PhaseSpace`](@ref).
- `Δt`, `noise`, `θ_init`, `kernel`, `δ`, `δ_max`, `optimizer`, `backend`,
  `iterations`, `g_tol`, `show_trace` feed both `Propagator(emb; ...)` and
  `Decoder(emb, y; ...)` identically (`Δt` only actually affects the
  propagator, since `Decoder` has no `Δt`). Build
  `Embedding`/`Propagator`/`Decoder` separately if these need to differ
  between the two fits.

`transform`, `bound` → `Embedding(y, d, τ; ...)`; the decoder inherits them, as in
[`DataDynamics`](@ref).
"""
function PhaseDynamics(
        y::_Target,
        d::Union{Int, AbstractVector{Int}},
        τ::Union{Int, AbstractVector{Int}} = 1;
        delay::Union{Nothing, Int, AbstractVector{Int}} = 1:dimension(y),
        reduce_delay = PCAReducer(),
        reduce_phase = nothing,
        prop_mode::PropMode = JointMode(),
        prop_space::PhaseSpace = PhaseSpace(),
        decode::Union{Nothing, _Rows} = nothing,
        corr = nothing,
        transform = nothing,
        bound = nothing,
        Δt::Union{Int, AbstractVector{Int}} = 1,
        noise::NoiseModel = ImprovedMLHGP(),
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = Matern52Kernel(),
        δ::Real = 1.0e-9,
        δ_max::Real = 1.0e-3,
        optimizer = nothing,
        backend = nothing,
        iterations::Int = 1_000,
        g_tol::Union{Nothing, Real} = nothing,
        show_trace::Bool = false
)
    emb = Embedding(
        y, d, τ; delay, transform, bound, reduce_delay, reduce_phase)
    propagator = Propagator(emb; prop_mode, corr = prop_space.corr,
        Δt, noise, θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace)
    decoder = Decoder(emb, y; decode, corr, noise, θ_init, kernel, δ, δ_max,
        optimizer, backend, iterations, g_tol, show_trace)
    return Dynamics(emb, propagator, decoder)
end

"""
    Dynamics(y, d, τ=1; prop_space=DataSpace(), delay=1:dimension(y), reduce_delay=PCAReducer(),
             reduce_phase=nothing, prop_mode=JointMode(), prop=nothing, corr=nothing,
             transform=nothing, bound=nothing, Δt=1, noise=ImprovedMLHGP(), θ_init=NamedTuple(),
             kernel=Matern52Kernel(), δ=1e-9, δ_max=1e-3, optimizer=nothing, backend=nothing,
             iterations=1_000, g_tol=nothing, show_trace=false)

Unified from-data constructor. `prop_space=DataSpace()` (default) dispatches
to [`DataDynamics`](@ref); `prop_space=PhaseSpace()` dispatches to
[`PhaseDynamics`](@ref). Every other keyword is shared verbatim across both
— see those two docstrings.

`prop` is the data rows to forecast. Under `DataSpace()` the propagator forecasts them;
under `PhaseSpace()` the propagator forecasts every phase coordinate, and `prop` is passed
to `PhaseDynamics` as `decode`. `extend` and the phase propagator's `corr` have no
top-level keyword here: they have meaning in one space only, so they live on
[`DataSpace`](@ref)/[`PhaseSpace`](@ref).
"""
function Dynamics(
        y::_Target,
        d::Union{Int, AbstractVector{Int}},
        τ::Union{Int, AbstractVector{Int}} = 1;
        prop_space::PropSpace = DataSpace(),
        delay::Union{Nothing, Int, AbstractVector{Int}} = 1:dimension(y),
        reduce_delay = PCAReducer(),
        reduce_phase = nothing,
        prop_mode::PropMode = JointMode(),
        prop::Union{Nothing, _Rows} = nothing,
        corr = nothing,
        transform = nothing,
        bound = nothing,
        Δt::Union{Int, AbstractVector{Int}} = 1,
        noise::NoiseModel = ImprovedMLHGP(),
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = Matern52Kernel(),
        δ::Real = 1.0e-9,
        δ_max::Real = 1.0e-3,
        optimizer = nothing,
        backend = nothing,
        iterations::Int = 1_000,
        g_tol::Union{Nothing, Real} = nothing,
        show_trace::Bool = false
)
    if prop_space isa DataSpace
        return DataDynamics(y, d, τ; delay, reduce_delay, reduce_phase,
            prop_mode, extend = prop_space.extend, prop, corr, transform, bound, Δt,
            noise, θ_init, kernel, δ, δ_max, optimizer, backend,
            iterations, g_tol, show_trace)
    else
        return PhaseDynamics(y, d, τ; delay, reduce_delay, reduce_phase,
            prop_mode, prop_space = prop_space::PhaseSpace, decode = prop, corr,
            transform, bound, Δt, noise, θ_init, kernel, δ, δ_max, optimizer, backend,
            iterations, g_tol, show_trace)
    end
end
