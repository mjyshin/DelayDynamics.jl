## Propagation-space spec ##

"""
    PropSpace

Trait supertype selecting which space the from-data [`Dynamics`](@ref) constructor
builds in: [`DataSpace`](@ref) (default) or [`PhaseSpace`](@ref).
"""
abstract type PropSpace end

"""
    DataSpace(; extend_phase=false)

Selects `DataDynamics`/`ExtendedDataDynamics` construction from the unified
[`Dynamics`](@ref) from-data constructor. `extend_phase=true` requests
[`ExtendedDataDynamics`](@ref) (a propagator trained on `vcat(standardized y, z)`
instead of just `z`) — meaningless under [`PhaseSpace`](@ref) (a phase propagator has no
`y` target to extend with), so it lives here as a field rather than as a top-level
`Dynamics(...)` keyword that would be silently ignored for the other space.
"""
struct DataSpace <: PropSpace
    extend_phase::Bool
end
DataSpace(; extend_phase::Bool = false) = DataSpace(extend_phase)

"""
    PhaseSpace(; corr=nothing, vars_corr=nothing)

Selects `PhaseDynamics` construction from the unified [`Dynamics`](@ref) from-data
constructor. `corr`/`vars_corr` here configure the **phase propagator's own**
(phase-space, dimension `P`) correlation structure — independent of the top-level
`corr`/`vars_corr` keywords on `Dynamics`/`PhaseDynamics`, which configure the
**decoder's** (ambient-space, dimension `Di`) correlation structure instead. A phase
propagator and a decoder are two separately-fit GP components living in different-sized
spaces, so a single shared `vars_corr` value would be nonsensical between them; passing
`corr`/`vars_corr` to `PhaseSpace(...)` vs. to `Dynamics(...)`/`PhaseDynamics(...)`
directly disambiguates which one you mean, with no new keyword names needed. This
mirrors how [`DataSpace`](@ref)`(; extend_phase)` already carries propagator-specific
configuration as a field rather than a top-level keyword.
"""
struct PhaseSpace <: PropSpace
    corr::Union{Nothing, Bool, MultiOutput}
    vars_corr::Union{Nothing, AbstractVector{Int}}
end
function PhaseSpace(;
        corr::Union{Nothing, Bool, MultiOutput} = nothing,
        vars_corr::Union{Nothing, AbstractVector{Int}} = nothing
)
    PhaseSpace(corr, vars_corr)
end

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

Accepts either a [`DataPropagator`](@ref) or a [`JointDataPropagator`](@ref).
"""
struct DataDynamics{F <: AbstractFloat, Di, P, Do, K} <:
       AbstractDataDynamics{F, Di, P, Do, K}
    embedding::Embedding{F, Di, P}
    propagator::AbstractDataPropagator{F, P, Do, K}

    function DataDynamics(
            embedding::Embedding{F, Di, P},
            propagator::AbstractDataPropagator{F, P, Do, K}
    ) where {F, Di, P, Do, K}
        Di ≥ Do ||
            throw(ArgumentError("indim(embedding.encoder)=$Di must be ≥ propagator output Do=$Do"))
        all(propagator.vars .≤ Di) ||
            throw(ArgumentError("propagator vars exceed indim(embedding.encoder)=$Di"))
        return new{F, Di, P, Do, K}(embedding, propagator)
    end
end

"""
    ExtendedDataDynamics{F, Di, P, Do, K}

Data dynamics where the propagator's input is the *concatenation* of standardized raw data
and the phase coordinates (size `Pe = length(vars_extend) + P`, where `vars_extend`,
always non-empty, is the subset of `1:Di` original variables the propagator was fit to
prepend — see [`_vars_extend`](@ref)). The standardized-data half is built by the
*propagator's own* fitted transform (see `_apply_input_transform!`/`_input_std` on the
`ExtendedData*Propagator`), not by the embedding's encoder — the encoder here is used only
for its normal job, producing the phase (`Z`) half. When the propagator was also fit with
`asinh=true`, that half is `asinh`-warped too (`_input_asinh`), from the same fit used to
warp the regression target. Use `Propagator(z, y; extend_phase=true)` (or the
`Propagator(emb, y; extend_phase=true)` convenience wrapper) to build the compatible
propagator; the latter can itself return a plain (non-extended) propagator instead when
`emb`'s encoder reduced nothing, in which case `Dynamics(emb, propagator)` naturally
builds a `DataDynamics`, not this type.
"""
struct ExtendedDataDynamics{F <: AbstractFloat, Di, P, Do, K} <:
       AbstractDataDynamics{F, Di, P, Do, K}
    embedding::Embedding{F, Di, P}
    propagator::AbstractDataPropagator{F, Pe, Do, K} where {Pe}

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
        all(propagator.vars .≤ Di) ||
            throw(ArgumentError("propagator vars exceed indim(embedding.encoder)=$Di"))
        return new{F, Di, P, Do, K}(embedding, propagator)
    end
end

## Phase dynamics ##

"""
    PhaseDynamics{F, Di, P, D, K}

Phase-space dynamics: a phase propagator that advances the phase coordinates, plus a
decoder that maps phase back to (a subset of) the data variables. Also carries the full
[`Embedding`](@ref) (`Di = indim(encoder)`) so new ambient data can always be encoded into
a phase point, and so each step can optionally be *filtered* — decoded then re-encoded
before being committed — instead of the propagator's raw output being kept directly:

    z(t) --[phase propagator]--> z'(t+1) --[decoder]--> y(t+1) --[encoder]--> z(t+1)

Whether a given rollout uses this filtered recursion or the plain, fully decoupled one
(`z'(t+1)` committed directly; decoding is a non-feedback side-computation purely for
reporting `y`) is chosen per-[`DynamicalSystem`](@ref)/[`DiscreteProblem`](@ref) via the
`filter_phase` keyword — see their docstrings. The two strategies need different
per-trajectory state (a real ambient-data window `Y_buf` for filtered vs. a single `y_last`
vector for unfiltered), so the choice is fixed when that state is built, not deferred to
solve time the way `aggregator` is.
"""
struct PhaseDynamics{F <: AbstractFloat, Di, P, D, K} <: Dynamics{F, P, K}
    embedding::Embedding{F, Di, P}
    propagator::AbstractPhasePropagator{F, P, K}
    decoder::AbstractDecoder{F, P, D}

    function PhaseDynamics(
            embedding::Embedding{F, Di, P},
            propagator::AbstractPhasePropagator{F, P, K},
            decoder::AbstractDecoder{F, P, D}
    ) where {F, Di, P, D, K}
        all(decoder.vars .≤ Di) ||
            throw(ArgumentError("decoder vars exceed indim(embedding.encoder)=$Di"))
        return new{F, Di, P, D, K}(embedding, propagator, decoder)
    end
end

Base.size(::PhaseDynamics{F, Di, P, D, K}) where {F, Di, P, D, K} = (Di, P, D, K)

"""
    _NonExtendedDynamics{F, Di, P, Do, K}

Private dispatch [`Union`](@ref) of [`DataDynamics`](@ref) and [`PhaseDynamics`](@ref) —
the two `Dynamics` subtypes whose `build_initial_state` builds a plain, non-extended
`(Y_buf, Z_buf)` `ComponentArray` pair directly from the embedding's encoder.
[`ExtendedDataDynamics`](@ref) is excluded because its version additionally concatenates
the propagator's own standardized-input half into `Z_buf` and must stay a separate method.
"""
const _NonExtendedDynamics{F, Di, P, Do, K} = Union{
    DataDynamics{F, Di, P, Do, K}, PhaseDynamics{F, Di, P, Do, K}}

## Dynamics constructors ##

"""
    Dynamics(embedding::Embedding, propagator) -> DataDynamics or ExtendedDataDynamics
    Dynamics(embedding::Embedding, propagator, decoder::AbstractDecoder) -> PhaseDynamics

Dispatch to [`DataDynamics`](@ref)/[`ExtendedDataDynamics`](@ref) (2-arg form, data
propagator) or [`PhaseDynamics`](@ref) (3-arg form, phase propagator + decoder).
`embedding` comes first in every form — every `Dynamics` type is built *from* an
[`Embedding`](@ref), mirroring how `Propagator`/`Decoder` are themselves already fit from
one (`Propagator(emb; ...)`, `Decoder(emb, y; ...)`).

Pass an [`ExtendedDataPropagator`](@ref) or [`JointExtendedDataPropagator`](@ref)
as `propagator` to obtain `ExtendedDataDynamics`; any other
`AbstractDataPropagator` gives `DataDynamics`.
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

# `TransformedDataPropagator` (from `Propagator(...; asinh=true)`) is generic over its
# inner propagator, so it can't be dispatched on like the three concrete Extended* types
# above — check the wrapped propagator instead.
function Dynamics(embedding::Embedding, propagator::TransformedDataPropagator)
    propagator.prop isa Union{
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
    DataDynamics(y, d, τ=1; delay=1:dimension(y), reducer_delay=PCAReducer(), vars_delay=nothing,
                 reducer_phase=nothing, vars_phase=nothing, prop_mode=JointMode(),
                 extend_phase=false, vars=nothing, corr=nothing, vars_corr=nothing,
                 asinh=false, Δt=1, noise=ImprovedMLHGP(), θ_init=NamedTuple(),
                 kernel=Matern52Kernel(), δ=1e-9, δ_max=1e-3, optimizer=nothing, backend=nothing,
                 iterations=1_000, g_tol=1e-6, show_trace=false)

One-shot constructor: fits an [`Embedding`](@ref), trains a data [`Propagator`](@ref), and
composes them into a [`DataDynamics`](@ref) (or [`ExtendedDataDynamics`](@ref) when
`extend_phase=true`).

Every keyword is a direct pass-through, under its own name/type/default, to the
underlying call it feeds:
- `delay`, `reducer_delay`, `vars_delay`, `reducer_phase`, `vars_phase` →
  `Embedding(y, d, τ; ...)`.
- `prop_mode`, `extend_phase`, `vars`, `corr`, `vars_corr`, `Δt`, `noise`, `θ_init`,
  `kernel`, `δ`, `δ_max`, `optimizer`, `backend`, `iterations`, `g_tol`, `show_trace` →
  `Propagator(emb, y; ...)`.

`Embedding` and `Propagator` share only one keyword name, `asinh` — exactly like `kernel`
or `noise` are already shared verbatim between `Propagator` and `Decoder`, `asinh::Bool=
false` is one flat value forwarded identically to both `Embedding(y, d, τ; asinh, ...)`
and `Propagator(emb, y; asinh, ...)`. They remain two independently-fitted objects that
merely default to the same literal. If you need the encoder's and propagator's `asinh` to
diverge, fit `Embedding` and `Propagator` separately by hand (same as you would for
divergent `kernel`/`noise` choices).

`delay`'s default mirrors [`_fit_embedding`](@ref)'s: `1:dimension(y)`, i.e. "delay-embed
every row". Pass `nothing` (or an empty vector) to skip delay embedding entirely — a real,
distinct choice, not "use the default". `vars_delay`/`vars_phase` likewise mirror
`_fit_embedding`'s defaults — `nothing` reduces every `delay`-embedded/every original
variable respectively (today's all-or-nothing behavior); see its docstring for the
subset-selection semantics.
"""
function DataDynamics(
        y::_Target,
        d::Int,
        τ::Int = 1;
        delay::Union{Nothing, Int, AbstractVector{Int}} = 1:dimension(y),
        reducer_delay::Union{Nothing, Reducer} = PCAReducer(),
        vars_delay::Union{Nothing, Int, AbstractVector{Int}} = nothing,
        reducer_phase::Union{Nothing, Reducer, AbstractVector} = nothing,
        vars_phase::Union{Nothing, Int, AbstractVector} = nothing,
        prop_mode::PropMode = JointMode(),
        extend_phase::Bool = false,
        vars::Union{Int, AbstractVector{Int}, Nothing} = nothing,
        corr::Union{Nothing, Bool, MultiOutput} = nothing,
        vars_corr::Union{Nothing, AbstractVector{Int}} = nothing,
        asinh::Bool = false,
        Δt::Union{Int, AbstractVector{Int}} = 1,
        noise::NoiseModel = ImprovedMLHGP(),
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = Matern52Kernel(),
        δ::Real = 1.0e-9,
        δ_max::Real = 1.0e-3,
        optimizer = nothing,
        backend = nothing,
        iterations::Int = 1_000,
        g_tol::Real = 1.0e-6,
        show_trace::Bool = false
)
    emb = Embedding(y, d, τ; delay, asinh, reducer_delay, vars_delay, reducer_phase, vars_phase)
    prop = Propagator(emb, y; prop_mode, extend_phase, vars, corr, vars_corr, asinh,
        Δt, noise, θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace)
    return Dynamics(emb, prop)
end

"""
    PhaseDynamics(y, d, τ=1; delay=1:dimension(y), reducer_delay=PCAReducer(), vars_delay=nothing,
                  reducer_phase=nothing, vars_phase=nothing, prop_mode=JointMode(),
                  prop_space=PhaseSpace(), vars=nothing, corr=nothing,
                  vars_corr=nothing, asinh=false, Δt=1, noise=ImprovedMLHGP(), θ_init=NamedTuple(),
                  kernel=Matern52Kernel(), δ=1e-9, δ_max=1e-3, optimizer=nothing, backend=nothing,
                  iterations=1_000, g_tol=1e-6, show_trace=false)

One-shot constructor: fits an [`Embedding`](@ref), trains a phase [`Propagator`](@ref) and
a [`Decoder`](@ref), and composes them into a [`PhaseDynamics`](@ref).

- `delay`, `reducer_delay`, `vars_delay`, `reducer_phase`, `vars_phase` →
  `Embedding(y, d, τ; ...)`.
- `prop_mode` → `Propagator(emb; ...)` (the phase propagator; it has no `y` target).
- `vars` → `Decoder(emb, y; vars, ...)` — which ambient data indices the decoder reads
  out (the phase `Propagator` has no analogous notion of `vars`; it always propagates the
  complete phase vector).
- `corr`, `vars_corr` configure the **decoder's** (ambient-space) correlation structure,
  matching `DataDynamics`'s convention; pass `prop_space=PhaseSpace(; corr, vars_corr)` to
  configure the **phase propagator's own** (phase-space) correlation structure instead —
  see [`PhaseSpace`](@ref)'s docstring for why these must be kept separate.
- `Δt`, `noise`, `θ_init`, `kernel`, `δ`, `δ_max`, `optimizer`, `backend`, `iterations`,
  `g_tol`, `show_trace` feed **both** `Propagator(emb; ...)` and `Decoder(emb, y; ...)`
  identically — one top-level value drives both fits (`Δt` is only actually consumed by
  the propagator, since `Decoder` has no `Δt` keyword). If you need these to diverge
  between the propagator and decoder fits, build `Embedding`/`Propagator`/`Decoder`
  separately instead of using this one-shot convenience.

`asinh::Bool=false` is shared, verbatim, between `Embedding` and `Decoder` — see
[`DataDynamics`](@ref)'s docstring for the full rationale (same "shared like `kernel`/
`noise`" relationship, not a mirrored/derived default).

`delay`'s default mirrors [`_fit_embedding`](@ref)'s, as in [`DataDynamics`](@ref).
`vars_delay`/`vars_phase` likewise mirror `_fit_embedding`'s defaults — see
[`DataDynamics`](@ref)'s docstring.
"""
function PhaseDynamics(
        y::_Target,
        d::Int,
        τ::Int = 1;
        delay::Union{Nothing, Int, AbstractVector{Int}} = 1:dimension(y),
        reducer_delay::Union{Nothing, Reducer} = PCAReducer(),
        vars_delay::Union{Nothing, Int, AbstractVector{Int}} = nothing,
        reducer_phase::Union{Nothing, Reducer, AbstractVector} = nothing,
        vars_phase::Union{Nothing, Int, AbstractVector} = nothing,
        prop_mode::PropMode = JointMode(),
        prop_space::PhaseSpace = PhaseSpace(),
        vars::Union{AbstractVector{Int}, Nothing} = nothing,
        corr::Union{Nothing, Bool, MultiOutput} = nothing,
        vars_corr::Union{Nothing, AbstractVector{Int}} = nothing,
        asinh::Bool = false,
        Δt::Union{Int, AbstractVector{Int}} = 1,
        noise::NoiseModel = ImprovedMLHGP(),
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = Matern52Kernel(),
        δ::Real = 1.0e-9,
        δ_max::Real = 1.0e-3,
        optimizer = nothing,
        backend = nothing,
        iterations::Int = 1_000,
        g_tol::Real = 1.0e-6,
        show_trace::Bool = false
)
    emb = Embedding(y, d, τ; delay, asinh, reducer_delay, vars_delay, reducer_phase, vars_phase)
    prop = Propagator(emb; prop_mode, corr = prop_space.corr, vars_corr = prop_space.vars_corr,
        Δt, noise, θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace)
    dec = Decoder(emb, y; vars, noise, corr, vars_corr, asinh, θ_init, kernel, δ, δ_max,
        optimizer, backend, iterations, g_tol, show_trace)
    return Dynamics(emb, prop, dec)
end

"""
    Dynamics(y, d, τ=1; prop_space=DataSpace(), delay=1:dimension(y), reducer_delay=PCAReducer(),
             vars_delay=nothing, reducer_phase=nothing, vars_phase=nothing,
             prop_mode=JointMode(), vars=nothing, corr=nothing,
             vars_corr=nothing, asinh=false, Δt=1, noise=ImprovedMLHGP(), θ_init=NamedTuple(),
             kernel=Matern52Kernel(), δ=1e-9, δ_max=1e-3, optimizer=nothing, backend=nothing,
             iterations=1_000, g_tol=1e-6, show_trace=false)

Unified from-data constructor. `prop_space=DataSpace()` (default) dispatches to
[`DataDynamics`](@ref); `prop_space=PhaseSpace()` dispatches to [`PhaseDynamics`](@ref).
Every other keyword is shared verbatim across both — see those two docstrings for what
each one does. Caveats from flattening both branches into one signature:

- `extend_phase` has no top-level keyword here: request it via
  `prop_space=DataSpace(; extend_phase=true)` — it's meaningless under `PhaseSpace()` (no
  "extended" phase propagator exists, since a phase propagator has no `y` target to
  extend with in the first place), so it lives on [`DataSpace`](@ref) instead of being a
  keyword that would be silently ignored for the other space.
- Symmetrically, the phase propagator's own correlation structure has no top-level
  keyword here either: request it via `prop_space=PhaseSpace(; corr=..., vars_corr=...)`.
  The top-level `corr`/`vars_corr` keywords always mean "ambient/output-space
  correlation" — the propagator's for `DataSpace()`, the decoder's for `PhaseSpace()` —
  matching `DataDynamics`'s existing convention in both branches.
- `vars` means different things in each branch: under `DataSpace()` it is `Propagator`'s
  "which output data vars to predict"; under `PhaseSpace()` it is forwarded *only* to
  `Decoder` — "which ambient data indices to read out" — the phase propagator always
  propagates every phase coordinate regardless of `vars`. The two never coexist (only one
  branch runs per call), so one keyword name is unambiguous in practice, but their
  declared *types* differ (`Propagator` accepts a bare `Int`, `Decoder` does not); this
  method's `vars` keyword is typed to the broader `Union{Int, AbstractVector{Int},
  Nothing}` to admit both, so passing a bare `Int` together with `prop_space=
  PhaseSpace()` raises a `MethodError` from `PhaseDynamics`'s narrower-typed `vars`
  keyword rather than doing something silent.
"""
function Dynamics(
        y::_Target,
        d::Int,
        τ::Int = 1;
        prop_space::PropSpace = DataSpace(),
        delay::Union{Nothing, Int, AbstractVector{Int}} = 1:dimension(y),
        reducer_delay::Union{Nothing, Reducer} = PCAReducer(),
        vars_delay::Union{Nothing, Int, AbstractVector{Int}} = nothing,
        reducer_phase::Union{Nothing, Reducer, AbstractVector} = nothing,
        vars_phase::Union{Nothing, Int, AbstractVector} = nothing,
        prop_mode::PropMode = JointMode(),
        vars::Union{Int, AbstractVector{Int}, Nothing} = nothing,
        corr::Union{Nothing, Bool, MultiOutput} = nothing,
        vars_corr::Union{Nothing, AbstractVector{Int}} = nothing,
        asinh::Bool = false,
        Δt::Union{Int, AbstractVector{Int}} = 1,
        noise::NoiseModel = ImprovedMLHGP(),
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = Matern52Kernel(),
        δ::Real = 1.0e-9,
        δ_max::Real = 1.0e-3,
        optimizer = nothing,
        backend = nothing,
        iterations::Int = 1_000,
        g_tol::Real = 1.0e-6,
        show_trace::Bool = false
)
    if prop_space isa DataSpace
        return DataDynamics(y, d, τ; delay, reducer_delay, vars_delay, reducer_phase,
            vars_phase, prop_mode, extend_phase = prop_space.extend_phase, vars, corr,
            vars_corr, asinh, Δt, noise, θ_init, kernel, δ, δ_max, optimizer, backend,
            iterations, g_tol, show_trace)
    else
        return PhaseDynamics(y, d, τ; delay, reducer_delay, vars_delay, reducer_phase,
            vars_phase, prop_mode, prop_space = prop_space::PhaseSpace, vars, corr,
            vars_corr, asinh, Δt, noise, θ_init, kernel, δ, δ_max, optimizer, backend,
            iterations, g_tol, show_trace)
    end
end
