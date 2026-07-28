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
[`Dynamics`](@ref) from-data constructor.

`extend_phase=true` requests [`ExtendedDataDynamics`](@ref). This trains the
propagator on `vcat(standardized y, z)` instead of just `z`. This option has no
meaning under [`PhaseSpace`](@ref): a phase propagator has no `y` target to
extend with. For this reason, `extend_phase` is a field here, not a top-level
`Dynamics(...)` keyword. A top-level keyword would be silently ignored for the
other space.
"""
struct DataSpace <: PropSpace
    extend_phase::Bool
end
DataSpace(; extend_phase::Bool = false) = DataSpace(extend_phase)

"""
    PhaseSpace(; corr=nothing, vars_corr=nothing)

Selects `PhaseDynamics` construction from the unified [`Dynamics`](@ref) from-data
constructor.

`corr`/`vars_corr` here configure the **phase propagator's own** (phase-space,
dimension `P`) correlation structure. This is independent of the top-level
`corr`/`vars_corr` keywords on `Dynamics`/`PhaseDynamics`. Those top-level
keywords configure the **decoder's** (ambient-space, dimension `Di`) correlation
structure instead.

A phase propagator and a decoder are two separately-fit GP components. They live
in spaces of different size, so a single shared `vars_corr` value would not make
sense between them. Pass `corr`/`vars_corr` to `PhaseSpace(...)` to set the phase
propagator's correlation structure. Pass them to `Dynamics(...)`/
`PhaseDynamics(...)` directly to set the decoder's. This disambiguates the two
without new keyword names.

This mirrors how [`DataSpace`](@ref)`(; extend_phase)` already carries
propagator-specific configuration as a field rather than a top-level keyword.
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

Accepts either an [`AbstractDataPropagator`](@ref) or a [`JointDataPropagator`](@ref).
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

Data dynamics where the propagator's input is the *concatenation* of standardized
raw data and the phase coordinates. The size is `Pe = length(vars_extend) + P`.
`vars_extend` is always non-empty. It is the subset of `1:Di` original variables
the propagator was fit to prepend — see [`_vars_extend`](@ref).

The *propagator's own* fitted transform builds the standardized-data half. See
`_apply_input_transform!`/`_input_std` on the `ExtendedData*Propagator`. The
embedding's encoder does not build this half. The encoder here does only its
normal job: it produces the phase (`Z`) half.

If the propagator was also fit with `asinh=true`, the standardized-data half is
also `asinh`-warped (`_input_asinh`). This uses the same fit that warps the
regression target.

Use `Propagator(z, y; extend_phase=true)` to build the compatible propagator.
You can also use the `Propagator(emb, y; extend_phase=true)` convenience
wrapper. That wrapper can return a plain (non-extended) propagator instead, if
`emb`'s encoder reduced nothing. In that case, `Dynamics(emb, propagator)`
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

Phase-space dynamics: a phase propagator that advances the phase coordinates,
plus a decoder that maps phase back to (a subset of) the data variables. Also
carries the full [`Embedding`](@ref) (`Di = indim(encoder)`), so new ambient
data can always be encoded into a phase point.

Each step can also optionally be *filtered*: decoded, then re-encoded, before
being committed. This replaces just keeping the propagator's raw output
directly:

    z(t) --[phase propagator]--> z'(t+1) --[decoder]--> y(t+1) --[encoder]--> z(t+1)

A rollout can use this filtered recursion, or the plain, fully decoupled one.
In the decoupled form, `z'(t+1)` is committed directly. Decoding is then a
non-feedback side-computation, done only to report `y`. Choose between the two
per-[`DynamicalSystem`](@ref)/[`DiscreteProblem`](@ref) with the `filter_phase`
keyword — see their docstrings.

The two strategies need different per-trajectory state: a real ambient-data
window `Y_buf` for filtered, or a single `y_last` vector for unfiltered. For
this reason, the choice is fixed when that state is built. It is not deferred
to solve time the way `aggregator` is.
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

Private dispatch union of [`DataDynamics`](@ref) and [`PhaseDynamics`](@ref).
These are the two `Dynamics` subtypes whose `build_initial_state` builds a plain,
non-extended `(Y_buf, Z_buf)` `ComponentArray` pair directly from the embedding's
encoder. [`ExtendedDataDynamics`](@ref) is excluded. Its version also concatenates
the propagator's own standardized-input half into `Z_buf`, so it must stay a
separate method.
"""
const _NonExtendedDynamics{F, Di, P, Do, K} = Union{
    DataDynamics{F, Di, P, Do, K}, PhaseDynamics{F, Di, P, Do, K}}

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

# `TransformedDataPropagator` (from `Propagator(...; asinh=true)`) is generic over its
# inner propagator. We cannot dispatch on it like the three concrete Extended* types
# above. Check the wrapped propagator instead.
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

One-shot constructor: fits an [`Embedding`](@ref), trains a data [`Propagator`](@ref),
and composes them into a [`DataDynamics`](@ref) (or [`ExtendedDataDynamics`](@ref)
if `extend_phase=true`).

Every keyword passes through directly, under its own name/type/default, to the
underlying call it feeds:
- `delay`, `reducer_delay`, `vars_delay`, `reducer_phase`, `vars_phase` →
  `Embedding(y, d, τ; ...)`.
- `prop_mode`, `extend_phase`, `vars`, `corr`, `vars_corr`, `Δt`, `noise`, `θ_init`,
  `kernel`, `δ`, `δ_max`, `optimizer`, `backend`, `iterations`, `g_tol`, `show_trace` →
  `Propagator(emb, y; ...)`.

`Embedding` and `Propagator` share only one keyword name, `asinh`. This is like how
`kernel` and `noise` are already shared verbatim between `Propagator` and `Decoder`.
`asinh::Bool=false` is one flat value forwarded identically to both
`Embedding(y, d, τ; asinh, ...)` and `Propagator(emb, y; asinh, ...)`. They remain two
independently-fitted objects that merely default to the same value. If you need the
encoder's and propagator's `asinh` to differ, fit `Embedding` and `Propagator`
separately by hand — the same as you would for different `kernel`/`noise` choices.

`delay`'s default mirrors [`_fit_embedding`](@ref)'s default: `1:dimension(y)`, i.e.
delay-embed every row. Pass `nothing` (or an empty vector) to skip delay embedding
entirely. This is a real, distinct choice, not just "use the default". `vars_delay`/
`vars_phase` likewise mirror `_fit_embedding`'s defaults: `nothing` reduces every
`delay`-embedded/every original variable respectively (today's all-or-nothing
behavior). See its docstring for the subset-selection semantics.
"""
function DataDynamics(
        y::_Target,
        d::Union{Int, AbstractVector{Int}},
        τ::Union{Int, AbstractVector{Int}} = 1;
        delay::Union{Nothing, Int, AbstractVector{Int}} = 1:dimension(y),
        reducer_delay::Union{Nothing, Reducer, AbstractVector{<:Reducer}} = PCAReducer(),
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

One-shot constructor: fits an [`Embedding`](@ref), trains a phase [`Propagator`](@ref)
and a [`Decoder`](@ref), and composes them into a [`PhaseDynamics`](@ref).

- `delay`, `reducer_delay`, `vars_delay`, `reducer_phase`, `vars_phase` →
  `Embedding(y, d, τ; ...)`.
- `prop_mode` → `Propagator(emb; ...)` (the phase propagator; it has no `y` target).
- `vars` → `Decoder(emb, y; vars, ...)`. This sets which ambient data indices the
  decoder reads out. The phase `Propagator` has no equivalent `vars` notion; it always
  propagates the complete phase vector.
- `corr`, `vars_corr` configure the **decoder's** (ambient-space) correlation
  structure, matching `DataDynamics`'s convention. Pass
  `prop_space=PhaseSpace(; corr, vars_corr)` to configure the **phase propagator's
  own** (phase-space) correlation structure instead. See [`PhaseSpace`](@ref)'s
  docstring for why these must stay separate.
- `Δt`, `noise`, `θ_init`, `kernel`, `δ`, `δ_max`, `optimizer`, `backend`,
  `iterations`, `g_tol`, `show_trace` feed **both** `Propagator(emb; ...)` and
  `Decoder(emb, y; ...)` identically. One top-level value drives both fits (`Δt` is
  only actually used by the propagator, since `Decoder` has no `Δt` keyword). If you
  need these to differ between the propagator and decoder fits, build
  `Embedding`/`Propagator`/`Decoder` separately instead of using this one-shot
  convenience.

`asinh::Bool=false` is shared, verbatim, between `Embedding` and `Decoder`. See
[`DataDynamics`](@ref)'s docstring for the full rationale — the same "shared like
`kernel`/`noise`" relationship, not a mirrored/derived default.

`delay`'s default mirrors [`_fit_embedding`](@ref)'s, as in [`DataDynamics`](@ref).
`vars_delay`/`vars_phase` likewise mirror `_fit_embedding`'s defaults. See
[`DataDynamics`](@ref)'s docstring.
"""
function PhaseDynamics(
        y::_Target,
        d::Union{Int, AbstractVector{Int}},
        τ::Union{Int, AbstractVector{Int}} = 1;
        delay::Union{Nothing, Int, AbstractVector{Int}} = 1:dimension(y),
        reducer_delay::Union{Nothing, Reducer, AbstractVector{<:Reducer}} = PCAReducer(),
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
[`DataDynamics`](@ref). `prop_space=PhaseSpace()` dispatches to
[`PhaseDynamics`](@ref). Every other keyword is shared verbatim across both — see
those two docstrings for what each one does. Flattening both branches into one
signature has these caveats:

- `extend_phase` has no top-level keyword here. Request it via
  `prop_space=DataSpace(; extend_phase=true)`. It has no meaning under
  `PhaseSpace()`: no "extended" phase propagator exists, since a phase propagator
  has no `y` target to extend with in the first place. For this reason it lives on
  [`DataSpace`](@ref), instead of being a keyword that would be silently ignored
  for the other space.
- The phase propagator's own correlation structure works the same way: it has no
  top-level keyword here either. Request it via
  `prop_space=PhaseSpace(; corr=..., vars_corr=...)`. The top-level `corr`/
  `vars_corr` keywords always mean "ambient/output-space correlation" — the
  propagator's for `DataSpace()`, the decoder's for `PhaseSpace()` — matching
  `DataDynamics`'s existing convention in both branches.
- `vars` means different things in each branch. Under `DataSpace()` it is
  `Propagator`'s "which output data vars to predict". Under `PhaseSpace()` it is
  forwarded *only* to `Decoder`, meaning "which ambient data indices to read out";
  the phase propagator always propagates every phase coordinate regardless of
  `vars`. The two never coexist, since only one branch runs per call, so one
  keyword name is unambiguous in practice. Their declared *types* differ, though:
  `Propagator` accepts a bare `Int`, `Decoder` does not. This method's `vars`
  keyword is typed to the broader `Union{Int, AbstractVector{Int}, Nothing}` to
  admit both. So, passing a bare `Int` together with `prop_space=PhaseSpace()`
  raises a `MethodError` from `PhaseDynamics`'s narrower-typed `vars` keyword,
  rather than doing something silent.
"""
function Dynamics(
        y::_Target,
        d::Union{Int, AbstractVector{Int}},
        τ::Union{Int, AbstractVector{Int}} = 1;
        prop_space::PropSpace = DataSpace(),
        delay::Union{Nothing, Int, AbstractVector{Int}} = 1:dimension(y),
        reducer_delay::Union{Nothing, Reducer, AbstractVector{<:Reducer}} = PCAReducer(),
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
