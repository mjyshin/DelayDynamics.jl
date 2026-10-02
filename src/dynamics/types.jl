## Propagation-space spec ##

"""
    PropSpace

Trait supertype selecting which space the from-data [`Dynamics`](@ref) constructor
builds in: [`DataSpace`](@ref) (default) or [`PhaseSpace`](@ref).
"""
abstract type PropSpace end

"""
    DataSpace(; extend_phase=nothing)

Selects `DataDynamics`/`ExtendedDataDynamics` construction from the unified
[`Dynamics`](@ref) from-data constructor.

`extend_phase` requests [`ExtendedDataDynamics`](@ref): trains the
propagator on `vcat(standardized y, z)` instead of just `z`. `nothing` (default)
extends whenever the encoder reduced at least one variable, and builds a plain
[`DataDynamics`](@ref) otherwise. `true` also extends, but warns if there is nothing
to extend. `false` never extends. This has no meaning under [`PhaseSpace`](@ref)
(a phase propagator has no `y` target to extend with), so it lives here as a field
rather than a top-level `Dynamics(...)` keyword that would be silently ignored for
the other space.
"""
struct DataSpace <: PropSpace
    extend_phase::Union{Nothing, Bool}
end
DataSpace(; extend_phase::Union{Nothing, Bool} = nothing) = DataSpace(extend_phase)

"""
    PhaseSpace(; corr=nothing, vars_corr=nothing)

Selects `PhaseDynamics` construction from the unified [`Dynamics`](@ref) from-data
constructor.

`corr`/`vars_corr` here configure the **phase propagator's own**
(phase-space) correlation structure — independent of the top-level
`corr`/`vars_corr` on `Dynamics`/`PhaseDynamics`, which configure the
**decoder's** (ambient-space) correlation structure instead. A phase
propagator and a decoder are separately-fit GP components in spaces of
different size, so they can't share one `vars_corr` value; passing to
`PhaseSpace(...)` vs. `Dynamics(...)`/`PhaseDynamics(...)` directly is what
disambiguates the two, mirroring [`DataSpace`](@ref)`(; extend_phase)`.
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
        all(propagator.vars_prop .≤ Di) ||
            throw(ArgumentError("propagator vars exceed indim(embedding.encoder)=$Di"))
        return new{F, Di, P, Do, K}(embedding, propagator)
    end
end

"""
    ExtendedDataDynamics{F, Di, P, Do, K}

Data dynamics where the propagator's input is the concatenation of
standardized raw data and the phase coordinates: size `Pe =
length(vars_extend) + P`. `vars_extend` is always non-empty — the subset of
`1:Di` original variables the propagator was fit to prepend (see
[`_vars_extend`](@ref)).

The propagator's own fitted transform builds the standardized-data half
(`_apply_input_transform!`/`_input_std`), also `asinh`-warped if the
propagator was fit with `asinh=true`; the embedding's encoder only produces
the phase (`Z`) half.

Build a compatible propagator with `Propagator(z, y; extend_phase=true)` or
the `Propagator(emb, y; extend_phase=true)` wrapper — the latter can return
a plain propagator instead, if `emb`'s encoder reduced nothing, in which
case `Dynamics(emb, propagator)` builds a `DataDynamics`, not this type.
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
        all(propagator.vars_prop .≤ Di) ||
            throw(ArgumentError("propagator vars exceed indim(embedding.encoder)=$Di"))
        return new{F, Di, P, Do, K}(embedding, propagator)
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

    function PhaseDynamics(
            embedding::Embedding{F, Di, P},
            propagator::AbstractPhasePropagator{F, P, K},
            decoder::AbstractDecoder{F, P, D}
    ) where {F, Di, P, D, K}
        all(decoder.vars_decode .≤ Di) ||
            throw(ArgumentError("decoder vars exceed indim(embedding.encoder)=$Di"))
        return new{F, Di, P, D, K}(embedding, propagator, decoder)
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
    DataDynamics(y, d, τ=1; delay=1:dimension(y), reducer_delay=PCAReducer(), vars_delay=nothing,
                 reducer_phase=nothing, vars_phase=nothing, prop_mode=JointMode(),
                 extend_phase=nothing, vars=nothing, corr=nothing, vars_corr=nothing,
                 asinh=false, Δt=1, noise=ImprovedMLHGP(), θ_init=NamedTuple(),
                 kernel=Matern52Kernel(), δ=1e-9, δ_max=1e-3, optimizer=nothing, backend=nothing,
                 iterations=1_000, g_tol=nothing, show_trace=false)

One-shot constructor: fits an [`Embedding`](@ref), trains a data [`Propagator`](@ref),
and composes them into an [`ExtendedDataDynamics`](@ref), or a [`DataDynamics`](@ref) if
`extend_phase=false` or the encoder reduced nothing. See [`DataSpace`](@ref) for the
`extend_phase` values.

Every keyword passes through directly to the call it feeds:
- `delay`, `reducer_delay`, `vars_delay`, `reducer_phase`, `vars_phase` →
  `Embedding(y, d, τ; ...)` — see [`_fit_embedding`](@ref) for their semantics.
- `prop_mode`, `extend_phase`, `vars`, `corr`, `vars_corr`, `Δt`, `noise`, `θ_init`,
  `kernel`, `δ`, `δ_max`, `optimizer`, `backend`, `iterations`, `g_tol`, `show_trace` →
  `Propagator(emb, y; ...)`.

`asinh::Bool=false` is the one keyword name `Embedding` and `Propagator`
share (like `kernel`/`noise` between `Propagator` and `Decoder`): one flat
value forwarded to both fits identically. They remain independently
fitted, merely defaulting to the same value — fit `Embedding` and
`Propagator` separately by hand if they need to differ.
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
        extend_phase::Union{Nothing, Bool} = nothing,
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
        g_tol::Union{Nothing, Real} = nothing,
        show_trace::Bool = false
)
    emb = Embedding(
        y, d, τ; delay, asinh, reducer_delay, vars_delay, reducer_phase, vars_phase)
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
                  iterations=1_000, g_tol=nothing, show_trace=false)

One-shot constructor: fits an [`Embedding`](@ref), trains a phase [`Propagator`](@ref)
and a [`Decoder`](@ref), and composes them into a [`PhaseDynamics`](@ref).

- `delay`, `reducer_delay`, `vars_delay`, `reducer_phase`, `vars_phase` →
  `Embedding(y, d, τ; ...)` — see [`_fit_embedding`](@ref) and
  [`DataDynamics`](@ref) for their semantics.
- `prop_mode` → `Propagator(emb; ...)` (the phase propagator; it has no `y` target).
- `vars` → `Decoder(emb, y; vars, ...)`: which ambient data indices the
  decoder reads out. The phase `Propagator` has no `vars` notion; it always
  propagates the complete phase vector.
- `corr`, `vars_corr` configure the **decoder's** (ambient-space) correlation
  structure, matching `DataDynamics`'s convention. Pass
  `prop_space=PhaseSpace(; corr, vars_corr)` for the phase propagator's own
  correlation structure instead — see [`PhaseSpace`](@ref) for why these
  stay separate.
- `Δt`, `noise`, `θ_init`, `kernel`, `δ`, `δ_max`, `optimizer`, `backend`,
  `iterations`, `g_tol`, `show_trace` feed both `Propagator(emb; ...)` and
  `Decoder(emb, y; ...)` identically (`Δt` only actually affects the
  propagator, since `Decoder` has no `Δt`). Build
  `Embedding`/`Propagator`/`Decoder` separately if these need to differ
  between the two fits.

`asinh::Bool=false` is shared, verbatim, between `Embedding` and `Decoder`
— the same relationship as [`DataDynamics`](@ref)'s `asinh`.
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
        g_tol::Union{Nothing, Real} = nothing,
        show_trace::Bool = false
)
    emb = Embedding(
        y, d, τ; delay, asinh, reducer_delay, vars_delay, reducer_phase, vars_phase)
    prop = Propagator(
        emb; prop_mode, corr = prop_space.corr, vars_corr = prop_space.vars_corr,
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
             iterations=1_000, g_tol=nothing, show_trace=false)

Unified from-data constructor. `prop_space=DataSpace()` (default) dispatches
to [`DataDynamics`](@ref); `prop_space=PhaseSpace()` dispatches to
[`PhaseDynamics`](@ref). Every other keyword is shared verbatim across both
— see those two docstrings.

Flattening both branches into one signature has three caveats:

- `extend_phase` and the phase propagator's own correlation structure have
  no top-level keyword here (request via
  `prop_space=DataSpace(; extend_phase=false)` or
  `prop_space=PhaseSpace(; corr=..., vars_corr=...)`) — neither has meaning
  under the other space, so they live on [`DataSpace`](@ref)/[`PhaseSpace`](@ref)
  instead of a keyword that would be silently ignored half the time.
- `vars` means different things per branch: `Propagator`'s "which output
  vars to predict" under `DataSpace()`, vs. `Decoder`'s "which ambient
  indices to read out" under `PhaseSpace()` (the phase propagator always
  propagates every coordinate). Only one branch runs per call, so this is
  unambiguous in practice, but the two accept different `vars` types — a
  bare `Int` under `prop_space=PhaseSpace()` raises a `MethodError` from
  `PhaseDynamics`'s narrower-typed keyword, rather than doing something silent.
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
        g_tol::Union{Nothing, Real} = nothing,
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
