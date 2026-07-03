## Minimal ParameterHandling drop-in ##
#
# Reimplements ONLY the ParameterHandling surface this package uses — `positive`,
# `fixed`, `value`, `flatten`, `value_flatten` — with identical call signatures and
# identical numerics (`value = exp(u) + sqrt(eps)`), but with an **eltype-generic
# unflatten**: each leaf is reconstructed at the *input vector's* element type instead
# of being `convert`-ed back to the stored `Float64`. That single difference is what
# lets forward-mode AD (`ForwardDiff.Dual`) flow through hyperparameter optimization.
#
# Why this exists: ParameterHandling ≤0.5.0's `unflatten_to_Real`/`unflatten_to_Vector`
# do `convert(Float64, ...)`, so `value_flatten(θ)`'s closure only accepts
# `Vector{Float64}` and throws on `Vector{Dual}` — blocking `AutoForwardDiff()`.
#
# To revert to upstream once it supports generic eltypes: delete this file, drop the
# `include("paramhandling.jl")`, and restore `using ParameterHandling` in
# HeteroscedasticGPs.jl. The GP fitting code (homoscedastic.jl) needs no other change.

# Positivity floor, matching ParameterHandling's default `ε = sqrt(eps(typeof(val)))`.
# Named `pos_floor` (not the ϵ/ε glyph) to keep `ϵ` reserved for the GP noise parameter.
pos_floor(::Type{T}) where {T <: Real} = sqrt(eps(T))

## Wrapper types (mirror ParameterHandling.Positive / PositiveArray / Fixed) ##

struct Positive{T <: Real, F, E <: Real}
    unconstrained::T
    transform::F
    floor::E
end

struct PositiveArray{T <: AbstractArray{<:Real}, F, E <: Real}
    unconstrained::T
    transform::F
    floor::E
end

struct Fixed{T}
    value::T
end

# `positive`/`fixed` constructors — same defaults (transform=exp) as ParameterHandling.
_inv_transform(::typeof(exp)) = log

function positive(val::Real, transform = exp, floor = pos_floor(float(typeof(val))))
    val > floor || throw(ArgumentError("positive() value ($val) must exceed floor ($floor)."))
    u = _inv_transform(transform)(val - floor)
    return Positive(u, transform, oftype(u, floor))
end

function positive(val::AbstractArray{<:Real}, transform = exp, floor = pos_floor(float(eltype(val))))
    all(>(floor), val) || throw(ArgumentError("all positive() values must exceed floor ($floor)."))
    inv = _inv_transform(transform)
    u = map(x -> inv(x - floor), val)
    return PositiveArray(u, transform, convert(eltype(u), floor))
end

fixed(val) = Fixed(val)

## value — unwrap a constrained parameter to its plain numeric value ##

value(x::Positive) = x.transform(x.unconstrained) + x.floor
value(x::PositiveArray) = map(x.transform, x.unconstrained) .+ x.floor
value(x::Fixed) = value(x.value)
value(x::Number) = x
value(x::AbstractArray{<:Number}) = x
value(x::NamedTuple) = map(value, x)

## flatten / value_flatten ##
#
# Each leaf returns `(v::Vector{Float64}, back)` where `back(w)` reconstructs the
# wrapper at `eltype(w)` (NO convert), so a `Vector{Dual}` reconstructs to a
# Dual-valued wrapper — the whole point.

_flatten(x::Fixed) = (Float64[], _ -> x)                       # no free params
_flatten(x::Positive) = ([float(x.unconstrained)], w -> Positive(only(w), x.transform, x.floor))
_flatten(x::PositiveArray) =
    (collect(Float64, x.unconstrained), w -> PositiveArray(collect(w), x.transform, x.floor))

function _flatten(x::NamedTuple)
    ks = keys(x)
    pieces = map(_flatten, values(x))
    vecs = map(first, pieces)
    backs = map(last, pieces)
    offs = cumsum(collect(Int, map(length, vecs)))
    v0 = isempty(vecs) ? Float64[] : reduce(vcat, vecs)
    function unflatten_namedtuple(w::AbstractVector)
        parts = ntuple(length(ks)) do i
            lo = i == 1 ? 1 : offs[i - 1] + 1
            backs[i](w[lo:offs[i]])
        end
        return NamedTuple{ks}(parts)
    end
    return v0, unflatten_namedtuple
end

"Flatten `x` to a real vector + an eltype-generic `unflatten` (ParameterHandling API)."
flatten(x) = _flatten(x)

"Like [`flatten`](@ref) but the returned closure unwraps `value`s (ParameterHandling API)."
function value_flatten(x)
    v, unflatten = _flatten(x)
    return v, value ∘ unflatten
end
