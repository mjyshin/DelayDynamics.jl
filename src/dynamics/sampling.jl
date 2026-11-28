## Quasi-Monte Carlo stream ##

"""
    _QMCStream(u, fallback)

One trajectory's random numbers under a `sampler`: draw `k` reads coordinate `k` of the
trajectory's point `u` of a randomized quasi-Monte Carlo set, as a uniform (`rand`), a
standard normal (`randn`, by the inverse CDF) or an element of a collection (`rand(s, X)`).
Draws past `length(u)` come from `fallback`, the trajectory's own `Xoshiro`. Raw integer
draws throw, so no draw can bypass the point silently.
"""
mutable struct _QMCStream <: Random.AbstractRNG
    u::Vector{Float64}
    pos::Int
    fallback::Random.Xoshiro
end
_QMCStream(u::Vector{Float64}, fallback::Random.Xoshiro) = _QMCStream(u, 0, fallback)

# The recording pass of a batched `step!` draws from a copy; `u` is shared and read-only
Base.copy(s::_QMCStream) = _QMCStream(s.u, s.pos, copy(s.fallback))

# The next coordinate, in the open interval (0, 1), or `nothing` past the point
function _next_u(s::_QMCStream)
    s.pos += 1
    s.pos ≤ length(s.u) || return nothing
    return clamp(s.u[s.pos], eps(), 1 - eps())
end

# One method per float type: Random's own methods for `AbstractRNG` are concrete in it
for T in (Float32, Float64)
    @eval function Random.randn(s::_QMCStream, ::Type{$T})
        u = _next_u(s)
        return u === nothing ? randn(s.fallback, $T) : $T(quantile(Normal(), u))
    end
    @eval function Random.rand(s::_QMCStream, ::Random.SamplerTrivial{Random.CloseOpen01{$T}})
        u = _next_u(s)
        return u === nothing ? rand(s.fallback, $T) : min($T(u), prevfloat(one($T)))
    end
end
Random.randn(s::_QMCStream) = randn(s, Float64)

function Random.rand(s::_QMCStream, X::Union{Array, AbstractRange})
    n = length(X)
    n > 0 || throw(ArgumentError("collection must be non-empty"))
    u = _next_u(s)
    u === nothing && return rand(s.fallback, X)
    return X[firstindex(X) + min(floor(Int, u * n), n - 1)]
end

# Random's other entry points (randexp, tuples) reach the raw draw below
Random.rng_native_52(::_QMCStream) = UInt64

function Random.rand(::_QMCStream,
        ::Random.SamplerType{T}) where {T <: Union{Bool, Base.BitInteger}}
    throw(ArgumentError("a quasi-Monte Carlo sampler gives uniforms, normals and " *
                        "collection elements, not raw $T draws (as a Student-t copula with " *
                        "ν < 2 needs); use `sampler = RandomSample()`"))
end
