## Gradient-accumulation backend ##

"""
    AbstractGradientBackend

How a method accumulates its gradient, passed as `backend=…`. [`SerialBackend`](@ref) is
the only implementation.
"""
abstract type AbstractGradientBackend end

"""
    SerialBackend()

Accumulate the gradient serially, in the reference's order, which bit-exact parity needs.
"""
struct SerialBackend <: AbstractGradientBackend end
