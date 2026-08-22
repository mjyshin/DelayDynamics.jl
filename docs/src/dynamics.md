# Dynamics

The simulation engine. It wraps a fitted encoder, propagator, and decoder into one
`DelayDynamicalSystem`, and adds ensemble-solution containers. See [Interop](@ref) for the
DynamicalSystems.jl and SciML methods this package adds (`solve`, `step!`, `trajectory`,
etc.).

```@autodocs
Modules = [DelayDynamics]
Pages = ["dynamics/types.jl", "dynamics/step.jl", "dynamics/solution.jl", "dynamics/sciml.jl", "dynamics/dynsys.jl"]
```
