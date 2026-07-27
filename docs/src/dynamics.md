# Dynamics

The stateful simulation engine: wraps a fitted encoder + propagator + decoder into a
`DelayDynamicalSystem`, with SciML and DynamicalSystems.jl interop and ensemble solution
containers. See [Interop](@ref) for the DynamicalSystems.jl/SciML generic-function methods
this package adds (`solve`, `step!`, `trajectory`, etc.).

```@autodocs
Modules = [DelayDynamics]
Pages = ["dynamics/types.jl", "dynamics/step.jl", "dynamics/solution.jl", "dynamics/sciml.jl", "dynamics/dynsys.jl"]
```
