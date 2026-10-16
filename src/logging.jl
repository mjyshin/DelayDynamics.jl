## Opt-in suppression of @info/@warn noise ##
# `quietly`/`@quietly` are named shortcuts for `Logging.with_logger`. Handy for wrapping
# a loop that calls `fit`/`predict` repeatedly (cross-validation, resampling) without
# printing on every iteration. Nothing changes unless one of these is used explicitly.

"""
    quietly(f; level=Logging.Error)

Run `f` with the ambient logger's minimum level raised to `level`, restoring it
afterward even if `f` throws.

# Example
```julia
quietly() do
    for i in 1:1000
        fit(DiffusionMap, X)
    end
end
```

Pass `level=Logging.Warn` to hide `@info` but keep `@warn`.
"""
function quietly(f::Function; level::Logging.LogLevel = Logging.Error)
    Logging.with_logger(f, MinLevelLogger(Logging.current_logger(), level))
end

"""
    @quietly expr
    @quietly level expr

Macro form of [`quietly`](@ref). `expr` can be a call, a `for` loop, or a
`begin...end` block.

# Example
```julia
@quietly for i in 1:1000
    fit(DiffusionMap, X)
end

@quietly fit(DiffusionMap, X)                # hide everything below Error
@quietly Logging.Warn fit(DiffusionMap, X)   # hide @info, keep @warn
```

`fit(DiffusionMap, ...)` emits `@warn` for degenerate fits (a near-disconnected
k-NN graph, duplicate points, or a Berry & Harlim admissibility violation) and
`@debug` for bandwidth selection; set `JULIA_DEBUG=DelayDynamics` to see the
latter.
"""
macro quietly(expr)
    :(quietly(() -> $(esc(expr))))
end
macro quietly(level, expr)
    :(quietly(() -> $(esc(expr)); level = $(esc(level))))
end
