## Opt-in suppression of @info/@warn noise ##
#
# Every diagnostic message in this package goes through plain Logging.jl
# macros (@debug/@info/@warn). A caller can already silence them via the ambient
# logger (`Logging.with_logger`). `quietly`/`@quietly` are just named,
# documented shortcuts for that pattern. They are useful for wrapping a loop
# that calls `fit`/`predict` repeatedly (e.g. cross-validation, repeated
# sampling) without printing messages on every iteration. Nothing changes
# unless one of these is used explicitly.

"""
    quietly(f; level=Logging.Error)

Run `f` with the ambient logger's minimum level raised to `level`. This
suppresses `@info`/`@warn` messages below it for the duration of the call.
The level is restored automatically afterward, even if `f` throws.

# Example
```julia
quietly() do
    for i in 1:1000
        fit(DiffusionMap, X)
    end
end
```

Pass `level=Logging.Warn` instead of the default. This suppresses `@info` but
still shows `@warn`. Log levels are a floor: raising the level past `Info`
hides `@info`, but `Warn` remains at or above the new floor.
"""
function quietly(f::Function; level::Logging.LogLevel=Logging.Error)
    Logging.with_logger(f, Logging.ConsoleLogger(stderr, level))
end

"""
    @quietly expr
    @quietly level expr

Macro sugar for [`quietly`](@ref). It suppresses `@info`/`@warn`, and anything
below `level` (default `Logging.Error`), while evaluating `expr`. No
`do...end` block is needed. `expr` can be a single call, a `for` loop, or a
`begin...end` block.

# Example
```julia
@quietly for i in 1:1000
    fit(DiffusionMap, X)
end

@quietly fit(DiffusionMap, X)            # silence everything below Error
@quietly Logging.Warn fit(DiffusionMap, X)   # raise the floor to Warn, keeping @warn
```

`fit(DiffusionMap, …)` emits `@warn` for degenerate fits — a (near-)disconnected k-NN
graph, duplicate points forcing a pilot-bandwidth floor, and Berry & Harlim admissibility
violations — and `@debug` for BGH bandwidth selection. `@debug` is already below the
default floor; set `JULIA_DEBUG=DelayDynamics` to see it.
"""
macro quietly(expr)
    :(quietly(() -> $(esc(expr))))
end
macro quietly(level, expr)
    :(quietly(() -> $(esc(expr)); level = $(esc(level))))
end
