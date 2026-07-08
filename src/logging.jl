## Opt-in suppression of @info/@warn noise ##
#
# Every diagnostic message in this package goes through plain Logging.jl
# macros (@info/@warn), so a caller can already silence them via the ambient
# logger (`Logging.with_logger`). `quietly`/`@quietly` are just named,
# documented shortcuts for that pattern — useful for wrapping a loop that
# calls `fit`/`predict` repeatedly (e.g. cross-validation, repeated sampling)
# without messages printing on every iteration. Nothing changes unless one of
# these is used explicitly.

"""
    quietly(f; level=Logging.Error)

Run `f` with the ambient logger's minimum level raised to `level`, so
`@info`/`@warn` messages below it are suppressed for the duration of the
call (restored automatically afterward, even if `f` throws).

# Example
```julia
quietly() do
    for i in 1:1000
        fit(DiffusionMap, X)
    end
end
```

Pass `level=Logging.Warn` instead of the default to suppress `@info` while
still showing `@warn` (log levels are a floor: raising it past `Info`
hides `@info` but `Warn` remains at/above the new floor).
"""
function quietly(f::Function; level::Logging.LogLevel=Logging.Error)
    Logging.with_logger(f, Logging.ConsoleLogger(stderr, level))
end

"""
    @quietly expr
    @quietly level expr

Macro sugar for [`quietly`](@ref): suppress `@info`/`@warn` (and anything
below `level`, default `Logging.Error`) while evaluating `expr`, without
needing a `do...end` block. `expr` can be a single call, a `for` loop, or a
`begin...end` block.

# Example
```julia
@quietly for i in 1:1000
    fit(DiffusionMap, X)
end

@quietly Logging.Warn fit(DiffusionMap, X)   # silence @info, keep @warn
```
"""
macro quietly(expr)
    :(quietly(() -> $(esc(expr))))
end
macro quietly(level, expr)
    :(quietly(() -> $(esc(expr)); level = $(esc(level))))
end
