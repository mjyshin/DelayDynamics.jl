## Deprecations (0.2.0) ##

# `PaCMAP` was the fitted type; it is now the method. The fitted type is
# `ManifoldApproximation`.
function fit(::Type{PaCMAP}, X::AbstractMatrix{<:Real}, n_components::Integer; kwargs...)
    Base.depwarn(
        "`fit(PaCMAP, X, n_components; kwargs...)` is deprecated; use " *
        "`fit(PaCMAP(; n_components, kwargs...), X; rng)` instead. It now returns a " *
        "`ManifoldApproximation`.",
        :fit
    )
    return fit(PaCMAP, X; n_components, kwargs...)
end

Base.@deprecate_binding AbstractPaCMAPInit AbstractInit
Base.@deprecate_binding AbstractConsensus AbstractConsensusStatistic
