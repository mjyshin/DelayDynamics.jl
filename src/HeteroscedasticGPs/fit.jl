#===========================#
#= Unified fit entry point =#
#===========================#

"""
    fit(::Type{HeteroscedasticGP}, X, y; kwargs...)

Train a heteroscedastic GP using the default algorithm (currently [`ImprovedMLHGP`](@ref)).
This is the single definition that controls which algorithm `:heteroscedastic` maps to;
changing it here automatically propagates to `fit(GaussianProcess, ...; method=:heteroscedastic)`.
"""
fit(
    ::Type{HeteroscedasticGP},
    X::Union{AbstractMatrix{<:Real}, AbstractVector{<:AbstractVector}},
    y::AbstractVector{<:Real}; kwargs...
) =
    fit(ImprovedMLHGP, X, y; kwargs...)

"""
    fit(::Type{GaussianProcess}, X, y; method=:heteroscedastic, kwargs...)

Unified entry point for all GP algorithms.

| `method`           | Dispatches to                                  |
|--------------------|------------------------------------------------|
| `:heteroscedastic` | `fit(HeteroscedasticGP, ...)` (default: IMLHGP)|
| `:imlhgp`          | `fit(ImprovedMLHGP, ...)`                      |
| `:mlhgp`           | `fit(MLHGP, ...)`                              |
| `:homoscedastic`   | `fit(HomoscedasticGP, ...)`                    |
"""
function fit(
        ::Type{GaussianProcess},
        X::Union{AbstractMatrix{<:Real}, AbstractVector{<:AbstractVector}},
        y::AbstractVector{<:Real};
        method::Symbol = :heteroscedastic,
        kwargs...,
    )
    if method === :heteroscedastic
        return fit(HeteroscedasticGP, X, y; kwargs...)
    elseif method === :imlhgp
        return fit(ImprovedMLHGP, X, y; kwargs...)
    elseif method === :mlhgp
        return fit(MLHGP, X, y; kwargs...)
    elseif method === :homoscedastic
        return fit(HomoscedasticGP, X, y; kwargs...)
    else
        throw(
            ArgumentError(
                "Unknown method :$method. Valid: :heteroscedastic, :imlhgp, :mlhgp, :homoscedastic."
            )
        )
    end
end
