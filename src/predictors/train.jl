#=================================#
#= Predictor training constructors =#
#=================================#

# `heteroscedastic` kwarg accepts either Bool (legacy convenience) or Symbol:
#   :homoscedastic  → fit(HomoscedasticGP, …)
#   :heteroscedastic / :imlhgp → fit(ImprovedMLHGP, …)
# Future variants can dispatch from new symbols.
_normalize_method(m::Symbol) = m
_normalize_method(m::Bool)   = m ? :heteroscedastic : :homoscedastic

_resolve_method(::Val{:homoscedastic})  = HomoscedasticGP
_resolve_method(::Val{:heteroscedastic}) = ImprovedMLHGP    # default het variant
_resolve_method(::Val{:imlhgp})         = ImprovedMLHGP
_resolve_method(::Val{:mlhgp})          = MLHGP
_resolve_method(::Val{m}) where {m}      = throw(ArgumentError(
    "Unknown heteroscedastic method `:$m`. Valid: :homoscedastic, :heteroscedastic, :imlhgp, :mlhgp."
))

"""
    Predictor(Z, y; heteroscedastic=true, moment=2, kwargs...) -> GaussianProcess
    Predictor(Z, Y; heteroscedastic=true, moment=2, kwargs...) -> Predictor

Train one or more GPs. With a vector target `y`, returns a single `GaussianProcess`.
With a matrix target `Y`, returns a `Predictor` wrapping one fitted GP per row
of `Y`.

`Z`/`X` and targets `Y` are accepted as either `StateSpaceSet` (samples × dims)
or `Matrix` in `(samples × dims)` convention.

The `heteroscedastic` kwarg accepts either `Bool` (`true` → improved-MLHGP,
`false` → homoscedastic) or `Symbol` (`:homoscedastic`, `:heteroscedastic`,
`:imlhgp`). `:heteroscedastic` aliases to `:imlhgp` (the current default het
variant).
"""
function Predictor(
    Z::Union{StateSpaceSet, AbstractMatrix},
    y::AbstractVector{<:Real};
    heteroscedastic::Union{Bool, Symbol} = true,
    moment::Int = 2,
    θ_init::NamedTuple = NamedTuple(),
    kernel::Kernel = SEKernel(),
    δ::Real = 1e-12,
    δ_max::Real = 1e-3,
    progress::Bool = false,
    kwargs...,
)
    Zmat = _dimsxsamples(Z)
    return _fit_predictor_single(Zmat, y; heteroscedastic, moment, θ_init, kernel, δ, δ_max, kwargs...)
end

function Predictor(
    Z::Union{StateSpaceSet, AbstractMatrix},
    Y::Union{StateSpaceSet, AbstractMatrix};
    kwargs...,
)
    return _fit_predictor(_dimsxsamples(Z), _dimsxsamples(Y); kwargs...)
end


# Internal: Zmat and Ymat are already (dims × samples) column-major.
function _fit_predictor(
    Zmat::AbstractMatrix,
    Ymat::AbstractMatrix;
    heteroscedastic::Union{Bool, Symbol} = true,
    moment::Int = 2,
    θ_init::NamedTuple = NamedTuple(),
    kernel::Kernel = SEKernel(),
    δ::Real = 1e-12,
    δ_max::Real = 1e-3,
    progress::Bool = true,
    kwargs...,
)
    pm = progress ? Progress(size(Ymat, 1)) : nothing
    models = [begin
        m = _fit_predictor_single(Zmat, y; heteroscedastic, moment, θ_init, kernel, δ, δ_max, kwargs...)
        if progress next!(pm) end
        m
    end for y ∈ eachrow(Ymat)]
    if progress finish!(pm) end
    return Predictor(models)
end

function _fit_predictor_single(
    Zmat::AbstractMatrix,
    y::AbstractVector{<:Real};
    heteroscedastic::Union{Bool, Symbol} = true,
    moment::Int = 2,
    θ_init::NamedTuple = NamedTuple(),
    kernel::Kernel = SEKernel(),
    δ::Real = 1e-12,
    δ_max::Real = 1e-3,
    kwargs...,
)
    method = _normalize_method(heteroscedastic)
    GPClass = _resolve_method(Val(method))
    base_kwargs = (; θ_init, kernel, δ, δ_max, kwargs...)
    vecs = ColVecs(Zmat)    # explicit convention; avoids @warn from _to_colmajor
    if GPClass === ImprovedMLHGP
        return fit(GPClass, vecs, y; v=moment, base_kwargs...)
    else
        return fit(GPClass, vecs, y; base_kwargs...)
    end
end
