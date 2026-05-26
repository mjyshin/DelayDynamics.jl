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
_resolve_method(::Val{m}) where {m}      = throw(ArgumentError(
    "Unknown heteroscedastic method `:$m`. Valid: :homoscedastic, :heteroscedastic, :imlhgp."
))

"""
    Predictor(Z, y; heteroscedastic=true, moment=2, kwargs...) -> GPModel
    Predictor(Z, Y; heteroscedastic=true, moment=2, kwargs...) -> Predictor

Train one or more GPs. With a vector target `y`, returns a single `GPModel`.
With a matrix target `Y`, returns a `Predictor` wrapping one fitted GP per row
of `Y` (shape `(D × 1)`).

Inputs `Z`/`X` and targets `Y` are accepted as either `StateSpaceSet` (samples ×
dims) or `Matrix` in `(dims × samples)` convention.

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
    method = _normalize_method(heteroscedastic)
    GPClass = _resolve_method(Val(method))
    base_kwargs = (; θ_init, kernel, δ, δ_max, kwargs...)
    if GPClass === ImprovedMLHGP
        return fit(GPClass, Zmat, y; v=moment, base_kwargs...)
    else
        return fit(GPClass, Zmat, y; base_kwargs...)
    end
end

function Predictor(
    Z::Union{StateSpaceSet, AbstractMatrix},
    Y::Union{StateSpaceSet, AbstractMatrix};
    heteroscedastic::Union{Bool, Symbol} = true,
    moment::Int = 2,
    θ_init::NamedTuple = NamedTuple(),
    kernel::Kernel = SEKernel(),
    δ::Real = 1e-12,
    δ_max::Real = 1e-3,
    progress::Bool = true,
    kwargs...,
)
    Zmat = _dimsxsamples(Z)
    Ymat = _dimsxsamples(Y)
    pm = progress ? Progress(size(Ymat, 1)) : nothing
    models = [begin
        m = Predictor(Zmat, y;
                      heteroscedastic=heteroscedastic, moment=moment,
                      θ_init=θ_init, kernel=kernel,
                      δ=δ, δ_max=δ_max, kwargs...)
        if progress next!(pm) end
        m
    end for y ∈ eachrow(Ymat)]
    if progress finish!(pm) end
    return Predictor(models)
end
