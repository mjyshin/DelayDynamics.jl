#===================================#
#= Predictor training constructors =#
#===================================#

# `heteroscedastic` kwarg accepts either Bool (legacy convenience) or Symbol:
#   :homoscedastic      → fit(HomoscedasticGP, …)
#   :heteroscedastic    → fit(HeteroscedasticGP, …) (currently ImprovedMLHGP)
#   :imlhgp / :mlhgp   → fit(ImprovedMLHGP, …) / fit(MLHGP, …)
_normalize_method(m::Symbol) = m
_normalize_method(m::Bool) = m ? :heteroscedastic : :homoscedastic

_resolve_method(::Val{:homoscedastic}) = HomoscedasticGP
_resolve_method(::Val{:heteroscedastic}) = HeteroscedasticGP
_resolve_method(::Val{:imlhgp}) = ImprovedMLHGP
_resolve_method(::Val{:mlhgp}) = MLHGP
_resolve_method(::Val{m}) where {m} = throw(
    ArgumentError(
        "Unknown method `:$m`. Valid: :homoscedastic, :heteroscedastic, :imlhgp, :mlhgp."
    )
)

"""
    Predictor(X, Y; heteroscedastic=true, kwargs...) -> Predictor

Train a `(D × 1)` ensemble of GPs, one per output variable.

`X` (inputs) and `Y` (targets) each accept `ColVecs`, `RowVecs`, `StateSpaceSet`,
`AbstractVector{<:AbstractVector}`, or a raw `AbstractMatrix` (dims × samples, emits
an ambiguity warning). `Y` also accepts a plain `AbstractVector{<:Real}` for
single-output targets.

`heteroscedastic` accepts `Bool` (`true` → `:heteroscedastic`) or a `Symbol`
(`:homoscedastic`, `:heteroscedastic`, `:imlhgp`, `:mlhgp`).
"""
function Predictor(
        X::_Input,
        Y::_Target;
        heteroscedastic::Union{Bool, Symbol} = true,
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = SEKernel(),
        δ::Real = 1.0e-12,
        δ_max::Real = 1.0e-3,
        progress::Bool = true,
        kwargs...,
    )
    Xmat = _to_colmajor(X)
    Ymat = _targets_to_colmajor(Y)
    size(Xmat, 2) == size(Ymat, 2) || throw(
        DimensionMismatch(
            "X has $(size(Xmat, 2)) samples but Y has $(size(Ymat, 2))"
        )
    )
    return _fit_predictor(Xmat, Ymat; heteroscedastic, θ_init, kernel, δ, δ_max, progress, kwargs...)
end

function _fit_predictor(
        Xmat::AbstractMatrix,
        Ymat::AbstractMatrix;
        heteroscedastic::Union{Bool, Symbol} = true,
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = SEKernel(),
        δ::Real = 1.0e-12,
        δ_max::Real = 1.0e-3,
        progress::Bool = true,
        kwargs...,
    )
    D = size(Ymat, 1)
    pm = progress ? Progress(D) : nothing
    models = map(eachrow(Ymat)) do y
        m = _fit_predictor_single(Xmat, y; heteroscedastic, θ_init, kernel, δ, δ_max, kwargs...)
        progress && next!(pm)
        m
    end
    progress && finish!(pm)
    return Predictor(models)
end

function _fit_predictor_single(
        Xmat::AbstractMatrix,
        y::AbstractVector{<:Real};
        heteroscedastic::Union{Bool, Symbol} = true,
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = SEKernel(),
        δ::Real = 1.0e-12,
        δ_max::Real = 1.0e-3,
        kwargs...,
    )
    GPClass = _resolve_method(Val(_normalize_method(heteroscedastic)))
    return fit(GPClass, ColVecs(Xmat), y; θ_init, kernel, δ, δ_max, kwargs...)
end
