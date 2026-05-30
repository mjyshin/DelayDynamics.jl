#===================================#
#= Predictor training constructors =#
#===================================#

# `heteroscedastic` kwarg accepts either Bool (legacy convenience) or Symbol:
#   :homoscedastic      → fit(HomoscedasticGP, …)
#   :heteroscedastic    → fit(HeteroscedasticGP, …) (currently ImprovedMLHGP)
#   :imlhgp / :mlhgp   → fit(ImprovedMLHGP, …) / fit(MLHGP, …)
_normalize_method(m::Symbol) = m
_normalize_method(m::Bool)   = m ? :heteroscedastic : :homoscedastic

_resolve_method(::Val{:homoscedastic})   = HomoscedasticGP
_resolve_method(::Val{:heteroscedastic}) = HeteroscedasticGP
_resolve_method(::Val{:imlhgp})          = ImprovedMLHGP
_resolve_method(::Val{:mlhgp})           = MLHGP
_resolve_method(::Val{m}) where {m}      = throw(ArgumentError(
    "Unknown method `:$m`. Valid: :homoscedastic, :heteroscedastic, :imlhgp, :mlhgp."
))

# Y can be anything _XInput accepts plus a plain vector of scalar targets.
const _YInput = Union{_XInput, AbstractVector{<:Real}}

_targets_to_colmajor(y::AbstractVector{<:Real})     = reshape(y, 1, length(y))
function _targets_to_colmajor(Y::AbstractMatrix{<:Real})
    @warn "Passing a raw `AbstractMatrix` for Y is ambiguous. " *
          "Use `ColVecs(Y)` for column-major (dims × samples) or " *
          "`RowVecs(Y)` / `StateSpaceSet(Y)` for row-major (samples × dims) " *
          "to suppress this warning."
    return Y
end
_targets_to_colmajor(Y::_XInput)                    = _inputs_to_colmajor(Y)


"""
    Predictor(X, Y; heteroscedastic=true, kwargs...) -> Predictor

Train a `(D × 1)` ensemble of GPs, one per output variable.

`X` (inputs) and `Y` (targets) each accept:
- `ColVecs(M)` — column-major `dims × samples` (preferred, no warning)
- `RowVecs(M)` or `StateSpaceSet` — row-major `samples × dims` (preferred, no warning)
- `AbstractVector{<:AbstractVector}` — vector of sample points (no warning)
- raw `AbstractMatrix` — assumed `dims × samples`, emits an ambiguity warning

`Y` additionally accepts a plain `AbstractVector{<:Real}` for single-output targets
(treated as `1 × N`).

The `heteroscedastic` kwarg accepts `Bool` (`true` → `:heteroscedastic`) or a
`Symbol` (`:homoscedastic`, `:heteroscedastic`, `:imlhgp`, `:mlhgp`).
Method-specific parameters (e.g. `v=1` for `ImprovedMLHGP`) are forwarded via
`kwargs`.
"""
function Predictor(
    X::_XInput,
    Y::_YInput;
    heteroscedastic::Union{Bool, Symbol} = true,
    θ_init::NamedTuple = NamedTuple(),
    kernel::Kernel = SEKernel(),
    δ::Real = 1e-12,
    δ_max::Real = 1e-3,
    progress::Bool = true,
    kwargs...,
)
    Xmat = _inputs_to_colmajor(X)
    Ymat = _targets_to_colmajor(Y)
    size(Xmat, 2) == size(Ymat, 2) || throw(DimensionMismatch(
        "X has $(size(Xmat, 2)) samples but Y has $(size(Ymat, 2))"
    ))
    return _fit_predictor(Xmat, Ymat; heteroscedastic, θ_init, kernel, δ, δ_max, progress, kwargs...)
end


# Internal: Xmat is (P × N) and Ymat is (D × N), both column-major.
function _fit_predictor(
    Xmat::AbstractMatrix,
    Ymat::AbstractMatrix;
    heteroscedastic::Union{Bool, Symbol} = true,
    θ_init::NamedTuple = NamedTuple(),
    kernel::Kernel = SEKernel(),
    δ::Real = 1e-12,
    δ_max::Real = 1e-3,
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
    δ::Real = 1e-12,
    δ_max::Real = 1e-3,
    kwargs...,
)
    GPClass = _resolve_method(Val(_normalize_method(heteroscedastic)))
    X = ColVecs(Xmat)
    return fit(GPClass, X, y; θ_init, kernel, δ, δ_max, kwargs...)
end
