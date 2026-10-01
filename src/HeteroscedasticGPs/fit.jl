## Unified fit entry points ##
#
# Public API selectors (consumed here, never passed to inner fits):
#   noise::NoiseModel          — which noise model to use for each scalar component / PC
#                                 (Homoscedastic()/MLHGP()/ImprovedMLHGP(), default ImprovedMLHGP())
#   corr::Union{Bool,MultiOutput} — output coupling strategy:
#                               false / Independent()  → Independent* (default)
#                               true  / DualPCA()       → DualPCA* (new default correlated model)
#                               ResidualPCA()           → ResidualPCAGP (scaled residuals)
#                               ResidualPCA(scale=false) → ResidualPCA* (unscaled residuals)
#                               ResidualCopula()        → ResidualCopulaGP (copula over the noise)
#   The PCA variance thresholds live on the coupling spec itself:
#   DualPCA(pratio_signal, pratio_noise), ResidualPCA(pratio).
#
# This file holds only the two public entry points — a thin router. The SO noise-spec
# dispatcher (`_fit_so`) lives in single/fit.jl. The MO coupling×noise dispatcher
# (`_fit_mo_dispatch`) lives in multi/fit.jl. This file must be included last: it
# depends on every concrete type and every family-specific fit function defined above.

"""
    fit(::Type{GaussianProcess}, X, y::AbstractVector; noise=ImprovedMLHGP(), kwargs...)

Fit a single-output GP. `noise` selects the scalar noise model
([`Homoscedastic`](@ref) / [`MLHGP`](@ref) / [`ImprovedMLHGP`](@ref), default
[`Heteroscedastic`](@ref)`()`); `corr` is accepted but ignored for single-output data.
"""
function fit(::Type{GaussianProcess}, X::_GPInput, y::AbstractVector{<:Real};
        noise::NoiseModel = ImprovedMLHGP(), corr::Union{Bool, MultiOutput} = false, kwargs...)
    _fit_so(noise, X, y; kwargs...)
end

"""
    fit(::Type{GaussianProcess}, X, Y; noise=ImprovedMLHGP(), corr=false, kwargs...)

Unified entry point for both SO (vector `y`) and MO (matrix / ColVecs / RowVecs `Y`).

**SO** (`y::AbstractVector{<:Real}`): `noise=` selects the model; `corr=` is ignored.

**MO** (`Y` multi-row): `noise::`[`NoiseModel`](@ref) selects the per-output/per-PC
noise model; `corr::`[`MultiOutput`](@ref) selects the output coupling.

| `corr`                        | Output coupling (per `noise` family)   |
|-------------------------------|----------------------------------------|
| `false` / `Independent()`     | `Independent*GP` (default)             |
| `true` / `DualPCA()`          | `DualPCA{ImprovedMLHGP,MLHGP,Hom}`     |
| `ResidualPCA()`               | [`ResidualPCAGP`](@ref)                |
| `ResidualPCA(scale=false)`    | `ResidualPCA{ImprovedMLHGP,MLHGP,Hom}` |
| `ResidualCopula(; family)`    | [`ResidualCopulaGP`](@ref)             |

The PCA variance thresholds live on the coupling spec: `DualPCA(pratio_signal,
pratio_noise)`, `ResidualPCA(pratio, scale)`, and the copula family on `ResidualCopula(family)`.
The noise-family hyperparameters live on the noise spec: `ImprovedMLHGP(v)`,
`MLHGP(max_iter, tol)`.
"""
function fit(
        ::Type{GaussianProcess},
        X::_GPInput,
        Y::_GPInput;
        noise::NoiseModel = ImprovedMLHGP(),
        corr::Union{Bool, MultiOutput} = false,
        kwargs...
)
    X_col = ColVecs(_to_colmajor(X))
    Y_mat = _to_colmajor_y(Y)
    return _fit_mo_dispatch(noise, _as_multioutput(corr), X_col, Y_mat; kwargs...)
end
